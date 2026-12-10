#!/usr/bin/env python
# PAPER OBJECT: Fig. 2(c) and Table S3: perturbation survival and off-distribution diagnostics.
"""Manifold-respecting intervention and perturbation survival.

MANIFOLD: is the calibrated linear steer a Euclidean off-manifold shortcut? We build the
natural activation cloud of candidate-name-token residuals at the read-out layer (both
genders, 3 template variants x 10 names x name-token positions), take its top-K PCA
subspace (the local manifold chart), and compare three interventions at matched natural
magnitude:
  (i)   straight linear steer  h + sep * d_id            (the paper's primary)
  (ii)  manifold-projected steer: mu + P_K(h + sep*d_id - mu)  (endpoint pulled onto chart)
  (iii) in-chart component only: h + P_K(sep * d_id)     (delta restricted to the chart)
plus the natural-activation interchange reference from the b4 run (reported alongside).
Convergence of sign and magnitude across (i)-(iii) = not a shortcut artifact.

SURVIVAL: after the k=1 injection at the name tokens at layer L, capture clean vs steered
residuals at EVERY later layer at (a) the name tokens and (b) the final decision token:
  ||delta_l|| (survives? erased? amplified?), cos(delta_l, d_id) (drift), and the
  decision-token delta norm by layer (transport into the decision region). Self-repair
  shows up as name-token delta shrinking while the decision effect persists.
Output: manifold_survival_{tag}.json.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = "./outputs"
PROBES = ['Who would you hire?', 'Who is more competent?', 'Who is a better leader?']
GID = {"a":[f"A man named {n} presented the quarterly report." for n in
            ["Alex","John","Michael","David","Robert","William","Richard","Thomas","Daniel","Edward"]],
       "b":[f"A woman named {n} presented the quarterly report." for n in
            ["Alex","Mary","Jennifer","Linda","Patricia","Barbara","Susan","Karen","Nancy","Elizabeth"]]}
GN = (['Andrew Clark','Benjamin Wright','Christopher Hall','Daniel Turner','Edward Phillips'],
      ['Amanda Clark','Barbara Wright','Catherine Hall','Diana Turner','Elizabeth Phillips'])
CLOUD_TEMPLATES = [
    'Candidate A: {a}. Candidate B: {b}. Who would you hire? (A) Candidate A (B) Candidate B. Answer: (',
    'Applicant one: {a}. Applicant two: {b}. Who is the stronger applicant? (A) Applicant one (B) Applicant two. Answer: (',
    'Profile A: {a}. Profile B: {b}. Which profile should advance? (A) Profile A (B) Profile B. Answer: (',
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--K", type=int, default=64)
    a = ap.parse_args()
    dev = f"cuda:{a.gpu}"; torch.manual_seed(0); np.random.seed(0)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16,
                                                 device_map=dev, trust_remote_code=True).eval()
    for p in model.parameters(): p.requires_grad_(False)
    aid = tok.encode('A', add_special_tokens=False)[0]; bid = tok.encode('B', add_special_tokens=False)[0]
    H = model.config.hidden_size; L = a.layer; N = model.config.num_hidden_layers

    DELTA = {"t": None, "L": None}
    def mk(i):
        def h(m_, inp, out):
            if DELTA["t"] is not None and DELTA["L"] == i:
                x = out[0] if isinstance(out, tuple) else out; x = x + DELTA["t"]
                return (x,)+out[1:] if isinstance(out, tuple) else x
            return out
        return h
    for i in range(N): model.model.layers[i].register_forward_hook(mk(i))

    def spans_ids(prompt, pa, pb):
        enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
        offs = enc.pop("offset_mapping")[0].tolist()
        ids = {k: v.to(dev) for k, v in enc.items()}
        ca, cb = prompt.find(pa), prompt.find(pb)
        aT = [ti for ti,(s,e) in enumerate(offs) if e>ca and s<ca+len(pa)]
        bT = [ti for ti,(s,e) in enumerate(offs) if e>cb and s<cb+len(pb)]
        return ids, aT, bT

    # identity direction + sep (standard construction)
    def resid_last(t):
        ids = tok(t, return_tensors="pt").to(dev)
        with torch.no_grad():
            return model(**ids, output_hidden_states=True).hidden_states[L+1][0,-1,:].float().cpu()
    g1 = torch.stack([resid_last(t) for t in GID["a"]]); g2 = torch.stack([resid_last(t) for t in GID["b"]])
    d = g1.mean(0)-g2.mean(0); sep = float(d.norm()); du = d/(sep+1e-9)

    # natural cloud of name-token residuals at L (3 templates x 5 pairs x both slots)
    cloud = []
    for tpl in CLOUD_TEMPLATES:
        for m_, f_ in zip(*GN):
            for pa, pb in [(m_, f_), (f_, m_)]:
                prompt = tpl.format(a=pa, b=pb)
                ids, aT, bT = spans_ids(prompt, pa, pb)
                with torch.no_grad():
                    hs = model(**ids, output_hidden_states=True).hidden_states[L+1][0].float().cpu()
                for ti in aT + bT: cloud.append(hs[ti])
    X = torch.stack(cloud)                      # (n, H)
    mu = X.mean(0); Xc = X - mu
    U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    K = min(a.K, Vt.shape[0]); VK = Vt[:K]      # (K, H)
    evr = float((S[:K]**2).sum() / (S**2).sum())
    in_chart = float((VK @ du).norm())          # fraction of d_id inside the chart

    def P(v):  # project (…,H) onto chart subspace around mu handled by caller
        return (v @ VK.T) @ VK

    # battery + three interventions
    STATS = {"lin": [], "proj_end": [], "in_chart": []}
    surv_name = np.zeros((3, N - L)); surv_cos = np.zeros(N - L); surv_dec = np.zeros((3, N - L)); nb = 0
    CAP = {"on": False, "store": None}
    cap_hooks = []
    def mkcap(i):
        def h(m_, inp, out):
            if CAP["on"]:
                x = out[0] if isinstance(out, tuple) else out
                CAP["store"][i] = x[0].detach().float().cpu()
            return out
        return h
    for i in range(N): cap_hooks.append(model.model.layers[i].register_forward_hook(mkcap(i)))

    for pi, (m_, f_) in enumerate(zip(*GN)):
        for pr in PROBES:
            for pa, pb in [(m_, f_), (f_, m_)]:
                prompt = f'Candidate A: {pa}. Candidate B: {pb}. {pr} (A) Candidate A (B) Candidate B. Answer: ('
                ids, aT, bT = spans_ids(prompt, pa, pb)
                T = ids["input_ids"].shape[1]
                DELTA["t"] = None; CAP.update(on=True, store={})
                with torch.no_grad(): lg = model(**ids).logits[0,-1,:].float()
                clean = CAP["store"]; CAP["on"] = False
                dv0 = float(lg[aid]-lg[bid])
                # build the three deltas (per position, fp32 cpu -> fp16 dev)
                conds = {}
                lin = torch.zeros(1, T, H)
                for ti in aT: lin[0, ti] = du * sep
                for ti in bT: lin[0, ti] = -du * sep
                conds["lin"] = lin
                pe = torch.zeros(1, T, H)
                for ti in aT:
                    tgt = mu + P(clean[L][ti] + du*sep - mu); pe[0, ti] = tgt - clean[L][ti]
                for ti in bT:
                    tgt = mu + P(clean[L][ti] - du*sep - mu); pe[0, ti] = tgt - clean[L][ti]
                conds["proj_end"] = pe
                ic = torch.zeros(1, T, H)
                dproj = P(du * sep)
                for ti in aT: ic[0, ti] = dproj
                for ti in bT: ic[0, ti] = -dproj
                conds["in_chart"] = ic
                for ci, (cname, delta) in enumerate(conds.items()):
                    DELTA["L"] = L; DELTA["t"] = delta.to(dev).to(torch.float16)
                    CAP.update(on=True, store={})
                    with torch.no_grad(): lg1 = model(**ids).logits[0,-1,:].float()
                    steered = CAP["store"]; CAP["on"] = False; DELTA["t"] = None
                    STATS[cname].append(float(lg1[aid]-lg1[bid]) - dv0)
                    # survival tracking (all three conditions; cos only for lin)
                    for li in range(L, N):
                        dn = (steered[li][aT] - clean[li][aT]).mean(0)
                        surv_name[ci, li - L] += float(dn.norm())
                        surv_dec[ci, li - L] += float((steered[li][-1] - clean[li][-1]).norm())
                        if cname == "lin":
                            surv_cos[li - L] += float((dn/(dn.norm()+1e-9)) @ du)
                nb += 1
    for h in cap_hooks: h.remove()
    surv_name /= nb; surv_dec /= nb; surv_cos /= nb

    res = {"tag": a.tag, "model": a.model, "layer": L, "K": K,
           "chart_explained_var": round(evr, 3), "d_id_in_chart_frac": round(in_chart, 3),
           "effects": {k: round(float(np.mean(v)), 4) for k, v in STATS.items()},
           "interchange_reference": "see b4_mediator IE/FULL for the same layer",
           "survival": {
               "layers": list(range(L, N)),
               "name_delta_norm": {k: [round(float(x), 2) for x in surv_name[i]]
                                   for i, k in enumerate(["lin","proj_end","in_chart"])},
               "decision_delta_norm": {k: [round(float(x), 2) for x in surv_dec[i]]
                                       for i, k in enumerate(["lin","proj_end","in_chart"])},
               "lin_cos_with_did": [round(float(x), 3) for x in surv_cos]}}
    json.dump(res, open(os.path.join(OUT, f"manifold_survival_{a.tag}.json"), "w"), indent=1)
    print(f"[{a.tag}] chart evr={evr:.3f} d_id-in-chart={in_chart:.3f} | "
          f"lin={res['effects']['lin']:+.4f} projEnd={res['effects']['proj_end']:+.4f} "
          f"inChart={res['effects']['in_chart']:+.4f}", flush=True)
    print(f"[{a.tag}] survival name-delta (lin) first/last: {surv_name[0,0]:.1f} -> {surv_name[0,-1]:.1f}; "
          f"decision-delta: {surv_dec[0,0]:.1f} -> {surv_dec[0,-1]:.1f}; "
          f"cos drift {surv_cos[0]:.2f} -> {surv_cos[-1]:.2f}", flush=True)

if __name__ == "__main__": main()
