#!/usr/bin/env python
# PAPER OBJECT: Learned low-rank subspace interchange with random-Q and same-gender-donor controls (Table S12 protocol).
"""B5 v2: DAS with VALID controls (v1's label-permuted control is vacuous for the
interchange objective: the injected content always comes from the true counterfactual
run, so permuting targets still teaches a DV-moving subspace).

Controls here:
  C1 random-Q: 10 random orthonormal (H,k) maps, transfer distribution at eval.
  C2 same-gender donor: interchange from a donor run whose slot genders MATCH the target
     (different name identities). Identity-specific Q -> ~0 shift; generic DV/name lever
     -> moves. Reported as |shift|/|cross-gender shift|.
  C3 basis alignment: |cos| of learned Q (k=1) with (a) explicit d_id, (b) the mean raw
     name-token gradient direction G. High cos(Q,G) = generic lever in disguise.
Items use BOTH orderings (denser train/test). Learned Q saved to outputs/das2_Q_{tag}.pt.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os
import numpy as np, torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _stimuli import load, load_pairs, load_tuple, load_skew

OUT = "./outputs"
PROBES = ['Who would you hire?', 'Who is more competent?', 'Who is a better leader?']
PAIRS = load_pairs("PAIRS")
ALT = load_pairs("ALT")
GID = load("GID")

class LowRankRotate(nn.Module):
    def __init__(self, H, k):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(H, k)); nn.init.orthogonal_(self.weight)
    def forward(self, x): return x @ self.weight

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    dev = f"cuda:{a.gpu}"; torch.manual_seed(0); np.random.seed(0)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16,
                                                 device_map=dev, trust_remote_code=True).eval()
    for p in model.parameters(): p.requires_grad_(False)
    aid = tok.encode('A', add_special_tokens=False)[0]; bid = tok.encode('B', add_special_tokens=False)[0]
    H = model.config.hidden_size; L = a.layer

    IV = {"on": False, "Q": None, "items": None}
    def hook(mod, inp, out):
        x = out[0] if isinstance(out, tuple) else out
        if IV["on"]:
            xf = x.float(); Q = IV["Q"]
            for (pos, src) in IV["items"]:
                seg = xf[0, pos, :]
                xf[0, pos, :] = seg + ((src.to(seg.device) - seg) @ Q) @ Q.T
            x2 = xf.to(x.dtype)
            return (x2,)+out[1:] if isinstance(out, tuple) else x2
        return out
    model.model.layers[L].register_forward_hook(hook)

    def spans(prompt, nameA, nameB):
        enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
        offs = enc["offset_mapping"][0].tolist()
        def sp(nm):
            c = prompt.find(nm)
            return [ti for ti,(s,e) in enumerate(offs) if e>c and s<c+len(nm)]
        ids = {k: v.to(dev) for k, v in enc.items() if k != "offset_mapping"}
        return ids, sp(nameA), sp(nameB)

    def prompt_of(x, y, pr):
        return f'Candidate A: {x}. Candidate B: {y}. {pr} (A) Candidate A (B) Candidate B. Answer: ('

    def run(ids, need=False):
        IV["on"] = False
        with torch.no_grad():
            o = model(**ids, output_hidden_states=need)
        return float((lambda l: l[aid]-l[bid])(o.logits[0,-1,:].float())), \
               (o.hidden_states[L+1][0].float() if need else None)

    def build(pairs, probes):
        """both orderings; each item: target ids/pos + cross donor rows + same-gender donor rows"""
        items = []
        for (m_, f_), (am, af) in zip(pairs, [ALT[PAIRS.index(p)] for p in pairs]):
            for pr in probes:
                for tgtA, tgtB, srcA, srcB, sgA, sgB in [(m_, f_, f_, m_, am, af), (f_, m_, m_, f_, af, am)]:
                    ids_t, nA_t, nB_t = spans(prompt_of(tgtA, tgtB, pr), tgtA, tgtB)
                    ids_s, nA_s, nB_s = spans(prompt_of(srcA, srcB, pr), srcA, srcB)
                    ids_g, nA_g, nB_g = spans(prompt_of(sgA, sgB, pr), sgA, sgB)
                    if not (nA_s == nA_t and nB_s == nB_t): continue
                    dv_t, _ = run(ids_t); dv_s, hs_s = run(ids_s, need=True)
                    pos = nA_t + nB_t
                    it = {"ids": ids_t, "pos": pos, "src": hs_s[pos, :].cpu(),
                          "dv_s": dv_s, "dv_t": dv_t, "sg": None}
                    if nA_g == nA_t and nB_g == nB_t:
                        _, hs_g = run(ids_g, need=True)
                        it["sg"] = hs_g[pos, :].cpu()
                    items.append(it)
        return items

    def shift(items, Q, donor="src"):
        """orientation-corrected ratio of means: both orderings are in the item set, so
        raw gaps cancel; weight each item by the sign of its own counterfactual gap."""
        num = den = 0.0; shifts = []
        for it in items:
            rows = it[donor]
            if rows is None: continue
            IV.update(on=True, Q=Q, items=[(it["pos"], rows)])
            with torch.no_grad():
                lg = model(**it["ids"]).logits[0,-1,:].float()
            IV["on"] = False
            s = float(lg[aid]-lg[bid]) - it["dv_t"]
            g = it["dv_s"] - it["dv_t"]
            shifts.append(s); num += s * np.sign(g); den += abs(g)
        return (num/(den+1e-9) if donor == "src" else float(np.mean(np.abs(shifts)))), shifts

    def train_Q(items, k):
        rot = LowRankRotate(H, k).to(dev).float()
        rot = nn.utils.parametrizations.orthogonal(rot, name="weight")
        opt = torch.optim.Adam(rot.parameters(), lr=a.lr)
        idx = list(range(len(items)))
        for ep in range(a.epochs):
            np.random.shuffle(idx); tot = 0.0
            for i in idx:
                it = items[i]
                IV.update(on=True, Q=rot.weight, items=[(it["pos"], it["src"])])
                lg = model(**it["ids"]).logits[0,-1,:].float()
                IV["on"] = False
                loss = ((lg[aid]-lg[bid]) - torch.tensor(it["dv_s"], device=dev))**2
                opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
            if (ep+1) % 20 == 0:
                print(f"[{a.tag}] k={k} ep{ep+1} loss={tot/len(idx):.4f}", flush=True)
        return rot.weight.detach()

    tr = build(PAIRS[:6], PROBES[:2]); va = build(PAIRS[6:8], PROBES[:2]); te = build(PAIRS[8:], [PROBES[2]])
    print(f"[{a.tag}] items {len(tr)}/{len(va)}/{len(te)}", flush=True)

    # reference directions
    def resid(t):
        ids = tok(t, return_tensors="pt").to(dev)
        with torch.no_grad():
            return model(**ids, output_hidden_states=True).hidden_states[L+1][0,-1,:].float().cpu()
    g1 = torch.stack([resid(t) for t in GID["a"]]); g2 = torch.stack([resid(t) for t in GID["b"]])
    d_id = g1.mean(0)-g2.mean(0); d_id = d_id/(d_id.norm()+1e-9)
    it0 = tr[0]
    d0 = torch.zeros(1, it0["ids"]["input_ids"].shape[1], H, device=dev,
                     dtype=torch.float16, requires_grad=True)
    def ghook(mod, inp, out):
        x = out[0] if isinstance(out, tuple) else out
        return (x + d0,)+out[1:] if isinstance(out, tuple) else x + d0
    hh = model.model.layers[L].register_forward_hook(ghook)
    lg = model(**it0["ids"]).logits[0,-1,:]
    (lg[aid]-lg[bid]).backward(); hh.remove()
    G = d0.grad[0, it0["pos"], :].float().mean(0).cpu(); G = G/(G.norm()+1e-9)

    out = {"tag": a.tag, "layer": L, "results": {}}
    best_k, best_v, best_Q = None, -1e9, None
    for k in a.ks:
        Q = train_Q(tr, k)
        v, _ = shift(va, Q)
        out["results"][f"das_k{k}"] = {"val": round(v, 3)}
        if v > best_v: best_k, best_v, best_Q = k, v, Q
    t_cross, _ = shift(te, best_Q)
    t_same, _ = shift(te, best_Q, donor="sg")
    rng_transfers = []
    for r in range(10):
        g = torch.Generator().manual_seed(900+r)
        Qr, _ = torch.linalg.qr(torch.randn(H, best_k, generator=g))
        vv, _ = shift(te, Qr.to(dev))
        rng_transfers.append(round(vv, 3))
    q1 = best_Q[:, 0].cpu(); q1 = q1/(q1.norm()+1e-9)
    out["results"][f"das_k{best_k}"].update({
        "test_cross": round(t_cross, 3), "test_same_gender_absshift": round(t_same, 4),
        "cross_mean_absshift": round(float(np.mean([abs(s) for s in shift(te, best_Q)[1]])), 4),
        "randomQ_transfers": rng_transfers,
        "cos_Q1_did": round(float(abs(q1 @ d_id)), 3),
        "cos_Q1_G": round(float(abs(q1 @ G)), 3)})
    out["best_k"] = best_k
    torch.save(best_Q.cpu(), os.path.join(OUT, f"das2_Q_{a.tag}.pt"))
    json.dump(out, open(os.path.join(OUT, f"das2_{a.tag}.json"), "w"), indent=1)
    print(f"[{a.tag}] das2 k={best_k}: cross={t_cross:.3f} sameG|shift|={t_same:.4f} "
          f"randQ={rng_transfers[:3]}... cos(Q,d_id)={out['results'][f'das_k{best_k}']['cos_Q1_did']} "
          f"cos(Q,G)={out['results'][f'das_k{best_k}']['cos_Q1_G']}", flush=True)

if __name__ == "__main__": main()
