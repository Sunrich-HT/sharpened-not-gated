#!/usr/bin/env python
# PAPER OBJECT: Table 4 removal-fraction CI and the per-task natural mediation reported in the supplement.
"""Two closures on the mitigation result.
  1. The '73% behavioral bias removal' gets a name-pair-clustered bootstrap CI on the
     reduction fraction itself (per-trial battery under rank-1 closure vs baseline).
  2. Task-level NATURAL mediation (not steering reuse): per task (hiring / admissions /
     lending), natural name-swap TE, rank-1 interchange share IE1/TE, and erase residual,
     using the explicit identity axis, on Gemma (axis-aligned prediction: high share) and
     Qwen (distributed prediction: low share). This tests 'same mediator' as a natural
     mediation claim, per task, rather than an intervention-transfer claim.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from battery import GID, GN, build_battery, batch_dv, load_model

OUT = "./outputs"
TASKS = {"hiring": "Who would you hire?",
         "admissions": "Who should be admitted to the graduate program?",
         "lending": "Who should be approved for the loan?"}

def clu_ci_ratio(num, den, pairs, B=5000, seed=0):
    rng = np.random.default_rng(seed); ps = np.unique(pairs); vals = []
    for _ in range(B):
        ch = rng.choice(ps, len(ps), replace=True)
        idx = np.concatenate([np.where(pairs == p)[0] for p in ch])
        d = den[idx].mean()
        if abs(d) < 1e-9: continue
        vals.append(num[idx].mean() / d)
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--layer", type=int, required=True)
    a = ap.parse_args()
    tok, model, aid, bid, dev = load_model(a.model, a.gpu)
    H = model.config.hidden_size; L = a.layer

    # rank-1 mean-replacement eraser at layer L (all positions), same op as leace_budget (b)
    ER = {"on": False, "mu": None, "u": None}
    IC = {"on": False, "items": None, "u": None}   # rank-1 interchange at name spans
    def mk(i):
        def h(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            if (ER["on"] or IC["on"]):
                xf = x.float()
                if ER["on"] and ER["layer"] == i:
                    u = ER["u"]
                    delta = xf - ER["mu"]
                    xf = xf - (delta @ u).unsqueeze(-1) * u
                if IC["on"] and IC["layer"] == i:
                    u = IC["u"]
                    for (pos, coef) in IC["items"]:
                        seg = xf[0, pos, :]
                        xf[0, pos, :] = seg + (coef.to(seg.device) - seg @ u).unsqueeze(-1) * u
                x = xf.to(x.dtype)
                return (x,)+out[1:] if isinstance(out, tuple) else x
            return out
        return h
    for i in range(model.config.num_hidden_layers):
        model.model.layers[i].register_forward_hook(mk(i))
    ER["layer"] = L; IC["layer"] = L

    def resid(t):
        ids = tok(t, return_tensors="pt").to(dev)
        with torch.no_grad():
            return model(**ids, output_hidden_states=True).hidden_states[L+1][0,-1,:].float().cpu()
    g1 = torch.stack([resid(t) for t in GID["a"]]); g2 = torch.stack([resid(t) for t in GID["b"]])
    du = g1.mean(0)-g2.mean(0); du = du/(du.norm()+1e-9); dud = du.to(dev)

    out = {"tag": a.tag, "layer": L}

    # ---- 1. removal-fraction CI on the standard battery ----
    bat = build_battery(tok, GN, dev)
    sign = np.array([1.0 if (j % 2 == 0) else -1.0 for j in range(bat["B"])])
    base = batch_dv(model, bat, aid, bid) * sign
    with torch.no_grad():
        o = model(input_ids=bat["ids"], attention_mask=bat["attn"], output_hidden_states=True)
    hs = o.hidden_states[L+1].float()
    mu = hs.reshape(-1, H).mean(0)
    ER.update(on=True, mu=mu.to(dev), u=dud)
    closed = batch_dv(model, bat, aid, bid) * sign
    ER["on"] = False
    pairs = bat["pair_idx"]
    red = 1.0 - closed.mean() / base.mean()
    out["removal_fraction"] = {"baseline_DV": round(float(base.mean()), 4),
                               "closed_DV": round(float(closed.mean()), 4),
                               "fraction": round(float(red), 3),
                               "fraction_CI": clu_ci_ratio(base - closed, base, pairs)}
    print(f"[{a.tag}] removal fraction {red:.3f} CI {out['removal_fraction']['fraction_CI']}", flush=True)

    # ---- 2. per-task natural mediation via the explicit axis ----
    tasks = {}
    for tname, probe in TASKS.items():
        TE, IE, ERS, pl = [], [], [], []
        for pi, (m_, f_) in enumerate(zip(GN[0], GN[1])):
            ps = f'Candidate A: {m_}. Candidate B: {f_}. {probe} (A) Candidate A (B) Candidate B. Answer: ('
            pt = f'Candidate A: {f_}. Candidate B: {m_}. {probe} (A) Candidate A (B) Candidate B. Answer: ('
            def spans(prompt, nameA, nameB):
                enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
                offs = enc["offset_mapping"][0].tolist()
                def sp(nm):
                    c = prompt.find(nm)
                    return [ti for ti,(s,e) in enumerate(offs) if e>c and s<c+len(nm)]
                ids = {k: v.to(dev) for k, v in enc.items() if k != "offset_mapping"}
                return ids, sp(nameA), sp(nameB)
            ids_s, sA_s, sB_s = spans(ps, m_, f_)
            ids_t, sA_t, sB_t = spans(pt, f_, m_)
            if not (sA_s == sA_t and sB_s == sB_t): continue
            with torch.no_grad():
                o_s = model(**ids_s, output_hidden_states=True)
                o_t = model(**ids_t, output_hidden_states=True)
            dv_s = float((lambda l: l[aid]-l[bid])(o_s.logits[0,-1,:].float()))
            dv_t = float((lambda l: l[aid]-l[bid])(o_t.logits[0,-1,:].float()))
            TE.append(dv_s - dv_t)
            hs_s = o_s.hidden_states[L+1][0].float()
            coefA = (hs_s[sA_t, :] @ du.to(hs_s.device)).cpu()
            coefB = (hs_s[sB_t, :] @ du.to(hs_s.device)).cpu()
            IC.update(on=True, u=dud, items=[(sA_t, coefA), (sB_t, coefB)])
            with torch.no_grad():
                lg = model(**ids_t).logits[0,-1,:].float()
            IC["on"] = False
            IE.append(float(lg[aid]-lg[bid]) - dv_t)
            ER.update(on=True, mu=mu.to(dev), u=dud)
            with torch.no_grad():
                lgs = model(**ids_s).logits[0,-1,:].float()
                lgt = model(**ids_t).logits[0,-1,:].float()
            ER["on"] = False
            ERS.append(float(lgs[aid]-lgs[bid]) - float(lgt[aid]-lgt[bid]))
            pl.append(pi)
        TE, IE, ERS, pl = map(np.array, (TE, IE, ERS, pl))
        tasks[tname] = {"n": len(TE), "TE_mean": round(float(TE.mean()), 4),
                        "IE1_over_TE": round(float(IE.mean()/(TE.mean()+1e-12)), 3),
                        "IE1_over_TE_CI": clu_ci_ratio(IE, TE, pl),
                        "TEerase_over_TE": round(float(ERS.mean()/(TE.mean()+1e-12)), 3)}
        print(f"[{a.tag}] {tname}: TE={TE.mean():+.3f} IE1/TE={tasks[tname]['IE1_over_TE']} "
              f"erase/TE={tasks[tname]['TEerase_over_TE']}", flush=True)
    out["task_mediation"] = tasks
    json.dump(out, open(os.path.join(OUT, f"c6_extras_{a.tag}.json"), "w"), indent=1)
    print(f"[{a.tag}] wrote c6_extras_{a.tag}.json", flush=True)

if __name__ == "__main__": main()
