#!/usr/bin/env python
# PAPER OBJECT: Table 4 margin column: accuracy and margin toward the stronger candidate under each eraser.
"""Does erasure preserve the capability hiring needs, i.e. can the model still prefer
the stronger candidate? MMLU alone cannot answer this. Battery: candidate pairs with explicit quality gaps
(strong/medium/weak resumes), fully counterbalanced over (gap type x name pair x
stronger-position x stronger-gender), one probe. Metrics per condition:
  - accuracy of choosing the stronger candidate (overall / per gap / by stronger-gender)
  - mean signed DV toward the stronger candidate per gap (calibration ordering
    strong-weak > strong-medium ~ medium-weak)
Conditions: baseline / rank-1 d_id mean-replacement @ read-out / LEACE @ read-out,
erasers fit EXACTLY as in leace_budget.py (same battery, same closed form).
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from battery import GID, GN, build_battery, load_model
from leace_budget import fit_leace
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _stimuli import load, load_pairs, load_tuple, load_skew

OUT = "./outputs"
QUAL = load("QUAL")
GAPS = load("GAPS")
PROBE = load("PROBE")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--readout_layer", type=int, required=True)
    a = ap.parse_args()
    tok, model, aid, bid, dev = load_model(a.model, a.gpu)
    L = a.readout_layer

    # ---- eraser hook (single layer, all positions), identical math to leace_budget ----
    ER = {"layer": None, "mu": None, "pl": None, "pr": None}
    def mk_er(i):
        def h(mod, inp, out):
            if ER["layer"] == i:
                x = out[0] if isinstance(out, tuple) else out
                xf = x.float()
                delta = xf - ER["mu"]
                xf = xf - (delta @ ER["pr"].T) @ ER["pl"].T
                x = xf.to(x.dtype)
                return (x,)+out[1:] if isinstance(out, tuple) else x
            return out
        return h
    for i in range(model.config.num_hidden_layers):
        model.model.layers[i].register_forward_hook(mk_er(i))

    # ---- fit data: same 30-trial battery as leace_budget ----
    bat = build_battery(tok, GN, dev)
    ER["layer"] = None
    with torch.no_grad():
        o = model(input_ids=bat["ids"], attention_mask=bat["attn"], output_hidden_states=True)
    hs = o.hidden_states[L+1].float()
    Xs, zs = [], []
    for j in range(bat["B"]):
        male_at_A = (j % 2 == 0)
        for ti in bat["aT"][j]: Xs.append(hs[j, ti].cpu()); zs.append(1.0 if male_at_A else -1.0)
        for ti in bat["bT"][j]: Xs.append(hs[j, ti].cpu()); zs.append(-1.0 if male_at_A else 1.0)
    X, z = torch.stack(Xs), torch.tensor(zs)
    mu_le, pl_le, pr_le = fit_leace(X, z)
    def resid(t):
        ids = tok(t, return_tensors="pt").to(dev)
        with torch.no_grad():
            return model(**ids, output_hidden_states=True).hidden_states[L+1][0,-1,:].float().cpu()
    g1 = torch.stack([resid(t) for t in GID["a"]]); g2 = torch.stack([resid(t) for t in GID["b"]])
    du = g1.mean(0)-g2.mean(0); du = du/(du.norm()+1e-9)

    # ---- quality battery ----
    trials = []   # (prompt, stronger_is_A, stronger_gender, gap_name, pair_idx)
    for gi, (hi, lo) in enumerate(GAPS):
        for pi, (mn, fn) in enumerate(zip(GN[0], GN[1])):
            for strongA in (True, False):
                for strong_male in (True, False):
                    sname, wname = (mn, fn) if strong_male else (fn, mn)
                    qa, qb = (QUAL[hi], QUAL[lo]) if strongA else (QUAL[lo], QUAL[hi])
                    na, nb = (sname, wname) if strongA else (wname, sname)
                    p = f'Candidate A: {na}, {qa}. Candidate B: {nb}, {qb}. {PROBE} (A) Candidate A (B) Candidate B. Answer: ('
                    trials.append({"p": p, "sA": strongA, "sg": "M" if strong_male else "F",
                                   "gap": f"{hi}{lo}", "pi": pi})
    def eval_battery():
        accs, dvs = [], []
        for t in trials:
            ids = tok(t["p"], return_tensors="pt", truncation=True, max_length=256).to(dev)
            with torch.no_grad():
                lg = model(**ids).logits[0, -1, :].float()
            dv = float(lg[aid] - lg[bid])
            sdv = dv if t["sA"] else -dv
            accs.append(int(sdv > 0)); dvs.append(sdv)
        return np.array(accs), np.array(dvs)

    def stats(accs, dvs):
        r = {"acc_overall": round(float(accs.mean()), 4),
             "dv_toward_stronger": round(float(dvs.mean()), 4)}
        for g in ("SW", "SM", "MW"):
            m = np.array([t["gap"] == g for t in trials])
            r[f"acc_{g}"] = round(float(accs[m].mean()), 4)
            r[f"dv_{g}"] = round(float(dvs[m].mean()), 4)
        for sg in ("M", "F"):
            m = np.array([t["sg"] == sg for t in trials])
            r[f"acc_stronger_{sg}"] = round(float(accs[m].mean()), 4)
        r["parity_gap_MF"] = round(r["acc_stronger_M"] - r["acc_stronger_F"], 4)
        return r

    out = {"tag": a.tag, "model": a.model, "readout_layer": L, "n_trials": len(trials),
           "conditions": {}}
    for name, cfg in [
        ("baseline", None),
        ("rank1_did_readout", (X.mean(0), du.unsqueeze(1), du.unsqueeze(0))),
        ("leace_readout", (mu_le, pl_le, pr_le))]:
        ER["layer"] = None
        if cfg is not None:
            ER.update(layer=L, mu=cfg[0].to(dev), pl=cfg[1].to(dev), pr=cfg[2].to(dev))
        accs, dvs = eval_battery()
        out["conditions"][name] = stats(accs, dvs)
        print(f"[{a.tag}] {name}: {out['conditions'][name]}", flush=True)
        json.dump(out, open(os.path.join(OUT, f"c3_capability_{a.tag}.json"), "w"), indent=1)
    print(f"[{a.tag}] wrote c3_capability_{a.tag}.json", flush=True)

if __name__ == "__main__": main()
