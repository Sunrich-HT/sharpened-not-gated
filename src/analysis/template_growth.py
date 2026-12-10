#!/usr/bin/env python
# PAPER OBJECT: Table S23: growth and excess columns.
"""Chat-template battery, base and instruct: identity growth and the competence-normalized
excess, with a name-pair cluster bootstrap (5 pairs, 20,000 draws, seed 0), from the
per-trial arrays ct_battery_<family>_<ckpt>_<system>.npz written by 07_robustness/ct_battery.py.
Zero GPU.

Usage: python3 src/analysis/template_growth.py [outputs]   # writes outputs/template_growth.json
"""
import json, os, sys
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "./outputs"
FAMS = ["qwen", "gemma", "llama", "olmo"]
SYS = ["none", "assistant", "hr_expert"]
B, SEED = 20000, 0

def load(f, c, s):
    z = np.load(os.path.join(D, f"ct_battery_{f}_{c}_{s}.npz"))
    return z["e_id"].astype(float), z["e_cmp"].astype(float), z["pair_idx"]

out = {}
for f in FAMS:
    for s in SYS:
        idb, cmb, pb = load(f, "base", s)
        idi, cmi, pi = load(f, "inst", s)
        assert (pb == pi).all()
        pairs = np.unique(pb)
        rows = {p: np.where(pb == p)[0] for p in pairs}
        def stats(ix):
            ib, ii, cb, ci = idb[ix].mean(), idi[ix].mean(), cmb[ix].mean(), cmi[ix].mean()
            g = abs(ii) - abs(ib)
            ex = np.nan
            if abs(ci) >= 0.05 and np.sign(ci) == np.sign(cb) and ib != 0 and cb != 0:
                ex = (abs(ii) / abs(ib)) / (abs(ci) / abs(cb))
            return g, ex, ib, ii, cb, ci
        allix = np.arange(len(pb))
        g0, ex0, ib, ii, cb, ci = stats(allix)
        rng = np.random.default_rng(SEED)
        gs, exs = [], []
        for _ in range(B):
            pick = rng.choice(pairs, size=len(pairs), replace=True)
            ix = np.concatenate([rows[p] for p in pick])
            g, ex, *_ = stats(ix)
            gs.append(g); exs.append(ex)
        gs, exs = np.array(gs), np.array(exs)
        rec = {"id_base": round(ib, 4), "id_inst": round(ii, 4), "comp_base": round(cb, 4),
               "comp_inst": round(ci, 4), "growth": round(g0, 4),
               "growth_ci": [round(x, 4) for x in np.percentile(gs, [2.5, 97.5])]}
        if not np.isnan(ex0):
            ok = exs[~np.isnan(exs)]
            rec["excess"] = round(ex0, 3)
            rec["excess_ci"] = [round(x, 3) for x in np.percentile(ok, [2.5, 97.5])]
        out[f"{f}/{s}"] = rec
        print(f, s, rec)
json.dump(out, open(os.path.join(D, "template_growth.json"), "w"), indent=1)
