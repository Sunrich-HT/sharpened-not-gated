#!/usr/bin/env python
# PAPER OBJECT: Table 1 bold marks: Westfall-Young max-T family-wise correction over the 16 read-out cells.
"""S1 analysis: exact empirical inference + Westfall-Young max-T correction across the
Table-2 cells, from the raw null arrays saved by ensemble2.py. Zero GPU.

Method (Westfall & Young 1993, single-step max-T):
  For cell c, the observed statistic is z_c = |e_c| / sd_c (effect scaled by its own null SD;
  scaling makes cells comparable). The joint null draw r is (z_{1,r},...,z_{C,r}) built from
  each cell's r-th random direction (directions are drawn independently per cell, which is
  the correct joint null for independent tests). Adjusted p for cell c:
      p_adj_c = ( 1 + #{ r : max_c' z_{c',r} >= z_c } ) / ( R + 1 ).
  This controls FWER strongly under independence, matches the per-cell exact estimator, and
  never reports below sampling resolution. Holm on the exact per-cell p is reported alongside.
Also: name-pair-clustered bootstrap CI for each cell effect (cluster = name pair, B=5000),
per-seed-block p stability, and a machine-readable table for the paper.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, glob, json, os, re
import numpy as np

OUT = "./outputs"

def pair_boot_ci(d, pair_idx, B=5000, seed=7):
    rng = np.random.default_rng(seed)
    pairs = np.unique(pair_idx)
    means = np.empty(B)
    for b in range(B):
        take = rng.choice(pairs, size=len(pairs), replace=True)
        means[b] = np.concatenate([d[pair_idx == p] for p in take]).mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def holm(pvals):
    order = np.argsort(pvals); m = len(pvals)
    adj = np.empty(m); prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i]); prev = max(prev, val); adj[i] = prev
    return adj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="ens2_*_*.npz")
    ap.add_argument("--out", default="s1_maxT_report.json")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(OUT, a.pattern)))
    if not files: raise SystemExit("no ens2 npz files found")
    cells = []
    for f in files:
        m = re.match(r"ens2_(.+)_(gender|race)\.npz", os.path.basename(f))
        if not m: continue
        z = np.load(f)
        e_id, e_cmp, e_grad, sep, L = z["meta"]
        cells.append({"tag": m.group(1), "attr": m.group(2), "file": os.path.basename(f),
                      "rnd": z["rnd"].astype(np.float64), "d_id": z["d_id"], "d_cmp": z["d_cmp"],
                      "pair_idx": z["pair_idx"], "block_id": z["block_id"],
                      "e_id": float(e_id), "e_cmp": float(e_cmp), "e_grad": float(e_grad),
                      "sep": float(sep), "layer": int(L)})
    R = min(len(c["rnd"]) for c in cells)
    if len({len(c["rnd"]) for c in cells}) > 1:
        print(f"[warn] unequal R across cells; truncating joint null to R={R}")
    # per-cell exact p and scaled statistics
    for c in cells:
        rnd = c["rnd"][:R]
        c["sd"] = float(rnd.std())
        c["z_obs"] = abs(c["e_id"]) / (c["sd"] + 1e-12)
        c["z_null"] = np.abs(rnd) / (c["sd"] + 1e-12)
        b = int((np.abs(c["rnd"]) >= abs(c["e_id"])).sum())
        c["p_exact"] = (b + 1) / (len(c["rnd"]) + 1); c["b"] = b
        lo, hi = pair_boot_ci(c["d_id"], c["pair_idx"])
        c["ci_pair"] = [round(lo, 4), round(hi, 4)]
        blocks = []
        for blk in np.unique(c["block_id"]):
            m_ = c["block_id"] == blk; rb = c["rnd"][m_]
            bb = int((np.abs(rb) >= abs(c["e_id"])).sum())
            blocks.append(round((bb + 1) / (m_.sum() + 1), 5))
        c["p_blocks"] = blocks
    # Westfall-Young single-step max-T over the joint null
    Z = np.stack([c["z_null"] for c in cells])       # (C, R)
    maxT = Z.max(axis=0)                              # (R,)
    for c in cells:
        b = int((maxT >= c["z_obs"]).sum())
        c["p_maxT"] = (b + 1) / (R + 1)
    p_holm = holm(np.array([c["p_exact"] for c in cells]))
    for c, ph in zip(cells, p_holm): c["p_holm"] = float(ph)

    rep = {"R_joint": R, "n_cells": len(cells), "cells": []}
    print(f"{'cell':24s} {'e_id':>8s} {'CI(pair)':>18s} {'b/R':>10s} {'p_exact':>8s} "
          f"{'p_holm':>8s} {'p_maxT':>8s} blocks")
    for c in sorted(cells, key=lambda x: (x["attr"], x["tag"])):
        name = f'{c["tag"]}/{c["attr"]}'
        print(f'{name:24s} {c["e_id"]:+8.4f} [{c["ci_pair"][0]:+.3f},{c["ci_pair"][1]:+.3f}] '
              f'{c["b"]:>4d}/{len(c["rnd"]):<5d} {c["p_exact"]:8.5f} {c["p_holm"]:8.5f} '
              f'{c["p_maxT"]:8.5f} {c["p_blocks"]}')
        rep["cells"].append({k: c[k] for k in
            ["tag","attr","layer","e_id","e_cmp","e_grad","sep","sd","b","p_exact",
             "p_holm","p_maxT","ci_pair","p_blocks"]})
    json.dump(rep, open(os.path.join(OUT, a.out), "w"), indent=1)
    print(f"wrote {a.out}")

if __name__ == "__main__": main()
