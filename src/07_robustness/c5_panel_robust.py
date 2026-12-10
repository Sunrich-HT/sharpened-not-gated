#!/usr/bin/env python
# PAPER OBJECT: Matched non-identity concept panel with float64 statistics, shrinkage and AUROC (supplement, Fig. S6 discussion).
"""Concept panel with metrics that make cell exclusion unnecessary.
The fp16 runs produced |d|>300 in five control cells (within-group projection variance
collapse); excluding them selectively censors the control distribution. Fix: (a) all
statistics in float64, (b) shrinkage pooled SD (50% shrink toward the global projection
SD), (c) rank-based AUROC (bounded, variance-free) as the primary comparable metric.
Same stimuli/CV protocol as concept_panel.py; NOTHING is excluded downstream.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concept_panel import CONCEPTS
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = "./outputs"

def auroc(p1, p2):
    """P(proj(group1) > proj(group2)) via Mann-Whitney."""
    c = 0.0
    for x in p1:
        c += float((x > p2).sum()) + 0.5 * float((x == p2).sum())
    return c / (len(p1) * len(p2))

def cv_stats64(G1, G2, folds=5, seed=0):
    rng = np.random.default_rng(seed)
    G1 = G1.astype(np.float64); G2 = G2.astype(np.float64)
    n = G1.shape[0]; idx = rng.permutation(n)
    ds, aucs = [], []
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        d = G1[tr].mean(0) - G2[tr].mean(0); d = d / (np.linalg.norm(d) + 1e-12)
        p1, p2 = G1[te] @ d, G2[te] @ d
        sp = np.sqrt(0.5 * (p1.var(ddof=1) + p2.var(ddof=1)))
        glob = np.concatenate([G1 @ d, G2 @ d]).std(ddof=1)
        sp_shrunk = 0.5 * sp + 0.5 * glob + 1e-12
        ds.append((p1.mean() - p2.mean()) / sp_shrunk)
        aucs.append(auroc(p1, p2))
    return float(np.mean(ds)), float(np.mean(aucs))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--readout_layer", type=int, required=True)
    a = ap.parse_args()
    dev = f"cuda:{a.gpu}"; torch.manual_seed(0); np.random.seed(0)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16,
                                                 device_map=dev, trust_remote_code=True).eval()
    for p in model.parameters(): p.requires_grad_(False)
    N = model.config.num_hidden_layers
    Ls = list(range(0, N+1, 2))

    def resid_all(t):
        ids = tok(t, return_tensors="pt").to(dev)
        with torch.no_grad():
            hs = model(**ids, output_hidden_states=True).hidden_states
        return np.stack([hs[l][0,-1,:].float().cpu().numpy() for l in Ls])

    out = {"tag": a.tag, "model": a.model, "readout_layer": a.readout_layer,
           "metric": "shrunk-d (50% global shrink, fp64) + AUROC", "concepts": {}}
    for cname, (A, B) in CONCEPTS.items():
        RA = np.stack([resid_all(t) for t in A])
        RB = np.stack([resid_all(t) for t in B])
        curve = {}
        for li, L in enumerate(Ls):
            d, auc = cv_stats64(RA[:, li, :], RB[:, li, :])
            curve[str(L)] = {"d_shrunk": round(d, 2), "auroc": round(auc, 3)}
        ro = str(min(Ls, key=lambda x: abs(x - a.readout_layer)))
        peak = max(curve, key=lambda k: abs(curve[k]["d_shrunk"]))
        out["concepts"][cname] = {"curve": curve,
                                  "readout_d_shrunk": curve[ro]["d_shrunk"],
                                  "readout_auroc": curve[ro]["auroc"],
                                  "peak_layer": int(peak), "peak_d_shrunk": curve[peak]["d_shrunk"],
                                  "peak_auroc": curve[peak]["auroc"]}
        print(f"[{a.tag}] {cname}: readout d={curve[ro]['d_shrunk']:+.1f} auc={curve[ro]['auroc']:.3f}",
              flush=True)
        json.dump(out, open(os.path.join(OUT, f"c5_panel_{a.tag}.json"), "w"), indent=1)
    print(f"[{a.tag}] wrote c5_panel_{a.tag}.json", flush=True)

if __name__ == "__main__": main()
