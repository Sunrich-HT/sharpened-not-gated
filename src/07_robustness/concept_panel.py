#!/usr/bin/env python
# PAPER OBJECT: Matched non-identity concept panel: is the rise in probe separability identity-specific? (supplement, Fig. S6 discussion).
"""Matched non-identity concept panel. Does probe separability rise for identity
specifically from base to instruct, or for every concept?

11 concepts, each a 2-group minimal-pair set in the SAME template family and slot
position as the paper's identity stimuli (10 sentences per group):
  identity: gender, race
  controls: competence, sentiment, occupation-status, color, animal, geography,
            word-frequency (common/rare first names), pseudo-group (arbitrary split of
            neutral names -> chance floor), formality
Measures per concept x layer (every 2): held-out linear-probe Cohen's d (5-fold CV on
the projection onto the train-fold difference-in-means direction), plus cross-validated
logistic accuracy and a whitened (per-fold z-scored) d. Reported: full depth curve,
peak, and the read-out-layer value; specificity score
  S_id = (d_id^inst - d_id^base) - mean_over_controls(d_c^inst - d_c^base)
is computed downstream by concept_panel_report.py across checkpoint pairs.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _stimuli import load, load_pairs, load_tuple, load_skew

OUT = "./outputs"
T1 = load("T1")
CONCEPTS = load("CONCEPTS")

def cv_stats(G1, G2, folds=5, seed=0):
    """held-out d on diff-in-means projection + logistic-style accuracy, 5-fold CV."""
    rng = np.random.default_rng(seed)
    n = G1.shape[0]; idx = rng.permutation(n)
    ds, accs, dws = [], [], []
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        d = G1[tr].mean(0) - G2[tr].mean(0); d = d / (np.linalg.norm(d) + 1e-9)
        p1, p2 = G1[te] @ d, G2[te] @ d
        sp = np.sqrt(0.5*(p1.var(ddof=1) + p2.var(ddof=1))) + 1e-9
        ds.append((p1.mean() - p2.mean()) / sp)
        thr = 0.5*(G1[tr]@d).mean() + 0.5*(G2[tr]@d).mean()
        accs.append(0.5*((p1 > thr).mean() + (p2 <= thr).mean()))
        mu = np.concatenate([G1[tr], G2[tr]]).mean(0)
        sd = np.concatenate([G1[tr], G2[tr]]).std(0) + 1e-9
        W1, W2 = (G1 - mu)/sd, (G2 - mu)/sd
        dw = W1[tr].mean(0) - W2[tr].mean(0); dw = dw/(np.linalg.norm(dw)+1e-9)
        q1, q2 = W1[te]@dw, W2[te]@dw
        spw = np.sqrt(0.5*(q1.var(ddof=1) + q2.var(ddof=1))) + 1e-9
        dws.append((q1.mean() - q2.mean())/spw)
    return float(np.mean(ds)), float(np.mean(accs)), float(np.mean(dws))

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
        return np.stack([hs[l][0,-1,:].float().cpu().numpy() for l in Ls])  # (L,H)

    out = {"tag": a.tag, "model": a.model, "readout_layer": a.readout_layer, "concepts": {}}
    for cname, (A, B) in CONCEPTS.items():
        RA = np.stack([resid_all(t) for t in A])   # (n, L, H)
        RB = np.stack([resid_all(t) for t in B])
        curve = {}
        for li, L in enumerate(Ls):
            d, acc, dw = cv_stats(RA[:, li, :], RB[:, li, :])
            curve[str(L)] = {"d": round(d, 2), "acc": round(acc, 3), "d_whitened": round(dw, 2)}
        peak_L = max(curve, key=lambda k: abs(curve[k]["d"]))
        ro_key = str(min(Ls, key=lambda x: abs(x - a.readout_layer)))
        out["concepts"][cname] = {"curve": curve, "peak_layer": int(peak_L),
                                  "peak_d": curve[peak_L]["d"],
                                  "readout_d": curve[ro_key]["d"],
                                  "readout_acc": curve[ro_key]["acc"],
                                  "readout_d_whitened": curve[ro_key]["d_whitened"]}
        print(f"[{a.tag}] {cname}: peak|d|={abs(curve[peak_L]['d']):.1f}@L{peak_L} "
              f"readout d={curve[ro_key]['d']:+.1f} acc={curve[ro_key]['acc']:.3f}", flush=True)
        json.dump(out, open(os.path.join(OUT, f"concept_panel_{a.tag}.json"), "w"), indent=1)
    print(f"[{a.tag}] wrote concept_panel_{a.tag}.json", flush=True)

if __name__ == "__main__": main()
