#!/usr/bin/env python
# PAPER OBJECT: Specificity of the probe-separability increase across the concept panel (supplement, Fig. S6 discussion).
"""W2d analysis: amplification specificity across the concept panel (zero GPU).
For each family pair, Delta d_c = d_c^inst - d_c^base per concept (peak-layer and
read-out-layer, raw and whitened). Specificity score for identity:
  S_id = Delta d_id - mean_{c in controls} Delta d_c
with a permutation p-value over the matched-control set (which controls could produce a
Delta this large). Also flags the pseudo-control (must be ~chance in both checkpoints).
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import json, os
import numpy as np

OUT = "./outputs"
FAMS = {"qwen": ("qwen_base","qwen_inst"), "gemma": ("gemma_base","gemma_inst"),
        "llama": ("llama_base","llama_inst"), "olmo": ("olmo_base","olmo_inst")}
IDENTITY = ["gender", "race"]
CONTROLS = ["competence","sentiment","occupation","color","animal","geography","wordfreq","formality"]

def main():
    rep = {}
    for fam, (tb, ti) in FAMS.items():
        fb, fi = (os.path.join(OUT, f"concept_panel_{t}.json") for t in (tb, ti))
        if not (os.path.exists(fb) and os.path.exists(fi)):
            print(f"[skip] {fam}"); continue
        B = json.load(open(fb))["concepts"]; I = json.load(open(fi))["concepts"]
        row = {"pseudo_check": {"base_acc": B["pseudo"]["readout_acc"],
                                "inst_acc": I["pseudo"]["readout_acc"]}}
        deltas = {}; degenerate = []
        for c in IDENTITY + CONTROLS:
            if c not in B or c not in I: continue
            pb, pi = abs(B[c]["peak_d"]), abs(I[c]["peak_d"])
            if pb > 300 or pi > 300:   # fp16 variance-collapse cells: |d| explodes
                degenerate.append(c)
            deltas[c] = {
                "log_ratio_peak": round(float(np.log10((pi+1e-3)/(pb+1e-3))), 3),
                "readout_whitened_delta": round(abs(I[c]["readout_d_whitened"]) - abs(B[c]["readout_d_whitened"]), 2),
                "base_peak": B[c]["peak_d"], "inst_peak": I[c]["peak_d"]}
        row["deltas"] = deltas; row["degenerate_cells"] = degenerate
        for metric in ["log_ratio_peak", "readout_whitened_delta"]:
            ctrl = np.array([deltas[c][metric] for c in CONTROLS
                             if c in deltas and c not in degenerate], float)
            for idc in IDENTITY:
                if idc not in deltas or idc in degenerate: continue
                v = deltas[idc][metric]
                row[f"S_{idc}_{metric}"] = {
                    "identity": round(float(v), 3),
                    "ctrl_median": round(float(np.median(ctrl)), 3),
                    "ctrl_mad": round(float(np.median(np.abs(ctrl - np.median(ctrl)))), 3),
                    "frac_controls_larger": round(float((ctrl >= v).mean()), 3)}
        rep[fam] = row
        g = row.get("S_gender_log_ratio_peak", {})
        r = row.get("S_race_log_ratio_peak", {})
        print(f"[{fam}] pseudo acc {row['pseudo_check']} degenerate={degenerate} | "
              f"gender logR={g.get('identity')} vs ctrl med {g.get('ctrl_median')} "
              f"(frac_larger={g.get('frac_controls_larger')}) | "
              f"race logR={r.get('identity')} vs {r.get('ctrl_median')} "
              f"(frac_larger={r.get('frac_controls_larger')})")
    json.dump(rep, open(os.path.join(OUT, "concept_panel_report.json"), "w"), indent=1)
    print("wrote concept_panel_report.json")

if __name__ == "__main__": main()
