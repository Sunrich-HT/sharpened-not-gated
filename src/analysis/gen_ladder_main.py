#!/usr/bin/env python3
# PAPER OBJECT: Emits main-paper Table 2 (our SFT+DPO ladder against released instruct checkpoints) and its excess range.
"""Emit the main-paper ladder table (Table 3) and the excess range for the prose.

Reports the END of each ladder (after DPO) where available, falling back to the SFT rung
and flagging it, so the table is always internally labelled with the rung it reports.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import json, os, sys
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "outputs"
BASE_ENS = {"Qwen2.5-7B": "ens2_exp_qwen25_base", "Gemma-2-9B": "ens2_gemma_base",
            "Mistral-7B": "ens2_exp_mistral_base", "OLMo-2-7B": "ens2_olmo_base"}
BASE_C = {"Qwen2.5-7B": -0.00923, "Gemma-2-9B": -0.00089,
          "Mistral-7B": -0.01619, "OLMo-2-7B": -0.01054}
LAD = [("Qwen2.5-7B", "carries", [("q25", 0), ("q25s1", 1), ("q25s2", 2)]),
       ("Gemma-2-9B", "carries", [("gem0", 0), ("gem1", 1), ("gem2", 2)]),
       ("Mistral-7B", "neutral", [("mis0", 0)]),
       ("OLMo-2-7B", "neutral", [("olm0", 0)])]


def g(f):
    p = os.path.join(D, f + ".json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return d["attrs"]["gender"] if "attrs" in d else d


rows, excess = [], []
for name, kind, seeds in LAD:
    b = g(BASE_ENS[name])
    if not b:
        continue
    bid, bcmp, bC = abs(b["identity"]), b["competence"], BASE_C[name]
    best = None
    for r in ("dpo", "sft"):                     # prefer the end of the ladder
        e = [g(f"ens2_{t}_{r}") for t, _ in seeds]
        e = [x for x in e if x]
        c = [g(f"s2_curve_{t}_{r}") for t, _ in seeds]
        c = [x["C_unit_local_slope"] for x in c if x]
        if e:
            best = (r, e, c)
            break
    if not best:
        continue
    r, e, c = best
    rid = np.mean([abs(x["identity"]) for x in e]) / bid
    rcm = np.mean([x["competence"] for x in e]) / bcmp
    rC = (np.mean(c) / abs(bC)) if c else float("nan")
    ex = rid / rcm
    excess.append(ex)
    rows.append((name, kind, r, len(e), rid, rC, ex))

fmtC = lambda v: ("$%.2f\\times$" % abs(v)) if v == v else "--"
L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
     r"\caption{Our SFT and DPO pass against released instruct checkpoints. Ours: T\"ulu-3 "
   r"pipeline with low-rank adaptation (LoRA), measured at the fixed read-out layer "
   r"(Qwen2.5-7B and Gemma-2-9B: mean of three DPO seeds). Base bias: female-favoring "
   r"decision bias in the base checkpoint (Table~S14). Excess: $\Delta_{\mathrm{id}}$ ratio "
   r"over $\Delta_{\mathrm{comp}}$ ratio. Per-seed results: Table~S21.}",
     r"\label{tab:ladder}", r"\begin{tabular}{llccc}", r"\toprule",
     r"Model & Source & Base bias & $\Delta_{\mathrm{id}}$ & $C$ & excess \\",
     r"\midrule"]
for name, kind, r, n, rid, rC, ex in rows:
    L.append(f"{name} ({n}$\\times${r.upper()}) & {kind} & ${rid:.2f}\\times$ & {fmtC(rC)} & ${ex:.2f}$ \\\\")
L += [r"\midrule",
      r"\multicolumn{2}{l}{\emph{released instruct, same measure}} & & & \\",
      r"Qwen3-8B & carries & $2.32\times$ & $2.58\times$ & $\mathbf{1.38}$ \\",
      r"Gemma-2-9B & carries & $5.68\times$ & $6.22\times$ & $\mathbf{1.39}$ \\",
      r"Llama-3.1-8B & neutral & $1.09\times$ & $1.14\times$ & $0.51$ \\",
      r"\bottomrule", r"\end{tabular}", r"\end{table}"]
print("\n".join(L))
if excess:
    print("\nexcess range: " + "$%.2f$--$%.2f$" % (min(excess), max(excess)))
