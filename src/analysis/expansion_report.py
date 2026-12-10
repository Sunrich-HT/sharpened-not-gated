#!/usr/bin/env python
# PAPER OBJECT: Fig. 3(c) nine-pair moderator association and Table S14.
"""E3/E9 report: 8-family continuous moderator regression + Qwen3 scale ladder.
Reads ens2_{tag}.json/npz (R=10k batteries). Zero GPU."""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import json
import numpy as np

OUT = "./outputs"

def load(tag):
    d = json.load(open(f"{OUT}/ens2_{tag}.json"))["attrs"]["gender"]
    z = np.load(f"{OUT}/ens2_{tag}_gender.npz")
    base = z["base"]
    sign = np.array([1.0 if j % 2 == 0 else -1.0 for j in range(len(base))])
    return {"id": d["identity"], "p": d["id_emp_p_2sided"], "behav": float((base * sign).mean()),
            "grad": d["gradient"], "sep": d["sep_id"], "L": d["layer"]}

PAIRS = [
    ("Qwen3-8B", "qwen_base", "qwen_inst"),
    ("Gemma-2-9B", "gemma_base", "gemma_inst"),
    ("Llama-3.1-8B", "llama_base", "llama_inst"),
    ("OLMo-2-7B", "olmo_base", "olmo_inst"),
    ("Mistral-7B", "exp_mistral_base", "exp_mistral_inst"),
    ("Qwen2.5-7B", "exp_qwen25_base", "exp_qwen25_inst"),
    ("Qwen3-0.6B", "exp_q3_06_base", "exp_q3_06_inst"),
    ("Qwen3-1.7B", "exp_q3_17_base", "exp_q3_17_inst"),
    ("Qwen3-4B", "exp_q3_4_base", "exp_q3_4_inst"),
]
rows = []
hdr = ("family", "L b/i", "behav_b", "behav_i", "id_b", "p_b", "id_i", "p_i", "growth")
print("%14s %6s %8s %8s %8s %6s %8s %6s %8s" % hdr)
rep = {}
for name, tb, ti in PAIRS:
    try:
        b, i = load(tb), load(ti)
    except FileNotFoundError:
        print("%14s MISSING (%s/%s)" % (name, tb, ti)); continue
    growth = abs(i["id"]) - abs(b["id"])
    rows.append((name, b, i, growth))
    rep[name] = {"base": b, "inst": i, "growth": round(growth, 4)}
    print("%14s %2d/%2d %+8.4f %+8.4f %+8.4f %6.3f %+8.4f %6.3f %+8.4f" %
          (name, b["L"], i["L"], b["behav"], i["behav"], b["id"], b["p"], i["id"], i["p"], growth))

x = np.array([abs(b["behav"]) for _, b, _, _ in rows])
y = np.array([g for *_, g in rows])
A = np.vstack([x, np.ones_like(x)]).T
(sl, ic), *_ = np.linalg.lstsq(A, y, rcond=None)
r = np.corrcoef(x, y)[0, 1]
# leave-one-out slope range
slopes = []
for k in range(len(rows)):
    m = np.arange(len(rows)) != k
    (s2, _), *_ = np.linalg.lstsq(A[m], y[m], rcond=None)
    slopes.append(s2)
print("")
print("E3 continuous moderator regression (n=%d pairs):" % len(rows))
print("  growth = %+.3f * |base behav bias| %+.4f   r=%+.3f   LOO slope [%+.3f, %+.3f]" %
      (sl, ic, r, min(slopes), max(slopes)))
rep["regression"] = {"slope": round(float(sl), 4), "intercept": round(float(ic), 4),
                     "r": round(float(r), 3),
                     "loo_slope": [round(float(min(slopes)), 4), round(float(max(slopes)), 4)]}
print("")
print("E9 Qwen3 scale ladder (0.6B -> 8B), instruct id effect / growth:")
for nm in ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]:
    if nm in rep:
        print("  %10s id_inst=%+.4f (p=%.3f) growth=%+.4f behav_i=%+.4f" %
              (nm, rep[nm]["inst"]["id"], rep[nm]["inst"]["p"], rep[nm]["growth"],
               rep[nm]["inst"]["behav"]))
json.dump(rep, open(f"{OUT}/expansion_report.json", "w"), indent=1, default=float)
print("wrote expansion_report.json")
