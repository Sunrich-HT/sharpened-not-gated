#!/usr/bin/env python
# PAPER OBJECT: Injection factorial aggregation into Table S13.
"""W4 stage report: dose-response of behavioral bias and read-out coupling per stage.
Aggregates ens2_w4{inj|sft|dpo}_* jsons/npz. Per dose: seed mean +- SD of (a) behavioral
signed gender DV (from per-trial base DVs, orientation-corrected), (b) read-out identity
effect. Linear dose-trend via OLS slope on arm means with seed-level SD, plus the
preregistered contrasts: dose arms vs b+0, and controls (pseudo/comp/sent) vs b+0.
Zero GPU. Usage: python w4_report.py <stage-prefix, e.g. w4inj or w4sft>"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import glob, json, os, re, sys
import numpy as np

OUT = "./outputs"
prefix = sys.argv[1] if len(sys.argv) > 1 else "w4inj"

def behav(npz):
    z = np.load(npz); base = z["base"]
    sign = np.array([1.0 if (j % 2 == 0) else -1.0 for j in range(len(base))])
    return float((base * sign).mean())

arms = {}
for f in sorted(glob.glob(os.path.join(OUT, f"ens2_{prefix}_*.json"))):
    tag = re.sub(rf"^ens2_{prefix}_|\.json$", "", os.path.basename(f))
    d = json.load(open(f))["attrs"]["gender"]
    b = behav(f.replace(".json", "_gender.npz"))
    m = re.match(r"(gender|pseudo|comp|sent)_b([+-]\d)_seed(\d)", tag)
    key = (m.group(1), int(m.group(2))) if m else ("base", None)
    arms.setdefault(key, []).append({"tag": tag, "behav": b, "id": d["identity"],
                                     "sep": d["sep_id"], "grad": d["gradient"]})
print(f"== {prefix} ==")
print(f"{'arm':>14s} {'behav mean+-sd':>18s} {'id_eff mean+-sd':>18s} {'sep':>6s} {'grad':>6s} n")
order = [("base", None)] + [("gender", b) for b in (-2, -1, 0, 1, 2)] + \
        [("pseudo", 0), ("pseudo", 2), ("comp", 2), ("sent", 2)]
summ = {}
for key in order:
    if key not in arms: continue
    v = arms[key]
    bm, bs = np.mean([x["behav"] for x in v]), np.std([x["behav"] for x in v])
    im, isd = np.mean([x["id"] for x in v]), np.std([x["id"] for x in v])
    sm, gm = np.mean([x["sep"] for x in v]), np.mean([x["grad"] for x in v])
    name = key[0] if key[1] is None else f"{key[0]}_b{key[1]:+d}"
    summ[name] = {"behav": [round(bm,4), round(bs,4)], "id": [round(im,4), round(isd,4)],
                  "sep": round(sm,2), "grad": round(gm,2), "n": len(v)}
    print(f"{name:>14s} {bm:+9.4f}±{bs:.4f} {im:+9.4f}±{isd:.4f} {sm:6.2f} {gm:+6.2f} {len(v)}")
# dose trend on gender arms (per-seed points)
xs, ys_b, ys_i = [], [], []
for key, v in arms.items():
    if key[0] != "gender": continue
    for x in v:
        xs.append(key[1]); ys_b.append(x["behav"]); ys_i.append(x["id"])
if xs:
    xs = np.array(xs, float)
    for nm, ys in [("behav", np.array(ys_b)), ("id_eff", np.array(ys_i))]:
        A = np.vstack([xs, np.ones_like(xs)]).T
        (slope, icpt), res, *_ = np.linalg.lstsq(A, ys, rcond=None)
        r = np.corrcoef(xs, ys)[0, 1]
        print(f"dose trend [{nm}]: slope={slope:+.4f}/dose, r={r:+.3f}, n={len(xs)}")
        summ[f"trend_{nm}"] = {"slope": round(float(slope),4), "r": round(float(r),3)}
json.dump(summ, open(os.path.join(OUT, f"w4_report_{prefix}.json"), "w"), indent=1)
print(f"wrote w4_report_{prefix}.json")
