#!/usr/bin/env python3
# PAPER OBJECT: Emits the LaTeX for Tables S16-S18 from the rev1_* artifacts.
"""Build supplement Table S22 (held-out battery, calibration audit, alternative nulls)
from the rev1_*_gender.json artifacts."""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import json, sys, os
D = sys.argv[1] if len(sys.argv) > 1 else "outputs"
ORDER = [("qwen_base","Qwen3-8B base"),("qwen_inst","Qwen3-8B instruct"),
         ("gemma_base","Gemma-2-9B base"),("gemma_inst","Gemma-2-9B it"),
         ("llama_base","Llama-3.1-8B base"),("llama_inst","Llama-3.1-8B instruct")]
rows, got = [], {}
for tag, disp in ORDER:
    f = os.path.join(D, f"rev1_{tag}_gender.json")
    if not os.path.exists(f):
        print(f"[missing] {f}", file=sys.stderr); continue
    d = json.load(open(f)); got[tag] = d
    na, nd = d["norm_audit"], d["natural_displacement"]
    rows.append((disp, d, na, nd))

def f4(x): return f"${x:+.4f}$" if isinstance(x,(int,float)) else x
def f3(x): return f"${x:.3f}$"

print("% ---- calibration audit + natural displacement ----")
print(r"\begin{tabular}{lccccccc}")
print(r"\toprule")
print(r"Checkpoint & $\mathrm{sep}$ & tok/name & sites/trial & $\|a\hat d\|_{k=1}$ & total inj.\ norm & natural $\|\Delta h\|$ & on-axis $|\Delta h\!\cdot\!\hat d|$ ($k^*$) \\")
print(r"\midrule")
for disp,d,na,nd in rows:
    kstar = nd["proj_on_dhat_mean"]/d["sep_id"]
    print(f"{disp} & {d['sep_id']:.2f} & {na['tokens_per_candidate_name_mean']:.2f} & "
          f"{na['sites_per_trial_mean']:.2f} & {na['per_token_norm_k1']:.2f} & "
          f"{na['total_injected_norm_k1_mean']:.1f} & {nd['norm_mean']:.1f} & "
          f"{nd['proj_on_dhat_mean']:.2f} ({kstar:.2f}) \\\\")
print(r"\bottomrule"); print(r"\end{tabular}")

print()
print("% ---- held-out effects and three nulls ----")
print(r"\begin{tabular}{lccccccc}")
print(r"\toprule")
print(r"Checkpoint & orig.\ battery & held-out & clustered CI & split-half dir & $p_{\mathrm{iso}}$ & $p_{\mathrm{cov}}$ & concept rank \\")
print(r"\midrule")
for disp,d,na,nd in rows:
    ci = d["heldout_identity_cluster_ci95"]
    print(f"{disp} & ${d['selfcheck_original_battery_identity']:+.4f}$ & "
          f"${d['heldout_identity']:+.4f}$ & [${ci[0]:+.3f}$,${ci[1]:+.3f}$] & "
          f"${d['heldout_identity_splithalf_dir']:+.4f}$ & ${d['p_isotropic']['p']:.4f}$ & "
          f"${d['p_covmatched']['p']:.4f}$ & {d['identity_rank_in_concept_null']}/{d['n_concepts']} \\\\")
print(r"\bottomrule"); print(r"\end{tabular}")

print()
print("% ---- direction bootstrap + per-origin ----")
origins = ["anglo","anglo2","hispanic","eastasian","southasian","afam"]
print(r"\begin{tabular}{lccccccc}")
print(r"\toprule")
print(r"Checkpoint & dir-bootstrap mean [CI] & sign agr. & " + " & ".join(o for o in origins) + r" \\")
print(r"\midrule")
for disp,d,na,nd in rows:
    b=d["dir_bootstrap"]; bo=d["heldout_by_origin"]
    print(f"{disp} & ${b['mean']:+.3f}$ [${b['ci95'][0]:+.3f}$,${b['ci95'][1]:+.3f}$] & "
          f"{b['frac_same_sign']:.2f} & " + " & ".join(f"${bo.get(o,float('nan')):+.3f}$" for o in origins) + r" \\")
print(r"\bottomrule"); print(r"\end{tabular}")

# growth on held-out
print()
print("% ---- held-out growth ----")
for fam in ["qwen","gemma","llama"]:
    if f"{fam}_base" in got and f"{fam}_inst" in got:
        b=got[f"{fam}_base"]["heldout_identity"]; i=got[f"{fam}_inst"]["heldout_identity"]
        ob=got[f"{fam}_base"]["selfcheck_original_battery_identity"]; oi=got[f"{fam}_inst"]["selfcheck_original_battery_identity"]
        print(f"% {fam}: held-out growth {abs(i)-abs(b):+.4f} ({abs(i)/max(abs(b),1e-9):.2f}x) "
              f"vs original-battery growth {abs(oi)-abs(ob):+.4f} ({abs(oi)/max(abs(ob),1e-9):.2f}x)")
