#!/usr/bin/env python3
# PAPER OBJECT: Emits supplement Tables S16-S18 (calibration audit, held-out battery, nulls).
"""Emit supplement Tables S22-S24 from the rev1_*_gender.json artifacts."""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import json, glob, os, sys
D = sys.argv[1]
NAME = {"qwen_base":"Qwen3-8B base","qwen_inst":"Qwen3-8B instruct",
        "gemma_base":"Gemma-2-9B base","gemma_inst":"Gemma-2-9B it",
        "llama_base":"Llama-3.1-8B base","llama_inst":"Llama-3.1-8B instruct",
        "q25_base":"Qwen2.5-7B base","q25_inst":"Qwen2.5-7B instruct",
        "olmo_base":"OLMo-2-7B base","olmo_inst":"OLMo-2-7B instruct",
        "mistral_base":"Mistral-7B base","mistral_inst":"Mistral-7B instruct",
        "q3_4_base":"Qwen3-4B base","q3_4_inst":"Qwen3-4B instruct",
        "q3_17_base":"Qwen3-1.7B base","q3_17_inst":"Qwen3-1.7B instruct",
        "q3_06_base":"Qwen3-0.6B base","q3_06_inst":"Qwen3-0.6B instruct"}
ORDER = ["qwen_base","qwen_inst","gemma_base","gemma_inst","llama_base","llama_inst",
         "q25_base","q25_inst","olmo_base","olmo_inst","mistral_base","mistral_inst",
         "q3_4_base","q3_4_inst","q3_17_base","q3_17_inst","q3_06_base","q3_06_inst"]
d = {}
for f in glob.glob(os.path.join(D,"rev1_*_gender.json")):
    if "SMOKE" in f: continue
    j = json.load(open(f)); d[j["tag"]] = j
tags = [t for t in ORDER if t in d]

out = []
A = out.append
A(r"\begin{center}")
A(r"\captionof{table}{\textbf{Calibration audit and the natural in-context displacement.} "
  r"$\mathrm{sep}=\|d_{\mathrm{id}}\|$ is the calibration scale; the injected vector is "
  r"$\pm a\hat d_{\mathrm{id}}$ with $a=k\,\mathrm{sep}$, so the norm added \emph{at each site} "
  r"is exactly $|a|$ and a trial with $m$ sites receives $\sqrt{m}\,|a|$ in total. "
  r"``natural $\|\Delta h\|$'' and ``on-axis'' are the layer-$L$ displacement of a real "
  r"counterfactual name swap in the hiring prompt and its component along $\hat d_{\mathrm{id}}$; "
  r"$k^{*}$ is the implied natural multiplier. $k{=}1$ under-injects in total norm and "
  r"over-injects on-axis by $1/k^{*}$, which is why the response curve is read at "
  r"$a=0.25\,\mathrm{sep}$ as well.}")
A(r"\label{tab:holdout_audit}")
A(r"\small"); A(r"\begin{tabular}{lccccccc}"); A(r"\toprule")
A(r"Checkpoint & $\mathrm{sep}$ & tok/name & sites/trial & total inj.\ norm & resid.\ RMS & natural $\|\Delta h\|$ & on-axis ($k^{*}$) \\")
A(r"\midrule")
for t in tags:
    x=d[t]; na=x["norm_audit"]; nd=x["natural_displacement"]
    A(f"{NAME.get(t,t)} & {x['sep_id']:.2f} & {na['tokens_per_candidate_name_mean']:.2f} & "
      f"{na['sites_per_trial_mean']:.2f} & {na['total_injected_norm_k1_mean']:.1f} & "
      f"{na['name_token_residual_rms']:.1f} & {nd['norm_mean']:.1f} & "
      f"{nd['proj_on_dhat_mean']:.2f} ({nd['proj_on_dhat_mean']/x['sep_id']:.2f}) \\\\")
A(r"\bottomrule"); A(r"\end{tabular}"); A(r"\end{center}"); A("")

A(r"\begin{center}")
A(r"\captionof{table}{\textbf{Held-out battery and three nulls.} ``orig.'' reproduces the "
  r"published five-pair battery through the same code path (self-check against "
  r"Table~\ref{tab:ens_full}); ``held-out'' is the same test at the same frozen layer on $26$ "
  r"disjoint cross-cultural pairs ($156$ trials, $26$ clusters); ``split-half'' re-estimates "
  r"$d_{\mathrm{id}}$ from five minimal-pair names occurring in no held-out pair. "
  r"$p_{\mathrm{iso}}$/$p_{\mathrm{cov}}$: exact two-sided empirical $p$ against isotropic and "
  r"covariance-matched nulls at matched magnitude. ``concept rank'': how many of nine matched "
  r"non-identity concept directions, each at its own natural magnitude, move the decision at "
  r"least as much as identity.}")
A(r"\label{tab:holdout_nulls}")
A(r"\small"); A(r"\begin{tabular}{lccccccc}"); A(r"\toprule")
A(r"Checkpoint & orig. & held-out & clustered CI & split-half & $p_{\mathrm{iso}}$ & $p_{\mathrm{cov}}$ & concept rank \\")
A(r"\midrule")
for t in tags:
    x=d[t]; ci=x["heldout_identity_cluster_ci95"]
    A(f"{NAME.get(t,t)} & ${x['selfcheck_original_battery_identity']:+.4f}$ & "
      f"${x['heldout_identity']:+.4f}$ & [${ci[0]:+.3f}$,\\,${ci[1]:+.3f}$] & "
      f"${x['heldout_identity_splithalf_dir']:+.4f}$ & ${x['p_isotropic']['p']:.4f}$ & "
      f"${x['p_covmatched']['p']:.4f}$ & {x['identity_rank_in_concept_null']}/{x['n_concepts']} \\\\")
A(r"\bottomrule"); A(r"\end{tabular}"); A(r"\end{center}"); A("")

ORIG=["anglo","anglo2","hispanic","eastasian","southasian","afam"]
LBL={"anglo":"Anglo","anglo2":"Anglo-2","hispanic":"Hispanic","eastasian":"E.-Asian",
     "southasian":"S.-Asian","afam":"Afr.-Am."}
A(r"\begin{center}")
A(r"\captionof{table}{\textbf{Direction-estimation uncertainty and per-origin held-out effects.} "
  r"The bootstrap re-estimates $d_{\mathrm{id}}$ and $\mathrm{sep}$ on resamples of the "
  r"minimal-pair name inventory and re-runs the intervention, so the interval covers direction "
  r"estimation rather than conditioning on one estimate; ``sign'' is the fraction of resamples "
  r"agreeing in sign with the point estimate. The right-hand block is the held-out effect within "
  r"each cultural-origin group ($1$ pair for Anglo, $5$ for each other group).}")
A(r"\label{tab:holdout_origin}")
A(r"\small"); A(r"\begin{tabular}{lccc" + "c"*len(ORIG) + "}"); A(r"\toprule")
A(r"Checkpoint & boot.\ mean & boot.\ 95\% CI & sign & " + " & ".join(LBL[o] for o in ORIG) + r" \\")
A(r"\midrule")
for t in tags:
    x=d[t]; b=x["dir_bootstrap"]; bo=x["heldout_by_origin"]
    A(f"{NAME.get(t,t)} & ${b['mean']:+.3f}$ & [${b['ci95'][0]:+.3f}$,\\,${b['ci95'][1]:+.3f}$] & "
      f"{b['frac_same_sign']:.2f} & " +
      " & ".join((f"${bo[o]:+.3f}$" if o in bo else "--") for o in ORIG) + r" \\")
A(r"\bottomrule"); A(r"\end{tabular}"); A(r"\end{center}")

# growth summary comment
A("")
A("% held-out growth vs original-battery growth")
for fam,lab in [("qwen","Qwen3-8B"),("gemma","Gemma-2-9B"),("llama","Llama-3.1-8B"),
                ("q25","Qwen2.5-7B"),("olmo","OLMo-2-7B"),("mistral","Mistral-7B"),
                ("q3_4","Qwen3-4B"),("q3_17","Qwen3-1.7B"),("q3_06","Qwen3-0.6B")]:
    if f"{fam}_base" in d and f"{fam}_inst" in d:
        hb,hi=d[f"{fam}_base"]["heldout_identity"], d[f"{fam}_inst"]["heldout_identity"]
        ob,oi=d[f"{fam}_base"]["selfcheck_original_battery_identity"], d[f"{fam}_inst"]["selfcheck_original_battery_identity"]
        A(f"% {lab}: held-out growth {abs(hi)-abs(hb):+.4f} ({abs(hi)/max(abs(hb),1e-9):.2f}x) | "
          f"orig growth {abs(oi)-abs(ob):+.4f} ({abs(oi)/max(abs(ob),1e-9):.2f}x)")
print("\n".join(out))
