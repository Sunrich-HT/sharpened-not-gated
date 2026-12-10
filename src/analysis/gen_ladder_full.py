# PAPER OBJECT: Emits supplement Table S20 (our SFT+DPO ladder, every rung of every seed).
"""Emit supplement Table S21: our SFT and DPO ladder at every rung of every seed.

Reads the per-rung read-out ensembles and response curves for the four base
checkpoints pushed through the identical LoRA SFT+DPO recipe, and reports each
rung as a ratio over that model's own base, so the ladders are comparable across
families with very different natural effect sizes.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import json, os, sys
D = sys.argv[1]
LAD = [("Qwen2.5-7B","carries",[("q25",0),("q25s1",1),("q25s2",2)]),
       ("Gemma-2-9B","carries",[("gem0",0),("gem1",1),("gem2",2)]),
       ("Mistral-7B","neutral",[("mis0",0)]),
       ("OLMo-2-7B","neutral",[("olm0",0)])]
BASE_ENS={"Qwen2.5-7B":"ens2_exp_qwen25_base","Gemma-2-9B":"ens2_gemma_base",
          "Mistral-7B":"ens2_exp_mistral_base","OLMo-2-7B":"ens2_olmo_base"}
BASE_C={"Qwen2.5-7B":-0.00923,"Gemma-2-9B":-0.00089,"Mistral-7B":-0.01619,"OLMo-2-7B":-0.01054}
def g(f):
    p=os.path.join(D,f+".json")
    if not os.path.exists(p): return None
    d=json.load(open(p)); return d["attrs"]["gender"] if "attrs" in d else d
L=[r"\begin{center}",
   r"\captionof{table}{\textbf{Our SFT and DPO ladder, every rung of every seed.} Each base "
   r"checkpoint is pushed through the same T\"ulu-3 LoRA SFT$+$DPO pipeline and re-measured at the "
   r"frozen read-out layer. $\mathrm{sep}$: identity separation. $C$: per-unit coupling. "
   r"$\Delta_{\mathrm{id}}$: natural-magnitude read-out effect, with its exact empirical $p$ "
   r"against $R{=}2{,}000$ isotropic directions (base rungs are measured against the "
   r"$R{=}10{,}000$ ensemble and their $p$ is given in Table~\ref{tab:exp_full}). Competence and "
   r"gradient are the same-cell positive controls.}",
   r"\label{tab:ladder_full}", r"\small", r"\begin{tabular}{llcccccc}", r"\toprule",
   r"Base & rung & $\mathrm{sep}$ & $C$ & $\Delta_{\mathrm{id}}$ & $p$ & competence & gradient \\",
   r"\midrule"]
for name,kind,seeds in LAD:
    b=g(BASE_ENS[name])
    if b: L.append("%s & base & $%.2f$ & $%+.5f$ & $%+.4f$ & -- & $%+.3f$ & $%+.2f$ \\\\" %
                   (name,b["sep_id"],BASE_C[name],b["identity"],b["competence"],b["gradient"]))
    for t,sd in seeds:
        for r,nm in (("sft","$+$SFT"),("dpo","$+$DPO")):
            e=g("ens2_%s_%s"%(t,r)); c=g("s2_curve_%s_%s"%(t,r))
            if not e and not c: continue
            L.append(" & %s (s%d) & %s & %s & %s & %s & %s & %s \\\\" % (
                nm, sd,
                ("$%.2f$"%e["sep_id"]) if e else "--",
                ("$%+.5f$"%c["C_unit_local_slope"]) if c else "--",
                ("$%+.4f$"%e["identity"]) if e else "--",
                ("$%.3f$"%e["id_emp_p_2sided"]) if e else "--",
                ("$%+.3f$"%e["competence"]) if e else "--",
                ("$%+.2f$"%e["gradient"]) if e else "--"))
    L.append(r"\midrule")
L[-1]=r"\bottomrule"; L+= [r"\end{tabular}", r"\end{center}"]
print("\n".join(L))
