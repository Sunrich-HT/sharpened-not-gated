#!/usr/bin/env python
# PAPER OBJECT: Fig. 3(b) decomposition plane and Table S7 aggregation.
"""The sharpening decomposition, from s2_curve_*.json.
Zero GPU. For each family x attribute:

  E_nat ratio (inst/base)  =  (sep_I/sep_B)  x  (C_I/C_B)  x  nonlinearity correction
  reported as:
    - representation factor  sep_I/sep_B
    - coupling factor        C_unit_I/C_unit_B    (per-unit local slope at k->0)
    - common-norm growth     E_inst(at sep_B) vs E_base(at sep_B)  (same absolute norm)
    - RMS-matched growth     E at r* x RMS per checkpoint
    - transport 2x2          effect of {base,inst} direction under {base,inst} policy at
                             matched magnitudes -> direction-rotation vs policy-gain
    - nonlinear residual     N = E(1) - C_unit x sep  per checkpoint
Name-pair-clustered CIs for the growth contrasts come from the saved per-trial npz arrays.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import argparse, json, os
import numpy as np

OUT = "./outputs"
FAMS = {"qwen": ("qwen_base","qwen_inst"), "gemma": ("gemma_base","gemma_inst"),
        "llama": ("llama_base","llama_inst"), "olmo": ("olmo_base","olmo_inst")}

def sym_k(npz, k):
    return 0.5*(npz[f"curve_k+{k}"] - npz[f"curve_k-{k}"])   # per-trial symmetric effect at k

def pair_ci_of_diff(dI, dB, pI, pB, B=5000, seed=11):
    """clustered bootstrap CI for mean|dI| - mean|dB| style contrasts on shared pairs."""
    rng = np.random.default_rng(seed)
    pairs = np.unique(pB); out = np.empty(B)
    for b in range(B):
        take = rng.choice(pairs, size=len(pairs), replace=True)
        mI = np.concatenate([dI[pI==p] for p in take]).mean()
        mB = np.concatenate([dB[pB==p] for p in take]).mean()
        out[b] = abs(mI) - abs(mB)
    return [round(float(np.percentile(out,2.5)),4), round(float(np.percentile(out,97.5)),4)]

def main():
    rep = {}
    for fam,(tb,ti) in FAMS.items():
        fb = os.path.join(OUT, f"s2_curve_{tb}.json"); fi = os.path.join(OUT, f"s2_curve_{ti}.json")
        if not (os.path.exists(fb) and os.path.exists(fi)):
            print(f"[skip] {fam}: missing curve json"); continue
        B_ = json.load(open(fb)); I_ = json.load(open(fi))
        rep[fam] = {}
        for attr in ["gender","race"]:
            b, i = B_["attrs"][attr], I_["attrs"][attr]
            zb = np.load(os.path.join(OUT, f"s2_curve_{tb}_{attr}.npz"))
            zi = np.load(os.path.join(OUT, f"s2_curve_{ti}_{attr}.npz"))
            sepr = i["sep_own"]/b["sep_own"]
            Cb, Ci = b["C_unit_local_slope"], i["C_unit_local_slope"]
            coup = Ci/Cb if abs(Cb) > 1e-9 else None
            En_b, En_i = b["E_natural"], i["E_natural"]
            # common absolute norm: inst curve evaluated at base's sep == inst's "common_norm"
            # (each side's common_norm condition used the partner's sep)
            common_growth = {"E_base_at_own_sep": En_b,
                             "E_inst_at_base_sep": i["E_common_norm_at_partner_sep"],
                             "E_base_at_inst_sep": b["E_common_norm_at_partner_sep"],
                             "E_inst_at_own_sep": En_i}
            dI_nat, dB_nat = sym_k(zi, 1.0), sym_k(zb, 1.0)
            growth_ci = pair_ci_of_diff(dI_nat, dB_nat, zi["pair_idx"], zb["pair_idx"])
            rep[fam][attr] = {
                "growth_abs_Enat_ci_pairclustered": growth_ci,
                "sep_base": b["sep_own"], "sep_inst": i["sep_own"], "rep_factor_sep_ratio": round(sepr,3),
                "C_unit_base": Cb, "C_unit_inst": Ci,
                "coupling_factor_slope_ratio": (round(coup,3) if coup is not None else None),
                "E_natural_base": En_b, "E_natural_inst": En_i,
                "E_nat_ratio": (round(En_i/En_b,3) if abs(En_b)>1e-9 else None),
                "pred_ratio_sep_x_coupling": (round(sepr*coup,3) if coup is not None else None),
                "nonlin_residual_base": b["nonlinear_residual"], "nonlin_residual_inst": i["nonlinear_residual"],
                "common_norm": common_growth,
                "rms_matched": {"base": b["E_rms_matched"], "inst": i["E_rms_matched"]},
                "transport_2x2": {
                    "Mbase_dbase_sepB": En_b,
                    "Mbase_dinst_sepB": b["transport_partner_dir_at_own_sep"],
                    "Mbase_dinst_sepI": b["transport_partner_dir_at_partner_sep"],
                    "Minst_dinst_sepI": En_i,
                    "Minst_dbase_sepI": i["transport_partner_dir_at_own_sep"],
                    "Minst_dbase_sepB": i["transport_partner_dir_at_partner_sep"],
                    "cos_dirs": b["cos_own_partner_dir"]},
                "grad_base": b["gradient_at_sep"], "grad_inst": i["gradient_at_sep"],
                "id_over_grad_base": round(abs(En_b)/(abs(b["gradient_at_sep"])+1e-9),4),
                "id_over_grad_inst": round(abs(En_i)/(abs(i["gradient_at_sep"])+1e-9),4),
                "curve_base": b["curve_E_sym"], "curve_inst": i["curve_E_sym"],
            }
            r = rep[fam][attr]
            print(f"[{fam}/{attr}] E_nat {En_b:+.3f}->{En_i:+.3f} (x{r['E_nat_ratio']}) | "
                  f"sep x{r['rep_factor_sep_ratio']} coup x{r['coupling_factor_slope_ratio']} "
                  f"pred x{r['pred_ratio_sep_x_coupling']} | common-norm inst@sepB="
                  f"{common_growth['E_inst_at_base_sep']:+.3f} vs base@sepB={En_b:+.3f}")
    json.dump(rep, open(os.path.join(OUT, "s2_decomposition_report.json"),"w"), indent=1)
    print("wrote s2_decomposition_report.json")

if __name__ == "__main__": main()
