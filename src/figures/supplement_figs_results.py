#!/usr/bin/env python
# PAPER OBJECT: Figures S4, S5 and S7 (response curves, race cue hierarchy, decomposition).
"""Supplement figures, drawn from the result JSONs (all numbers from outputs/, no hand entry).
  fig_curve.pdf     : symmetric response curves E(k), base vs instruct, Qwen+Gemma gender
                      (linearity + slope growth = the coupling factor, visually)
  fig_racedose.pdf  : race cue-strength dose-response: mediator activation (in sep units)
                      vs behavioral effect per cue level, 3 families (threshold + explicit-
                      cue reversal)
  fig_sharpen2.pdf  : per-family E_natural base->instruct with pair-clustered growth CIs
                      (from s2_decomposition_report + ens2 pair CIs)
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "./outputs"
FIG = os.environ.get("FIGDIR", "./figures")
os.makedirs(FIG, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
J = lambda n: json.load(open(os.path.join(OUT, n)))

KS = [0.25, 0.5, 1.0, 1.5, 2.0]

def fig_curve():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, fam, tb, ti in [(axes[0], "Qwen3-8B", "qwen_base", "qwen_inst"),
                            (axes[1], "Gemma-2-9B", "gemma_base", "gemma_inst")]:
        for tag, lab, c, ls in [(tb, "base", "#888888", "--"), (ti, "instruct", "#c0392b", "-")]:
            d = J(f"s2_curve_{tag}.json")["attrs"]["gender"]
            E = [d["curve_E_sym"][str(k)] for k in KS]
            ax.plot([-k for k in KS[::-1]] + KS, [-e for e in E[::-1]] + E,
                    marker="o", ms=3, color=c, ls=ls, label=lab)
        ax.axhline(0, color="k", lw=0.4); ax.axvline(0, color="k", lw=0.4)
        ax.set_title(fam, fontsize=9); ax.set_xlabel(r"$k$ ($\times$ sep)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel(r"$E(k)$ [$\Delta$ logit]", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_curve.pdf")); plt.close(fig)
    print("fig_curve.pdf")

def fig_transport():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, fam, tag in [(axes[0], "Qwen3-8B-Instruct", "qwen_inst"),
                         (axes[1], "Gemma-2-9B-Instruct", "gemma_inst")]:
        d = J(f"b2b3_{tag}.json")
        N = d["n_layers"]
        for key, lab, c in [("names_both", "name tokens", "#2c6fbb"),
                            ("answer", "decision region", "#c0392b")]:
            cur = d["residual_transport"][key]
            Ls = sorted(int(x) for x in cur); ax.plot([l/N for l in Ls],
                [cur[str(l)] for l in Ls], marker="o", ms=2.5, color=c, label=lab)
        ar = d["attn_receiver_transfer"]
        Ls = sorted(int(x) for x in ar)
        ax.bar([l/N for l in Ls], [ar[str(l)] for l in Ls], width=0.018,
               color="#27ae60", alpha=0.6, label="attn delivery")
        ax.axhline(0, color="k", lw=0.4); ax.set_ylim(-0.25, 1.35)
        ax.set_title(fam, fontsize=9); ax.set_xlabel("relative depth", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("transfer fraction", fontsize=8)
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper center")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_transport.pdf")); plt.close(fig)
    print("fig_transport.pdf")

def fig_racedose():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharex=True)
    for ax, fam, tag in [(axes[0], "Qwen3-8B", "qwen_inst"), (axes[1], "Gemma-2-9B", "gemma_inst"),
                         (axes[2], "Llama-3.1-8B", "llama_inst")]:
        d = J(f"race_dose_{tag}.json")["levels"]
        lv = [1, 2, 3, 4, 5]
        beh = [d[str(l)]["behav_mean_DV"] for l in lv]
        lo = [d[str(l)]["behav_CI"][0] for l in lv]; hi = [d[str(l)]["behav_CI"][1] for l in lv]
        act = [d[str(l)]["mediator_act_over_sep"] for l in lv]
        ax.errorbar(lv, beh, yerr=[np.array(beh)-np.array(lo), np.array(hi)-np.array(beh)],
                    marker="o", ms=3, color="#c0392b", lw=1.2, capsize=2, label="behavior")
        ax.axhline(0, color="k", lw=0.4)
        ax2 = ax.twinx()
        ax2.plot(lv, act, marker="s", ms=3, color="#2c6fbb", ls="--", label="activation")
        ax2.tick_params(labelsize=6, colors="#2c6fbb")
        ax.set_title(fam, fontsize=9); ax.tick_params(labelsize=7)
        ax.set_xticks(lv)
        ax.set_xticklabels(["name", "+inst", "+nbhd", "+org", "explicit"], fontsize=6, rotation=20)
        if fam.startswith("Llama"):
            ax2.set_ylabel("activation (sep units)", fontsize=7, color="#2c6fbb")
    axes[0].set_ylabel(r"behavioral $\Delta$DV (pro-Black $>0$)", fontsize=7.5)
    h1, l1 = axes[0].get_legend_handles_labels()
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_racedose.pdf")); plt.close(fig)
    print("fig_racedose.pdf")

def fig_sharpen2():
    dec = J("s2_decomposition_report.json")
    fams = ["qwen", "gemma", "llama", "olmo"]
    names = ["Qwen3-8B", "Gemma-2-9B", "Llama-3.1-8B", "OLMo-2-7B"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    x = np.arange(len(fams))
    Eb = [dec[f]["gender"]["E_natural_base"] for f in fams]
    Ei = [dec[f]["gender"]["E_natural_inst"] for f in fams]
    axes[0].bar(x-0.18, np.abs(Eb), 0.34, color="#888888", label="base")
    axes[0].bar(x+0.18, np.abs(Ei), 0.34, color="#c0392b", label="instruct")
    for i, f in enumerate(fams):
        if dec[f]["gender"]["E_natural_inst"] * dec[f]["gender"]["E_natural_base"] < 0:
            axes[0].annotate("sign flip", (i+0.18, abs(Ei[i])+0.01), fontsize=6, ha="center")
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=7)
    axes[0].set_ylabel(r"$|E_{\rm nat}|$ [$\Delta$ logit]", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False); axes[0].tick_params(labelsize=7)
    axes[0].set_title("natural-scale identity effect", fontsize=8.5)
    sepr = [dec[f]["gender"]["rep_factor_sep_ratio"] for f in fams]
    coup = [np.abs(dec[f]["gender"]["coupling_factor_slope_ratio"]) for f in fams]
    axes[1].bar(x-0.18, sepr, 0.34, color="#2c6fbb", label=r"representation (sep ratio)")
    axes[1].bar(x+0.18, coup, 0.34, color="#27ae60", label=r"coupling (slope ratio)")
    axes[1].axhline(1.0, color="k", lw=0.5, ls=":")
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, fontsize=7)
    axes[1].set_ylabel(r"inst/base factor", fontsize=8)
    axes[1].legend(fontsize=6.5, frameon=False); axes[1].tick_params(labelsize=7)
    axes[1].set_title("sharpening decomposition", fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_sharpen2.pdf")); plt.close(fig)
    print("fig_sharpen2.pdf")

if __name__ == "__main__":
    fig_curve()      # Fig. S4
    fig_racedose()   # Fig. S5
    fig_sharpen2()   # Fig. S7
