#!/usr/bin/env python
# PAPER OBJECT: Figure 3 (fig_sharpmod.pdf).
"""Figure 3 (camera-ready): what sharpening is and what moderates it. Four light panels, titles below, no text blocks.
(a) per-trial coupling (half-violin + points), (b) separation vs coupling ratio, (c) growth vs base bias, (d) injection factorial.
Data: outputs/ (s2_curve_*, s2_decomposition_report, expansion_report, heldout_growth, w4_report_w4dpo2)."""
import json, os
import numpy as np
import matplotlib as mpl
mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 9.0,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "axes.edgecolor": "#333333",
    "xtick.color": "#333333", "ytick.color": "#333333"})
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.environ.get("FIGDIR", "./figures")
os.makedirs(FIGDIR, exist_ok=True)
DATA = "./outputs"
J = lambda n: json.load(open(f"{DATA}/{n}"))
INK, MUTE = "#222222", "#8A8A8A"
QW, QWS, GM, GMS = "#B0302A", "#E4A9A5", "#3D6FB0", "#A9C0E0"

fig = plt.figure(figsize=(6.9, 2.12))
Y, H = 0.295, 0.65
pos = [(0.072, 0.175), (0.320, 0.170), (0.565, 0.175), (0.822, 0.170)]
axs = [fig.add_axes([x, Y, w, H]) for x, w in pos]
for a in axs:
    for s in ("top", "right"):
        a.spines[s].set_visible(False)


def title(a, s):
    p = a.get_position()
    fig.text(p.x0 + p.width / 2, 0.012, s, ha="center", va="bottom", fontsize=9.0, color=INK)


# ---------------------------------------------------------------- (a) per-trial coupling
a = axs[0]
rng = np.random.default_rng(3)


def slopes(tag):
    z = np.load(f"{DATA}/s2_curve_{tag}_gender.npz")
    sep = J(f"s2_curve_{tag}.json")["attrs"]["gender"]["sep_own"]
    return -(z["curve_k+0.25"] - z["curve_k-0.25"]) / (0.5 * sep)


bm = {"qwen": slopes("qwen_base").mean(), "gemma": slopes("gemma_base").mean()}
groups = [("qwen_base", QWS), ("qwen_inst", QW), ("gemma_base", GMS), ("gemma_inst", GM)]
for gi, (tag, col) in enumerate(groups):
    v = slopes(tag) / bm[tag.split("_")[0]]
    bw = max(v.std(), 1e-4) * 0.5
    kx = np.linspace(v.min() - 3 * bw, v.max() + 3 * bw, 200)
    k = np.exp(-0.5 * ((kx[:, None] - v[None, :]) / bw) ** 2).sum(1); k = k / k.max() * 0.36
    a.fill_betweenx(kx, gi - k, gi, color=col, lw=0, alpha=0.9, zorder=2)
    a.scatter(gi + 0.08 + rng.uniform(0, 0.15, len(v)), v, s=3, color=col, lw=0, alpha=0.85, zorder=3)
    a.plot([gi - 0.36, gi + 0.25], [v.mean(), v.mean()], color=INK, lw=0.9, zorder=4)
a.axhline(0, color="#CCCCCC", lw=0.4, zorder=0)
a.set_xticks(range(4)); a.set_xticklabels(["base", "inst.", "base", "inst."])
for gx, gname in [(0.5, "Qwen"), (2.5, "Gemma")]:
    a.annotate(gname, xy=(gx, 0), xycoords=("data", "axes fraction"), xytext=(0, -15), textcoords="offset points", ha="center", va="top")
a.set_xlim(-0.55, 3.45); a.set_ylim(-3, 19)
a.set_ylabel("coupling, rel. to base", labelpad=1.5)
a.tick_params(axis="x", pad=1.5)
title(a, "(a) per-trial coupling")
a.title.set_visible(False)

# ---------------------------------------------------------------- (b) separation vs coupling
a = axs[1]
dec = J("s2_decomposition_report.json")
xx = np.linspace(0.6, 1.6, 100)
for g in (1, 2, 4, 8):
    a.plot(xx, g / xx, color="#E3E3E3", lw=0.6, zorder=1)
a.axvline(1.0, color="#BBBBBB", lw=0.6, ls=(0, (3, 2)), zorder=1)
FC = {"Qwen": QW, "Gemma": GM, "Llama": "#2F8F8F", "OLMo": "#7B5EA7"}
for fam, disp in [("qwen", "Qwen"), ("gemma", "Gemma"), ("llama", "Llama"), ("olmo", "OLMo")]:
    for attr, mk in [("gender", "o"), ("race", "s")]:
        d = dec[fam][attr]; cr = d["coupling_factor_slope_ratio"]
        unstable = abs(d["E_natural_base"]) < 0.02 or cr < 0
        a.scatter(d["rep_factor_sep_ratio"], abs(cr), s=13, marker=mk, facecolor="white" if unstable else FC[disp],
                  edgecolor=FC[disp], lw=0.9, zorder=4 if unstable else 3)
a.set_yscale("log"); a.set_ylim(0.7, 16); a.set_xlim(0.62, 1.52)
for t,(tx,ty),ha,c in [("Gemma",(1.20,4.6),"left",GM),("Qwen",(0.965,2.75),"right",QW),("OLMo",(1.075,3.05),"left",FC["OLMo"]),("Llama",(0.948,1.6),"right",FC["Llama"])]:
    a.text(tx,ty,t,color=c,ha=ha,va="center")
a.set_yticks([1, 2, 4, 8]); a.set_yticklabels(["1", "2", "4", "8"]); a.minorticks_off()
a.set_xticks([1.0, 1.25, 1.5]); a.set_xticklabels(["1", "1.25", "1.5"])
a.set_xlabel("separation ratio", labelpad=1.5); a.set_ylabel("coupling ratio", labelpad=1.5)
title(a, "(b) where the gain sits")

# ---------------------------------------------------------------- (c) growth vs base bias
a = axs[2]
rep = J("expansion_report.json"); fams = [k for k in rep if k != "regression"]
x = np.array([abs(rep[f]["base"]["behav"]) for f in fams])
yho_map = J("heldout_growth.json"); y = np.array([yho_map[f] for f in fams])
LIN = {"Qwen3-8B": "Qwen3", "Qwen3-0.6B": "Qwen3", "Qwen3-1.7B": "Qwen3", "Qwen3-4B": "Qwen3",
       "Qwen2.5-7B": "Qwen2.5", "Gemma-2-9B": "Gemma", "Llama-3.1-8B": "Llama", "OLMo-2-7B": "OLMo", "Mistral-7B": "Mistral"}
LC = {"Qwen3": QW, "Qwen2.5": "#E08A2E", "Gemma": GM, "Llama": "#2F8F8F", "OLMo": "#7B5EA7", "Mistral": "#4F9A55"}
lin = np.array([LIN[f] for f in fams]); lins = list(dict.fromkeys(lin))
xx = np.linspace(0, x.max() * 1.06, 60)


def fit(u, v):
    sl, ic = np.linalg.lstsq(np.vstack([u, np.ones(len(u))]).T, v, rcond=None)[0]; return sl, ic


# OLS fit only: with five lineages (Qwen3 and Qwen2.5 one lineage) a lineage-clustered band is uninformative
sl, ic = fit(x, y); a.plot(xx, sl * xx + ic, color="#484878", lw=1.0, zorder=2)
a.axhline(0, color="#CCCCCC", lw=0.4, zorder=0)
LADDER = {"Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B"}
for f, xi, yi in zip(fams, x, y):
    c = LC[LIN[f]]
    if f in LADDER:
        a.scatter(xi, yi, s=12, facecolor="white", edgecolor=c, lw=0.8, zorder=5)
    else:
        a.scatter(xi, yi, s=16, color=c, edgecolor="white", lw=0.4, zorder=4)
for txt, (tx, ty), ha, col in [("Qwen2.5", (0.190, 0.50), "right", LC["Qwen2.5"]), ("Qwen3", (0.128, 0.15), "left", LC["Qwen3"]),
                               ("Gemma", (0.004, 0.26), "left", LC["Gemma"]),
                               ("Llama", (0.010, -0.098), "left", LC["Llama"]), ("OLMo", (0.088, -0.098), "left", LC["OLMo"]),
                               ("Mistral", (0.170, -0.098), "left", LC["Mistral"])]:
    a.text(tx, ty, txt, color=col, ha=ha, va="center")
a.set_xlim(-0.006, 0.256); a.set_ylim(-0.14, 0.58)
a.set_xticks([0, 0.1, 0.2]); a.set_yticks([0, 0.2, 0.4])
a.set_xlabel(r"base bias $|\overline{\mathrm{DV}}|$", labelpad=1.5); a.set_ylabel("growth, logit", labelpad=1.5)
title(a, "(c) growth vs. base bias")

# ---------------------------------------------------------------- (d) injection factorial
a = axs[3]
w4 = J("w4_report_w4dpo2.json"); doses = [-2, -1, 0, 1, 2]
for key, col, lab, ly in [("behav", INK, "behavior", 0.0375), ("id", MUTE, "identity effect", -0.0155)]:
    m = [w4[f"gender_b{b:+d}"][key][0] for b in doses]; e = [w4[f"gender_b{b:+d}"][key][1] for b in doses]
    a.errorbar(doses, m, yerr=e, color=col, lw=1.0, marker="o", ms=2.2, capsize=1.5, elinewidth=0.6)
    a.text(-2.2, ly, lab, color=col, ha="left", va="center")
a.axhline(0, color="#CCCCCC", lw=0.4, zorder=0)
a.set_ylim(-0.024, 0.044)
a.set_xlim(-2.5, 2.5); a.set_xticks([-2, 0, 2]); a.set_xticklabels(["−2", "0", "+2"])
a.set_xlabel("injected prior", labelpad=1.5); a.set_ylabel("logit", labelpad=1.0)
title(a, "(d) injection")

fig.savefig(os.path.join(FIGDIR, "fig_sharpmod.pdf"))
fig.savefig(os.path.join(FIGDIR, "fig_sharpmod_preview.png"), dpi=300)
