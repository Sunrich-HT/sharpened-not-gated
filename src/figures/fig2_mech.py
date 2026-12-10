#!/usr/bin/env python
# PAPER OBJECT: Figure 2 (fig_mech.pdf).
"""Figure 2 (camera-ready): where identity is read. Three light panels, titles below, direct labels, no legends.
Data: outputs/b2b3_{qwen,gemma}_inst.json, manifold_survival_qwen_inst.json."""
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
INK = "#222222"
QW, GM, NAME, DEC, ATT = "#B0302A", "#3D6FB0", "#555555", "#C9822B", "#5B9E6B"   # token roles use non-family hues

fig = plt.figure(figsize=(6.9, 1.85))
W, H, Y = 0.245, 0.60, 0.31
axs = [fig.add_axes([x, Y, W, H]) for x in (0.075, 0.405, 0.735)]
for a in axs:
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.set_xlim(0, 1); a.set_xticks([0, 0.5, 1]); a.set_xticklabels(["0", "0.5", "1"])
    a.set_xlabel("relative depth", labelpad=1.5)


def title(a, s):
    p = a.get_position()
    fig.text(p.x0 + p.width / 2, 0.005, s, ha="center", va="bottom", fontsize=9.0, color=INK)


def curve(d, key):
    c = d["residual_transport"][key]; L = sorted(int(k) for k in c)
    return np.array(L) / d["n_layers"], np.array([c[str(l)] for l in L])


# (a) patching transfer, both families
a = axs[0]
a.axvspan(0.25, 0.39, color="#E6E6E6", lw=0, zorder=0)
for tag, col, lab, lx, ly in [("qwen_inst", QW, "Qwen3-8B", 0.50, 0.88), ("gemma_inst", GM, "Gemma-2-9B", 0.50, 0.62)]:
    x, y = curve(J(f"b2b3_{tag}.json"), "names_both")
    a.plot(x, y, color=col, lw=1.0, marker="o", ms=1.8, mew=0)
    a.text(lx, ly, lab, color=col, ha="left", va="center")
a.axhline(0, color="#BBBBBB", lw=0.4, zorder=0)
a.set_ylim(-0.15, 1.15); a.set_yticks([0, 0.5, 1]); a.set_yticklabels(["0", "0.5", "1"])
a.set_ylabel("patch transfer", labelpad=1.5)
title(a, "(a) name residual")

# (b) consume and deliver (Qwen)
a = axs[1]
d = J("b2b3_qwen_inst.json")
for key, col, lab, lx, ly in [("names_both", NAME, "name\ntokens", 0.05, 0.40), ("answer", DEC, "decision", 0.60, 0.86)]:
    x, y = curve(d, key)
    a.plot(x, y, color=col, lw=1.0, marker="o", ms=1.8, mew=0)
    a.text(lx, ly, lab, color=col, ha="right" if lab=="decision" else "left", va="center", linespacing=1.0)
ar = d["attn_receiver_transfer"]; L = sorted(int(k) for k in ar)
a.bar([l / d["n_layers"] for l in L], [ar[str(l)] for l in L], width=0.02, color=ATT, alpha=0.8, lw=0)
a.text(0.99, 0.45, "attention", color=ATT, ha="right", va="center")
a.axhline(0, color="#BBBBBB", lw=0.4, zorder=0)
a.set_ylim(-0.15, 1.15); a.set_yticks([0, 0.5, 1]); a.set_yticklabels(["0", "0.5", "1"])
a.set_ylabel("patch transfer", labelpad=1.5)
title(a, "(b) consume and deliver")

# (c) survival of the perturbation norm (Qwen)
a = axs[2]
s = J("manifold_survival_qwen_inst.json")["survival"]
Ls = s["layers"]; x = np.array(Ls) / (max(Ls) + 1)
a.plot(x, s["name_delta_norm"]["lin"], color=NAME, lw=1.0, marker="o", ms=1.8, mew=0)
a.plot(x, s["decision_delta_norm"]["lin"], color=DEC, lw=1.0, marker="o", ms=1.8, mew=0)
a.text(0.40, 30, "name tokens", color=NAME, ha="left", va="center")
a.text(0.79, 3.5, "decision", color=DEC, ha="left", va="center")
a.set_xlim(0.35, 1); a.set_xticks([0.4, 0.7, 1]); a.set_xticklabels(["0.4", "0.7", "1"])
a.set_ylim(0, 62); a.set_yticks([0, 20, 40, 60])
a.set_ylabel(r"norm $\|\delta\|$", labelpad=1.5)
title(a, "(c) perturbation norm")

fig.savefig(os.path.join(FIGDIR, "fig_mech.pdf"))
fig.savefig(os.path.join(FIGDIR, "fig_mech_preview.png"), dpi=300)
