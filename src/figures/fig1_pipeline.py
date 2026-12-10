#!/usr/bin/env python
# PAPER OBJECT: Figure 1 (fig_pipeline.pdf).
"""Figure 1 (camera-ready, full width), Qwen3-8B, gender. Three panels in one row, titles below.
(a) Base and instruct checkpoints: same prompt, same network shape; the two name groups' separation
    along d_id at L14 (measured sep; point clouds are illustrative).
(b) Symmetric decision response |E(a)| vs injected a/sep (measured; 95% name-pair-clustered CI, 5 clusters).
(c) Per-layer read-out: DV change from injecting +1 sep along d_id at the name tokens of each layer
    (measured, layersweep_qwen_{base,inst}.json; 95% CI from the file).
Output: vector PDF with TrueType fonts (no Type 3)."""
import json, os
import numpy as np
import matplotlib as mpl
mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 9.0, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333"})
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.environ.get("FIGDIR", "./figures")
os.makedirs(FIGDIR, exist_ok=True)
DATA = "./outputs"
INK, MUTE = "#222222", "#8A8A8A"
INST, BASE = "#B0302A", "#8F99A6"         # checkpoints
G1, G2 = "#3D6FB0", "#E0902F"             # the two name groups
T4 = 2.776                                 # t(0.975, 4): five name-pair clusters
TS = 9.0                                  # panel-title size (as in Figs. 2-3)


def ptitle(x, y, s):
    fig.text(x, y, s, fontsize=TS, color=INK, va="bottom", ha="center")


def curve(m):
    g = json.load(open(f"{DATA}/s2_curve_{m}.json"))["attrs"]["gender"]
    z = np.load(f"{DATA}/s2_curve_{m}_gender.npz")
    ks = [0.25, 0.5, 1.0, 1.5, 2.0]; mu, se = [], []
    for k in ks:
        e = 0.5 * (z[f"curve_k-{k}"] - z[f"curve_k+{k}"])           # = -E(a); E<0 for Qwen gender
        pm = np.array([e[z["pair_idx"] == p].mean() for p in np.unique(z["pair_idx"])])
        mu.append(e.mean()); se.append(pm.std(ddof=1) / np.sqrt(len(pm)))
    return g, np.r_[0, ks], np.r_[0, mu], np.r_[0, se]


def sweep(m):
    d = json.load(open(f"{DATA}/layersweep_qwen_{m}.json"))["layers"]
    x = np.array([r["layer"] for r in d]); r1 = [r["identity"]["1.0x"] for r in d]
    return x, -np.array([r["DV"] for r in r1]), -np.array([r["CI"][1] for r in r1]), -np.array([r["CI"][0] for r in r1])


gb, ks, mb, sb = curve("qwen_base")
gi, _, mi, si = curve("qwen_inst")
lb, li = sweep("base"), sweep("inst")

FW, FH = 6.9, 2.0
fig = plt.figure(figsize=(FW, FH))
TY = 0.025                                # panel titles below, one baseline
rng = np.random.default_rng(3)

# ------------------------------------------------------------------ (a) teaser schematic
AX = [0.0, 0.17, 0.43, 0.82]
axa = fig.add_axes(AX); axa.set_xlim(0, 100); axa.set_ylim(0, 100); axa.axis("off")
ptitle(AX[0] + AX[2] / 2, TY, "(a) same separation, steeper coupling")
R = (AX[2] * FW / 100) / (AX[3] * FH / 100)                 # y-units per x-unit of equal length
arrow = dict(arrowstyle="-|>", lw=0.5, color="#666666", mutation_scale=4, shrinkA=0, shrinkB=0)
k1 = int(np.where(ks == 1.0)[0][0])
rows = [(70, "Base", BASE, gb["sep_own"], gb["C_unit_local_slope"], mb[k1]),
        (25, "Instruct", INST, gi["sep_own"], gi["C_unit_local_slope"], mi[k1])]
for yc, name, col, sep, C, E1 in rows:
    axa.text(1, yc + 17, name, fontsize=9.0, weight="bold", color=col, va="bottom")
    for j in range(3):                                         # prompt tokens
        axa.add_patch(FancyBboxPatch((1 + j * 4.1, yc - 6), 3.1, 12, boxstyle="round,pad=0,rounding_size=0.8",
                                     fc="#2B2F36", ec="none"))
    axa.annotate("", xy=(16, yc), xytext=(13, yc), arrowprops=arrow)
    axa.add_patch(FancyBboxPatch((16.8, yc - 13), 12.5, 26, boxstyle="round,pad=0,rounding_size=1.5",
                                 fc="#F2F3F5", ec="#B9BEC6", lw=0.5))
    for j in range(3):                                         # layers
        axa.add_patch(FancyBboxPatch((18.8 + j * 3.6, yc - 9), 2.0, 18, boxstyle="round,pad=0,rounding_size=0.5",
                                     fc="white", ec=col, lw=0.5))
    axa.annotate("", xy=(33.0, yc), xytext=(30.1, yc), arrowprops=arrow)
    # identity representation: two name groups along d_id (clouds illustrative, distance measured)
    cx, SX, SY = 48.5, 2.3, 5.6
    ml, mr = cx - 0.625 * sep, cx + 0.625 * sep
    for c, gx in [(G1, ml), (G2, mr)]:
        for sc, al in [(1.0, 0.08), (0.66, 0.10), (0.36, 0.12)]:
            axa.add_patch(Ellipse((gx, yc), 4.2 * SX * sc, 4.2 * SY * sc, fc=c, ec="none", alpha=al, zorder=1))
        p = rng.normal(0, 1, (260, 2)); p = p / np.maximum(1, np.linalg.norm(p, axis=1, keepdims=True) / 2.0)
        axa.scatter(gx + SX * p[:, 0], yc + SY * p[:, 1], s=0.5, color=c, lw=0, alpha=0.9, zorder=2)
        axa.plot([gx, gx], [yc, yc + 14], color=INK, lw=0.35, ls=(0, (1.5, 1.2)), zorder=3)
        axa.scatter([gx], [yc], s=8, color="white", edgecolor=INK, lw=0.5, zorder=4)
    axa.annotate("", xy=(mr, yc + 14), xytext=(ml, yc + 14),
                 arrowprops=dict(arrowstyle="<|-|>", lw=0.55, color=INK, mutation_scale=4, shrinkA=0, shrinkB=0), zorder=4)
    axa.text(cx, yc + 15.3, f"sep = {sep:.2f}", ha="center", va="bottom", fontsize=9.0, color=INK)
    if name == "Instruct":
        axa.text(ml, yc - 13.5, "female", ha="center", va="top", fontsize=9.0, color=G1)
        axa.text(mr, yc - 13.5, "male", ha="center", va="top", fontsize=9.0, color=G2)
    # read-out: arrow width proportional to measured coupling |C|
    lw = 110 * abs(C)
    axa.annotate("", xy=(77.5, yc), xytext=(65.5, yc),
                 arrowprops=dict(arrowstyle="-|>", lw=lw, color=col, mutation_scale=3.5 + 1.6 * lw,
                                 shrinkA=0, shrinkB=0, capstyle="butt"))
    # hiring decision as a balance; tilt proportional to measured |E| at k = 1
    th = np.deg2rad(40 * E1); px, py, L = 88.0, yc + 3, 8.2
    axa.add_patch(plt.Polygon([[px, py], [px - 2.6, yc - 11], [px + 2.6, yc - 11]], closed=True,
                              fc="#D5D9DF", ec="none", zorder=1))
    axa.plot([px - 4.5, px + 4.5], [yc - 11, yc - 11], color="#9AA1AB", lw=0.6, zorder=1)
    ends = [(px - L * np.cos(th), py - L * np.sin(th) * R), (px + L * np.cos(th), py + L * np.sin(th) * R)]
    axa.plot([e[0] for e in ends], [e[1] for e in ends], color=INK, lw=0.8, solid_capstyle="round", zorder=3)
    axa.scatter([px], [py], s=3, color=INK, zorder=4)
    for (ex, ey), lab in zip(ends, ["A", "B"]):
        axa.plot([ex, ex], [ey, ey - 6], color="#777777", lw=0.35, zorder=2)
        t = np.linspace(np.pi, 2 * np.pi, 30)                 # pan: shallow bowl
        axa.fill(ex + 2.6 * np.cos(t), ey - 6 + 2.6 * R * 0.55 * np.sin(t), fc="#E4E7EB", ec=INK, lw=0.5, zorder=3)
        axa.text(ex, ey - 6 - 2.6 * R * 0.55 - 1.2, lab, ha="center", va="top", fontsize=9.0, color=MUTE)

# ------------------------------------------------------------------ (b) coupling
BX = [0.505, 0.30, 0.165, 0.62]
axb = fig.add_axes(BX)
ptitle(BX[0] + BX[2] / 2, TY, "(b) dose response")
for m, s, c in [(mb, sb, BASE), (mi, si, INST)]:
    axb.fill_between(ks, m - T4 * s, m + T4 * s, color=c, alpha=0.2, lw=0)
    axb.plot(ks, m, color=c, lw=0.9, marker="o", ms=1.6, mew=0)
axb.text(0.95, 0.62, "instruct", color=INST, va="center", ha="right")
axb.text(1.40, 0.055, "base", color="#6E7784", va="center", ha="center")
axb.set_xlim(0, 2); axb.set_xticks([0, 1, 2]); axb.set_ylim(0, 0.95); axb.set_yticks([0, 0.4, 0.8])
axb.set_xlabel(r"dose $k$", labelpad=1.2); axb.set_ylabel(r"$|E(a)|$, logit", labelpad=1.2)
for sp in ["top", "right"]:
    axb.spines[sp].set_visible(False)

# ------------------------------------------------------------------ (c) per-layer read-out
CX = [0.760, 0.30, 0.230, 0.62]
axc = fig.add_axes(CX)
ptitle(CX[0] + CX[2] / 2, TY, "(c) read-out by layer")
for (x, y, lo, hi), c in [(lb, BASE), (li, INST)]:
    axc.fill_between(x, lo, hi, color=c, alpha=0.18, lw=0)
    axc.plot(x, y, color=c, lw=0.9, marker="o", ms=1.6, mew=0)
axc.text(11.6, 0.36, "instruct", color=INST, ha="right", va="center")
axc.text(10.9, 0.18, "base", color="#6E7784", ha="right", va="center")
axc.axhline(0, color="#CCCCCC", lw=0.4, zorder=0)
axc.set_xlim(0, 34); axc.set_xticks([0, 8, 14, 24, 34])
axc.set_ylim(-0.16, 0.56); axc.set_yticks([0, 0.2, 0.4])
axc.set_xlabel("layer", labelpad=1.2)
axc.set_ylabel(r"$-\Delta$DV, logit", labelpad=1.2)
for sp in ["top", "right"]:
    axc.spines[sp].set_visible(False)

fig.savefig(os.path.join(FIGDIR, "fig_pipeline.pdf"))
fig.savefig(os.path.join(FIGDIR, "fig_pipeline_preview.png"), dpi=400)
print("C ratio", gi["C_unit_local_slope"] / gb["C_unit_local_slope"])
