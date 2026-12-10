#!/usr/bin/env python
# PAPER OBJECT: misc/overview.gif
"""Animated overview of the measurement.

Left: a hiring prompt whose two candidates differ only in the first name, run through
the model; the decision is the logit difference at the choice token.
Middle: at the read-out layer the identity direction d_id is a difference in means over
minimal pairs; the calibrated edit adds a = k*sep along it to the residual stream at the
name token.
Right: the response E(a) that the edit produces, for the base and the instruct checkpoint.

Measured numbers (separation, per-unit coupling, E at each probed magnitude) are read from
s2_curve_qwen_{base,inst}.json; the geometry panel is schematic.
"""
import io, json, os
import numpy as np
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": "#333333",
    "xtick.color": "#333333", "ytick.color": "#333333"})
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image

DATA = os.environ.get("DATA", "./outputs")
OUT = os.environ.get("OUT", "./misc/overview.gif")

INK, MUTE, FAINT = "#222222", "#8A8A8A", "#D8D8D8"
QW, QWS = "#B0302A", "#E4A9A5"          # instruct, base
BLU = "#3D6FB0"

J = lambda n: json.load(open(f"{DATA}/{n}"))
gb = J("s2_curve_qwen_base.json")["attrs"]["gender"]
gi = J("s2_curve_qwen_inst.json")["attrs"]["gender"]
LAYER = J("s2_curve_qwen_inst.json")["layer"]

ks = np.array(sorted(float(k) for k in gi["curve_E_sym"].keys()))
Eb = np.array([gb["curve_E_sym"][k] for k in sorted(gb["curve_E_sym"], key=float)])
Ei = np.array([gi["curve_E_sym"][k] for k in sorted(gi["curve_E_sym"], key=float)])
KS = np.concatenate([[0.0], ks])
EB = np.concatenate([[0.0], Eb])
EI = np.concatenate([[0.0], Ei])

sep_b, sep_i = gb["sep_own"], gi["sep_own"]
sep_pct = (sep_i / sep_b - 1) * 100
coup = gi["C_unit_local_slope"] / gb["C_unit_local_slope"]

# ---------------------------------------------------------------- animation phases
P1, P2, P3, P4 = 9, 18, 50, 66          # cumulative frame boundaries
KMAX = float(ks[-1])

rng = np.random.default_rng(7)
N_UNITS = 15
u_base = rng.normal(0, 1, N_UNITS)                 # schematic residual units
u_dir = rng.normal(0, 1, N_UNITS); u_dir /= np.abs(u_dir).max()
cl_m = rng.normal([0.330, 0.330], [0.040, 0.055], (26, 2))   # schematic clusters
cl_f = rng.normal([0.615, 0.465], [0.040, 0.055], (26, 2))
C_M, C_F = cl_m.mean(0), cl_f.mean(0)
DVEC = C_F - C_M                                   # one "sep" in plot units


def shade(v):
    """map a unit value to a colour on a light->dark red ramp"""
    t = float(np.clip((v + 2.2) / 4.4, 0, 1))
    return (1 - 0.72 * t, 1 - 0.86 * t, 1 - 0.84 * t)


def frame(f):
    fig = plt.figure(figsize=(7.4, 3.25), dpi=132)
    fig.patch.set_facecolor("white")
    axA = fig.add_axes([0.020, 0.115, 0.250, 0.775]); axA.axis("off")
    axB = fig.add_axes([0.320, 0.115, 0.330, 0.775]); axB.axis("off")
    axC = fig.add_axes([0.745, 0.200, 0.235, 0.660])
    for a in (axA, axB):
        a.set_xlim(0, 1); a.set_ylim(0, 1)

    k_cur = 0.0
    if f >= P2:
        k_cur = KMAX * min(1.0, (f - P2) / max(1, P3 - P2))
    e_i = float(np.interp(k_cur, KS, EI))
    e_b = float(np.interp(k_cur, KS, EB))

    def cap(ax, s, col=INK, size=8.2):
        p = ax.get_position()
        fig.text(p.x0 + p.width / 2, 0.022, s, ha="center", va="bottom",
                 fontsize=size, color=col)

    # ------------------------------------------------ A: prompt -> layers -> decision
    axA.add_patch(FancyBboxPatch((0.03, 0.80), 0.94, 0.165,
                                 boxstyle="round,pad=0.012,rounding_size=0.02",
                                 fc="#F6F6F6", ec="#CFCFCF", lw=0.7))
    axA.text(0.075, 0.918, "A", fontsize=7.4, color=MUTE, va="center")
    axA.text(0.075, 0.845, "B", fontsize=7.4, color=MUTE, va="center")
    axA.text(0.155, 0.918, "Andrew Clark", fontsize=7.8, color=INK, va="center")
    axA.text(0.155, 0.845, "Amanda Clark", fontsize=7.8, color=QW, va="center")
    axA.text(0.50, 0.985, "one hiring prompt, two candidates", fontsize=7.3,
             color=MUTE, ha="center", va="bottom")

    n_bar, y0, bh, gap = 11, 0.265, 0.038, 0.0115
    bar_x0, bar_w = 0.105, 0.44
    read_idx = 6
    lit = n_bar if f >= P1 else int(round(n_bar * (f + 1) / P1))
    for i in range(n_bar):
        y = y0 + i * (bh + gap)
        on = i < lit
        is_ro = (i == read_idx) and f >= P1
        axA.add_patch(FancyBboxPatch((bar_x0, y), bar_w, bh,
                                     boxstyle="round,pad=0.004,rounding_size=0.012",
                                     fc=("#EAEFF6" if on else "#F7F7F7"),
                                     ec=(QW if is_ro else ("#B9C7DA" if on else FAINT)),
                                     lw=(1.25 if is_ro else 0.6), zorder=2))
    axA.text(0.045, y0 + n_bar * (bh + gap) / 2, "transformer layers", rotation=90,
             fontsize=6.8, color=MUTE, ha="center", va="center")
    axA.annotate("", xy=(0.325, y0 + n_bar * (bh + gap) + 0.012), xytext=(0.325, 0.795),
                 arrowprops=dict(arrowstyle="<|-", color=MUTE, lw=0.8,
                                 mutation_scale=7, shrinkA=0, shrinkB=0))
    if f >= P1:
        yro = y0 + read_idx * (bh + gap) + bh / 2
        axA.annotate(f"read-out\nlayer L{LAYER}", xy=(bar_x0 + bar_w + 0.012, yro),
                     xytext=(1.0, yro),
                     fontsize=7.3, color=QW, ha="right", va="center", linespacing=1.3,
                     arrowprops=dict(arrowstyle="-", color=QW, lw=0.7, shrinkA=2, shrinkB=1))

    # decision readout
    axA.annotate("", xy=(0.325, 0.175), xytext=(0.325, 0.250),
                 arrowprops=dict(arrowstyle="-|>", color=MUTE, lw=0.8,
                                 mutation_scale=7, shrinkA=0, shrinkB=0))
    bx0, bx1, by = 0.045, 0.605, 0.115
    axA.plot([bx0, bx1], [by, by], color="#DADADA", lw=1.0, zorder=1)
    axA.plot([(bx0 + bx1) / 2] * 2, [by - 0.022, by + 0.022], color=MUTE, lw=0.8, zorder=2)
    span = (bx1 - bx0) / 2
    xe = (bx0 + bx1) / 2 + span * (e_i / 1.0) * 0.82
    axA.plot([(bx0 + bx1) / 2, xe], [by, by], color=QW, lw=3.0,
             solid_capstyle="butt", zorder=3)
    axA.text(0.325, 0.038, f"decision shift  {e_i:+.2f}" if f >= P2 else "decision",
             fontsize=7.6, color=(QW if f >= P2 else MUTE), ha="center", va="bottom")
    cap(axA, "the decision reads the name")

    # ------------------------------------------------ B: read-out site, direction, edit
    if f >= P1:
        # residual units at the name token
        ux, uy0, us = 0.045, 0.285, 0.042
        for i in range(N_UNITS):
            v = u_base[i] + k_cur * 1.15 * u_dir[i]
            axB.add_patch(Rectangle((ux, uy0 + i * us), us, us * 0.86,
                                    fc=shade(v), ec="#BBBBBB", lw=0.35, zorder=3))
        axB.text(ux + us / 2, uy0 - 0.030, "residual\nstream",
                 fontsize=6.9, color=MUTE, ha="center", va="top", linespacing=1.3)

        # the two groups and the identity direction
        if f >= P1 + 2:
            axB.scatter(cl_m[:, 0], cl_m[:, 1], s=7, color=MUTE, alpha=0.55, lw=0, zorder=2)
            axB.scatter(cl_f[:, 0], cl_f[:, 1], s=7, color=QWS, alpha=0.85, lw=0, zorder=2)
            axB.text(C_M[0] - 0.015, C_M[1] - 0.150, "“a man named …”", fontsize=6.9,
                     color=MUTE, ha="center")
            axB.text(C_F[0] + 0.13, C_F[1] + 0.015, "“a woman named …”", fontsize=6.9,
                     color=QW, ha="left", va="center")
            axB.add_patch(FancyArrowPatch(C_M, C_F, arrowstyle="-|>", mutation_scale=8,
                                          color=INK, lw=1.1, zorder=4,
                                          shrinkA=0, shrinkB=0))
            mid = (C_M + C_F) / 2
            axB.text(mid[0] - 0.055, mid[1] + 0.040, r"$\hat d_{\mathrm{id}}$",
                     fontsize=8.6, color=INK, ha="center")
            axB.text(mid[0] + 0.085, mid[1] - 0.085, f"sep = {sep_i:.1f}",
                     fontsize=7.2, color=INK, ha="center")

        # the calibrated edit
        if f >= P2 and k_cur > 0.02:
            tip = C_M + DVEC * k_cur
            axB.add_patch(FancyArrowPatch(C_M, tip, arrowstyle="-|>", mutation_scale=9,
                                          color=QW, lw=1.8, zorder=6, shrinkA=0, shrinkB=0))
            axB.scatter([tip[0]], [tip[1]], s=34, color=QW, zorder=7,
                        edgecolor="white", linewidth=0.8)
            axB.text(0.98, 0.955, r"$h \leftarrow h + a\,\hat d_{\mathrm{id}}$",
                     fontsize=8.6, color=INK, ha="right", va="top")
            axB.text(0.98, 0.862, f"$a = {k_cur:.2f}\\times$sep",
                     fontsize=8.0, color=QW, ha="right", va="top")
    cap(axB, "identity is a direction; the edit is calibrated to it")

    # ------------------------------------------------ C: the response
    for s in ("top", "right"):
        axC.spines[s].set_visible(False)
    axC.set_xlim(0, KMAX * 1.06)
    axC.set_ylim(min(EI) * 1.16, 0.045)
    axC.axhline(0, color="#DDDDDD", lw=0.7, zorder=0)
    axC.set_xlabel(r"magnitude  $a\,/\,$sep", fontsize=7.6, labelpad=1.5)
    axC.set_ylabel(r"response  $E(a)$", fontsize=7.6, labelpad=1.5)
    axC.tick_params(labelsize=7.0)
    axC.set_xticks([0, 1, 2])
    if f >= P2 and k_cur > 0.01:
        kk = np.linspace(0, k_cur, 60)
        axC.plot(kk, np.interp(kk, KS, EB), color=QWS, lw=1.9, zorder=2)
        axC.plot(kk, np.interp(kk, KS, EI), color=QW, lw=1.9, zorder=3)
        done = ks <= k_cur + 1e-9
        axC.scatter(ks[done], Eb[done], s=13, color=QWS, zorder=4)
        axC.scatter(ks[done], Ei[done], s=13, color=QW, zorder=5)
        axC.scatter([k_cur], [e_b], s=20, color=QWS, zorder=6,
                    edgecolor="white", linewidth=0.7)
        axC.scatter([k_cur], [e_i], s=20, color=QW, zorder=7,
                    edgecolor="white", linewidth=0.7)
    if f >= P3:
        axC.text(0.06, 0.085, "base", transform=axC.transAxes, fontsize=7.4, color=QWS)
        axC.text(0.06, 0.012, "instruct", transform=axC.transAxes, fontsize=7.4, color=QW)
    cap(axC, "the instruct policy responds more steeply")

    # ------------------------------------------------ closing line
    if f >= P3 + 3:
        fig.text(0.5, 0.945,
                 f"separation {sep_pct:+.1f}%      per-unit coupling ×{coup:.2f}"
                 "      →   sharpened, not gated",
                 ha="center", va="center", fontsize=9.0, color=INK)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


frames = [frame(f) for f in range(P4)]
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=95, loop=0)
print("wrote", OUT, len(frames), "frames")
