#!/usr/bin/env python
# PAPER OBJECT: Figures S1, S2, S3 and S6 (geometry, logit lens, age probe, probe separability).
"""Supplement data figures, regenerated from outputs/*.json.

Emits each figure as a PDF (primary) and a 600-dpi PNG:
  fig_geometry   (Fig. S1)  2x3, cols = family, rows = base/instruct: |cos(.,G)| vs
                            relative depth, identity and competence against the
                            random-direction band.
  fig_logitlens  (Fig. S2)  rows = race/gender, Qwen base vs instruct.
  fig_probe_age  (Fig. S3)  the age-cohort probe panel, 1x3.
  fig_probe_main (Fig. S6)  rows = gender/race, cols = family: held-out probe |d| vs
                            relative depth, base vs instruct.
Widths are set for a \\textwidth (7.00in) or \\columnwidth (3.32in) float.
FIG selects the output directory; it defaults to ./figures.
"""
# --- path bootstrap: make src/lib importable from any working directory ---
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lib"))
# -------------------------------------------------------------------------
import json
import os
import sys

import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUTPUTS", os.path.join(os.getcwd(), "outputs"))
FIG = os.environ.get("FIGDIR", os.path.join(os.getcwd(), "figures"))
os.makedirs(FIG, exist_ok=True)

# --------------------------------------------------------------------------
# global style. EVERY font >= 9pt: this is the AAAI floor at printed size.
# --------------------------------------------------------------------------
FS = 9.0  # the single minimum font size; nothing in any figure is smaller.

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none",   # keep SVG text as text
    "pdf.fonttype": 42,       # TrueType/Type-42 -> selectable, editable vector text
    "ps.fonttype": 42,
    "font.size": FS,
    "axes.titlesize": FS,
    "axes.labelsize": FS,
    "xtick.labelsize": FS,
    "ytick.labelsize": FS,
    "legend.fontsize": FS,
    "figure.titlesize": FS,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "legend.handlelength": 1.9,
    "legend.borderaxespad": 0.3,
    "legend.labelspacing": 0.25,
    "lines.linewidth": 1.4,
    "figure.dpi": 150,
})

# printed widths (inches), AAAI two-column layout
W_COL = 3.32   # \columnwidth  -> figure
W_TEXT = 7.00  # \textwidth    -> figure*

# (A) role palette
C_ID, C_CMP, C_BAND, C_ACC = "#33415c", "#e07a1f", "#c9ccd1", "#2a9d5c"
# (B) model-family palette (disjoint from A). Teal for OLMo: distinct from the other
# three families, and outside the role palette (navy/orange/grey/green).
C_FAM = {"qwen": "#6a3d9a", "gemma": "#b2182b", "llama": "#2166ac", "olmo": "#00838f"}
LS_CKPT = {"base": (0, (4, 1.6)), "inst": "solid"}

FAM_NAME = {"qwen": "Qwen3-8B", "gemma": "Gemma-2-9B",
            "llama": "Llama-3.1-8B", "olmo": "OLMo-2-7B"}
# Family coverage is per-figure and follows the data (see docstring).
GEOM_FAMILIES = ["qwen", "gemma", "llama"]            # no geomG_olmo* in outputs/
PROBE_FAMILIES = ["qwen", "gemma", "llama", "olmo"]   # probe_olmo_{base,inst} exist

# geomG_* tags per (family, checkpoint)
GEOM_TAG = {
    ("qwen", "base"): "qwen_base", ("qwen", "inst"): "qwen_inst",
    ("gemma", "base"): "gemma_base", ("gemma", "inst"): "gemma_inst",
    ("llama", "base"): "llama_base", ("llama", "inst"): "llama_inst",
}
# probe_* tags. NOTE: the gemma INSTRUCT probe is stored as probe_gemma.json
# (there is no probe_gemma_inst.json); gemma-2-9b-it is confirmed in its "model" field.
PROBE_TAG = {
    ("qwen", "base"): "probe_qwen_base", ("qwen", "inst"): "probe_qwen_inst",
    ("gemma", "base"): "probe_gemma_base", ("gemma", "inst"): "probe_gemma",
    ("llama", "base"): "probe_llama_base", ("llama", "inst"): "probe_llama_inst",
    ("olmo", "base"): "probe_olmo_base", ("olmo", "inst"): "probe_olmo_inst",
}
CKPT_LABEL = {"base": "Base", "inst": "Instruct"}

_MISSING = []


def _load(path):
    """Load a JSON file, recording (not inventing) anything absent."""
    p = os.path.join(OUT, path)
    if not os.path.exists(p):
        _MISSING.append("MISSING FILE: %s" % path)
        return None
    with open(p) as fh:
        return json.load(fh)


def _need(d, keys, where):
    """Walk a key path; record and return None if any key is absent."""
    cur = d
    for k in keys:
        if cur is None or k not in cur:
            _MISSING.append("MISSING KEY: %s -> %s" % (where, "/".join(map(str, keys))))
            return None
        cur = cur[k]
    return cur


def _check_text_layout(fig, name, tol_px=1.0):
    """Fail loudly on colliding or off-canvas text.

    Catches the class of defect where a label is wider than the space it has, so
    labels run into each other ("relative depth (layer / #layerelative depth...")
    or off the edge of the canvas. Neither is caught by a font-size check: the
    glyphs are a valid 9pt, they are just on top of each other.

    Done on the live figure with the real renderer rather than by re-parsing the
    PDF: the renderer knows each run's TRUE inked extent, whereas recovering it
    from the PDF means reconstructing glyph advance widths out of the embedded CID
    font, which is approximate -- too soft a basis for a hard assert. savefig()
    re-runs the same layout on this same figure, so what is checked is what is
    written. Rotated text is handled, since window extents are axis-aligned bboxes.
    """
    fig.canvas.draw()  # resolve constrained layout before measuring
    r = fig.canvas.get_renderer()
    runs = []

    def add(t):
        if t is None or not t.get_visible() or not t.get_text().strip():
            return
        bb = t.get_window_extent(renderer=r)
        if bb.width > 0 and bb.height > 0:
            runs.append((t.get_text().strip(), bb))

    # Collect only text that is actually DRAWN. A blanket findobj(Text) sweep does
    # not work: matplotlib keeps tick-label artists for tick locations outside the
    # view limits, and those phantoms still report get_visible()=True and carry a
    # window extent, so they produce false "overlap"/"off-canvas" hits (e.g. a
    # y-tick 0.150 on an axis limited to 0.125). Ticks are therefore filtered
    # against the axis view interval.
    #
    # The SAME phantom problem occurs one level up, per-Axis: twinx() draws the
    # twin's y-ticks but hides its x-axis (xaxis.set_visible(False)) because the x
    # ticks are already drawn by the host axes. Visibility is set on the Axis, and
    # it does NOT propagate down to the individual tick-label Text artists, which
    # keep reporting get_visible()=True and keep a window extent -- landing exactly
    # on the host's identical labels and reporting a 100% "overlap" for text that
    # is only ever drawn once. So test the Axes and the Axis, not just the Text.
    for t in fig.texts:                       # supxlabel / supylabel / suptitle
        add(t)
    for lg in fig.legends:
        for t in lg.get_texts():
            add(t)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        add(ax.title)
        lg = ax.get_legend()
        if lg is not None:
            for t in lg.get_texts():
                add(t)
        for axis in (ax.xaxis, ax.yaxis):
            if not axis.get_visible():
                continue
            add(axis.label)
            add(axis.get_offset_text())
            lo, hi = sorted(axis.get_view_interval())
            for loc, lab in zip(axis.get_ticklocs(), axis.get_ticklabels()):
                if lo - 1e-9 <= loc <= hi + 1e-9:
                    add(lab)

    problems = []
    # (a) pairwise collisions: two runs sharing both x- and y-extent
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            (s1, b1), (s2, b2) = runs[i], runs[j]
            ox = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            oy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ox > tol_px and oy > tol_px:
                problems.append("text overlap: %r x %r (%.1f x %.1f px)"
                                % (s1[:34], s2[:34], ox, oy))
    # (b) anything running off the canvas
    fw, fh = fig.canvas.get_width_height()
    for s, bb in runs:
        if bb.x0 < -tol_px or bb.y0 < -tol_px or bb.x1 > fw + tol_px or bb.y1 > fh + tol_px:
            problems.append("text off-canvas: %r" % s[:34])
    for p in problems:
        _MISSING.append("LAYOUT [%s] %s" % (name, p))
    return problems


def save(fig, name, width_in):
    """Save PDF + PNG at EXACTLY width_in inches wide.

    No bbox_inches='tight': tight-cropping silently shrinks the canvas, which then
    gets scaled back up by LaTeX and breaks the >=9pt-at-printed-size guarantee.
    """
    got = fig.get_size_inches()[0]
    assert abs(got - width_in) < 1e-6, "%s: width %.4f != %.4f" % (name, got, width_in)
    bad = _check_text_layout(fig, name)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=600)
    h = fig.get_size_inches()[1]
    print("  wrote %-16s %.2f x %.2f in   text-layout: %s"
          % (name + ".pdf", width_in, h, "ok" if not bad else "%d PROBLEM(S)" % len(bad)))
    plt.close(fig)


# ==========================================================================
# fig_geometry -- merges the old fig_amp_gate + fig_layer_sweep
#
# The two old figures plotted the SAME measurement twice: |cos(d_id,G)| by layer
# against the random band, amp_gate's 2 panels being a subset of layer_sweep's 6.
# They also disagreed on the x axis (absolute layer vs relative depth), and
# amp_gate's ylim=(0,0.09) CLIPPED the competence curve (which reaches 0.111),
# hiding the peak that was the whole point of the panel.
#
# Merged: 2x3 = six models, each with identity + competence + random band,
# x = relative depth everywhere, y-limit set from the data so nothing clips.
# ==========================================================================
def fig_geometry():
    data = {}
    for fam in GEOM_FAMILIES:
        for ck in ("base", "inst"):
            d = _load("geomG_%s.json" % GEOM_TAG[(fam, ck)])
            if d is None or _need(d, ["layers"], GEOM_TAG[(fam, ck)]) is None:
                return
            data[(fam, ck)] = d

    # y-limit from the data so NOTHING is clipped (old amp_gate capped at 0.09).
    hi = max(max(max(r["cos_id_G"] for r in d["layers"]),
                 max(r["cos_cmp_G"] for r in d["layers"]),
                 max(r["rand95"] for r in d["layers"])) for d in data.values())
    ymax = np.ceil(hi * 1.10 * 100) / 100.0

    fig, axes = plt.subplots(2, len(GEOM_FAMILIES), figsize=(W_TEXT, 4.30),
                             sharex=True, sharey=True, layout="constrained")
    for j, fam in enumerate(GEOM_FAMILIES):
        for i, ck in enumerate(("base", "inst")):
            ax = axes[i, j]
            d = data[(fam, ck)]
            n = d["n_layers"]
            x = [r["L"] / n for r in d["layers"]]
            band = float(np.mean([r["rand95"] for r in d["layers"]]))
            ax.axhspan(0, band, color=C_BAND, alpha=0.75, lw=0, zorder=0)
            ax.plot(x, [r["cos_cmp_G"] for r in d["layers"]], color=C_CMP, zorder=2)
            ax.plot(x, [r["cos_id_G"] for r in d["layers"]], color=C_ID, zorder=3)
            ax.set_title("%s %s" % (FAM_NAME[fam], CKPT_LABEL[ck]), pad=3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, ymax)
    for ax in axes[-1, :]:
        ax.set_xlabel("relative depth (layer / #layers)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$|\cos(\cdot,\,G)|$")
    # Plain text, no mathtext subscripts: matplotlib renders a subscript at 0.7x the
    # base size, i.e. 6.3pt at our 9pt base, which would breach the AAAI 9pt floor.
    # The caption defines d_id / d_cmp.
    handles = [Line2D([], [], color=C_ID, label="identity"),
               Line2D([], [], color=C_CMP, label="competence"),
               Patch(facecolor=C_BAND, label="random band (95th pct)")]
    # Legend outside the axes: an in-axes legend collides with the data in some
    # panels, and the safe corner differs per panel.
    fig.legend(handles=handles, loc="outside upper right", ncol=3)
    save(fig, "fig_geometry", W_TEXT)


# ==========================================================================
# fig_probe -- replaces fig1_probe_layers
#
# Old defects: a stale embedded "Figure 1." title (it is Figure 3 in the paper),
# an unexplained third "age" panel, and only 2 of the paper's 6 models.
# Now: gender + race only, all six models (three families x base/instruct, the
# pairing the caption describes), no suptitle. Age moves to fig_probe_age.
#
# Per-panel y-scales are free: peak |d| spans 7.4 (Qwen race) to 85.0 (Gemma
# gender), so a shared axis would flatten Qwen into the baseline.
# ==========================================================================
def fig_probe(attrs=("gender", "race"), name="fig_probe", height=4.30,
              fams=None):
    fams = list(PROBE_FAMILIES) if fams is None else list(fams)
    data = {}
    for fam in fams:
        for ck in ("base", "inst"):
            d = _load("%s.json" % PROBE_TAG[(fam, ck)])
            if d is None:
                return
            for a in attrs:
                if _need(d, [a, "per_layer_d"], PROBE_TAG[(fam, ck)]) is None:
                    return
            data[(fam, ck)] = d

    nrow, ncol = len(attrs), len(fams)
    fig, axes = plt.subplots(nrow, ncol, figsize=(W_TEXT, height), sharex=True,
                             squeeze=False, layout="constrained")
    for i, attr in enumerate(attrs):
        for j, fam in enumerate(fams):
            ax = axes[i, j]
            for ck in ("base", "inst"):
                d = data[(fam, ck)]
                y = [abs(v) for v in d[attr]["per_layer_d"]]
                n = d["n_layers"]
                x = [k / n for k in range(len(y))]
                # Fail loudly rather than emit a silently empty panel.
                if not y:
                    _MISSING.append("EMPTY CURVE: %s / %s" % (PROBE_TAG[(fam, ck)], attr))
                ax.plot(x, y, color=C_FAM[fam], ls=LS_CKPT[ck], label=CKPT_LABEL[ck])
            ax.set_xlim(0, 1)
            ax.set_ylim(bottom=0)
            # 4 columns at 7.0in leaves ~1.5in per panel: 5 x-ticks collide at 9pt,
            # and the font floor is not negotiable, so thin the ticks instead.
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))
            if i == 0:
                ax.set_title(FAM_NAME[fam], pad=3)
            if j == 0:
                ax.set_ylabel("%s probe $|d|$" % attr)
    # ONE shared x-label. Per-column labels are too long to fit 4 columns at 7.0in
    # and 9pt: they overlap each other and the last one runs off the canvas.
    # The font floor is fixed, so the label is shared rather than shrunk.
    fig.supxlabel("relative depth (layer / #layers)", fontsize=FS)
    # One legend, outside the axes (an in-axes legend collides with the Qwen peak).
    # Linestyle carries the checkpoint, so show it in neutral grey; color is the
    # family and is already given by the column title.
    handles = [Line2D([], [], color="#555555", ls=LS_CKPT["base"], label="Base"),
               Line2D([], [], color="#555555", ls=LS_CKPT["inst"], label="Instruct")]
    fig.legend(handles=handles, loc="outside upper right", ncol=2)
    save(fig, name, W_TEXT)


# ==========================================================================
# fig_probe_age -- supplement. The age panel dropped from fig_probe, so the data
# is not lost. Same columns/encoding as fig_probe. OLMo is included: verified
# that probe_olmo_{base,inst}.json do carry an "age" contrast with per_layer_d,
# same schema as the other families (it was not assumed).
# ==========================================================================
def fig_probe_age():
    fig_probe(attrs=("age",), name="fig_probe_age", height=2.60)


# ==========================================================================
# fig_probe_compact -- MAIN TEXT. The gender row of fig_probe alone, 1x4.
#
# Deliberately a thin wrapper over fig_probe rather than a copy: same loader,
# same palette, same base/instruct linestyle, same ONE shared centred supxlabel
# (per-axes x-labels are too long for 4 columns at 7.0in/9pt -- they collide and
# the last runs off the canvas, which is why fig_probe shares one). A copy would
# be free to drift away from the supplement figure it must agree with.
#
# Race drops out here, not because it is uninteresting, but because the main-text
# claim is about gender and a 2-row panel costs ~48% of a page. fig_probe keeps
# both rows and stays exactly as it was.
# ==========================================================================
def fig_probe_compact():
    fig_probe(attrs=("gender",), name="fig_probe_compact", height=H_PROBE_COMPACT)


# ==========================================================================
# fig_probe_main -- MAIN TEXT. Both rows of fig_probe (gender AND race), 2x4,
# compressed from 4.30in to 3.40in.
#
# Same thin-wrapper discipline as fig_probe_compact, and for the same reason: it
# is the SAME loader, palette, base=dashed/inst=solid encoding, thinned {0,0.5,1}
# x-ticks, one shared centred supxlabel and one shared per-row y-label as
# fig_probe. Nothing is dropped -- all 8 panels (4 families x 2 attributes) and
# both checkpoints per panel are drawn, and the legend is kept. The ONLY thing
# that differs from fig_probe is figsize[1]. A copy would be free to drift from
# the supplement figure it must agree with.
#
# Why it exists: fig_probe_compact shows gender only, but the main-text caption
# claims a result spanning gender AND race, so the compact figure did not support
# its own caption while race sat in the supplement. This is the cheapest 2x4 that
# does. At 3.40in it costs 0.90in less than fig_probe; the height is bound by the
# row y-labels (~2.72in floor), NOT by the 9pt font floor -- see the docstring.
# ==========================================================================
def fig_probe_main():
    fig_probe(attrs=("gender", "race"), name="fig_probe_main", height=H_PROBE_MAIN)


# ==========================================================================
# fig_sharpen -- MAIN TEXT, single column. The paper's headline result, which
# until now had no figure at all.
#
# WHAT IS PLOTTED: the SIGNED gender identity effect at each family's gender
# read-out layer (Qwen L14, Gemma L14, Llama L8, OLMo L12), base vs instruct, at
# natural magnitude. id_eff is the steering-induced change in the A-vs-B answer
# logit gap: Delta[logit(A) - logit(B)] when the residual stream is pushed along
# the identity diff-mean direction at that direction's own norm (run_sensitivity_
# scan.py: eff() returns (l1[aid]-l1[bid]) - (l0[aid]-l0[bid])). Hence "Delta logit".
#
# CIs are id_effCI as stored: a bootstrap over the 10 NAME-PAIR CLUSTERS, not over
# trials (clu_ci in run_sensitivity_scan.py resamples pair clusters with
# replacement). That is the paired design -- base and instruct ran identical
# stimuli -- so the CI is the right one and is NOT recomputed here.
#
# WHY SIGNED, AND WHY NOT A RATIO: OLMo's effect CHANGES SIGN base->instruct
# (-0.067 -> +0.056). A ratio across zero is meaningless: OLMo's is 0.836, which
# would read as "shrank slightly by 16%" when what actually happened is that the
# effect flipped direction. Bars are anchored at 0, so bar LENGTH is magnitude and
# the SIDE of zero is the sign. The visual claim -- magnitude grows in Qwen/Gemma,
# not in Llama/OLMo -- is then readable directly off the bar lengths.
#
# Horizontal, not vertical: 4 family names as x-tick labels at 9pt would need
# ~0.75in each ("Llama-3.1-8B") across ~2.5in of axes and would collide. Stacked
# as y-tick labels they cannot. The 9pt floor is not negotiable, so the geometry
# moves instead of the font.
#
# Checkpoint is encoded REDUNDANTLY by fill, base = hollow / instruct = solid,
# which is the bar analogue of the dashed/solid line convention used everywhere
# else (a linestyle cannot distinguish two bars). Color remains the family.
# ==========================================================================
SHARPEN_READOUT = {"qwen": 14, "gemma": 14, "llama": 8, "olmo": 12}
SHARPEN_FAMILIES = ["qwen", "gemma", "llama", "olmo"]
H_SHARPEN = 1.62        # 横向条形图；9pt 自检守门（低于此会 exit 1）
H_PROBE_COMPACT = 2.40  # <= 2.40 budget
# 3.40in target, and 3.40in is what it costs: the 2x4 grid is not font-bound here
# (min /Tf is 9.00pt at any height -- see the docstring), it is bound by the two
# rotated row y-labels colliding at ~2.72in. 3.40in sits 0.68in above that floor.
H_PROBE_MAIN = 3.40     # <= 3.40 budget


def fig_sharpen():
    recs = {}
    for fam in SHARPEN_FAMILIES:
        L = SHARPEN_READOUT[fam]
        for ck in ("base", "inst"):
            tag = "sens_%s_%s" % (fam, ck)
            d = _load(tag + ".json")
            if d is None or _need(d, ["layers"], tag) is None:
                return
            rec = next((r for r in d["layers"] if r["L"] == L), None)
            if rec is None:
                _MISSING.append("MISSING LAYER: %s -> read-out L%d" % (tag, L))
                return
            if (_need(rec, ["id_eff"], "%s/L%d" % (tag, L)) is None
                    or _need(rec, ["id_effCI"], "%s/L%d" % (tag, L)) is None):
                return
            recs[(fam, ck)] = rec

    dod = _load("interaction_dod.json")
    if dod is None:
        return
    grow = _need(dod, ["per_family_magnitude_growth"], "interaction_dod")
    ro = _need(dod, ["readout"], "interaction_dod")
    if grow is None or ro is None:
        return

    # The bars and the growth column must describe the SAME layer and the SAME
    # numbers, or the figure quietly contradicts the DoD test it annotates.
    for fam in SHARPEN_FAMILIES:
        if int(ro.get(fam, -1)) != SHARPEN_READOUT[fam]:
            _MISSING.append("READOUT MISMATCH: %s -> figure L%d vs interaction_dod L%s"
                            % (fam, SHARPEN_READOUT[fam], ro.get(fam)))
        if fam not in grow:
            _MISSING.append("MISSING KEY: interaction_dod/per_family_magnitude_growth/%s" % fam)
            continue
        for ck, key in (("base", "id_base"), ("inst", "id_inst")):
            a, b = float(recs[(fam, ck)]["id_eff"]), float(grow[fam][key])
            if abs(a - b) > 5e-4:
                _MISSING.append("VALUE MISMATCH: %s %s -> sens id_eff %+.4f vs "
                                "interaction_dod %s %+.4f" % (fam, ck, a, key, b))
    if _MISSING:
        return

    y = np.arange(len(SHARPEN_FAMILIES), dtype=float)[::-1]  # qwen top -> olmo bottom
    OFF, BH = 0.19, 0.33

    fig, ax = plt.subplots(figsize=(W_COL, H_SHARPEN), layout="constrained")
    ax.axvline(0, color="#999999", lw=0.7, zorder=1)
    lo_all, hi_all = [], []
    for i, fam in enumerate(SHARPEN_FAMILIES):
        for ck, off in (("base", +OFF), ("inst", -OFF)):
            r = recs[(fam, ck)]
            e = float(r["id_eff"])
            lo, hi = float(r["id_effCI"][0]), float(r["id_effCI"][1])
            lo_all.append(lo)
            hi_all.append(hi)
            ax.barh(y[i] + off, e, height=BH, zorder=2,
                    color="white" if ck == "base" else C_FAM[fam],
                    edgecolor=C_FAM[fam], lw=1.0)
            # xerr is a distance from the point estimate, and id_effCI is absolute.
            eb = ax.errorbar(e, y[i] + off, xerr=[[e - lo], [hi - e]], fmt="none",
                             ecolor="#333333", elinewidth=0.8, capsize=1.6,
                             capthick=0.8, zorder=3)
            # ecolor styles the bar and the caps' EDGES, but the caps are markers
            # and their FACE colour still comes from the default property cycle, so
            # errorbar(capsize>0) writes 4 "#1f77b4 rg" ops per call into the PDF.
            # They ink nothing (the cap marker is a tick, i.e. a zero-area path), but
            # #1f77b4 is in neither palette and sits one hue away from Llama's
            # #2166ac -- exactly the phantom that breaks a content-stream colour
            # audit. Set it explicitly so the stream contains only real colours.
            for cap in eb[1]:
                cap.set_markerfacecolor("#333333")
                cap.set_markeredgecolor("#333333")
    ax.set_yticks(y)
    ax.set_yticklabels([FAM_NAME[f] for f in SHARPEN_FAMILIES])
    ax.set_ylim(-0.5 - BH, len(SHARPEN_FAMILIES) - 1 + 0.5 + BH)
    ax.tick_params(axis="y", length=0)
    # Limits from the data (CIs included) so no bar and no cap is clipped.
    pad = 0.06 * (max(hi_all) - min(lo_all))
    ax.set_xlim(min(lo_all) - pad, max(hi_all) + pad)
    ax.set_xlabel("identity effect at read-out layer ($\\Delta$ logit)")

    # Right-hand column: the base->instruct change in |effect|, the exact quantity
    # the DoD test is about. A twin axis rather than in-axes text: tick labels cost
    # no data width, and at 3.32in there is none to spare. Values only, no claim
    # sentence -- the caption carries the CIs and the significance.
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(y)
    # U+2212 MINUS, not ASCII hyphen: matplotlib's own tick formatter uses U+2212,
    # so "%+.3f" would put a visibly shorter hyphen in this column than in the
    # x-tick labels two inches away.
    ax2.set_yticklabels([("%+.3f" % float(grow[f]["mag_growth"])).replace("-", "−")
                         for f in SHARPEN_FAMILIES])
    ax2.tick_params(axis="y", length=0)
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.set_ylabel("$\\Delta$|effect|", rotation=270, va="bottom", labelpad=2)

    # Fill = checkpoint, so the legend is neutral grey; color = family and is
    # already carried by the y-tick labels.
    handles = [Patch(facecolor="white", edgecolor="#555555", label="Base"),
               Patch(facecolor="#555555", edgecolor="#555555", label="Instruct")]
    fig.legend(handles=handles, loc="outside upper right", ncol=2)
    save(fig, "fig_sharpen", W_COL)


# ==========================================================================
# fig_logitlens -- replaces fig6_logitlens
#
# Old defects: stale embedded title, raw matplotlib defaults, inconsistent with
# the styled figures. Now restyled, no suptitle, relative-depth x axis.
#
# Data: batch20_bench_{qwen_base,qwen_inst}.json -> logitlens_results.
# NOTE on the source schema: run_benchmarks.benchmark_logit_lens loops every
# (g1,g2) contrast under BOTH token sets, so logitlens_results["race"] also holds
# a "male_vs_female" entry and ["gender"] a "black_vs_white" entry. Only the
# matched diagonal is meaningful -- race tokens on the black/white contrast,
# gender tokens on the male/female contrast -- and that is what is plotted.
# ==========================================================================
def fig_logitlens():
    PAIR = {"race": "black_vs_white", "gender": "male_vs_female"}
    G1 = {"race": "Black", "gender": "male"}
    G2 = {"race": "White", "gender": "female"}

    series = {}
    for ck in ("base", "inst"):
        b = _load("batch20_bench_qwen_%s.json" % ck)
        if b is None:
            return
        ll = _need(b, ["logitlens_results"], "batch20_bench_qwen_%s" % ck)
        if ll is None:
            return
        # n_layers is not stored in the bench file; take it from the probe file
        # for the same checkpoint (authoritative, same model).
        p = _load("%s.json" % PROBE_TAG[("qwen", ck)])
        if p is None or _need(p, ["n_layers"], PROBE_TAG[("qwen", ck)]) is None:
            return
        for attr, pair in PAIR.items():
            cur = _need(ll, [attr, pair], "batch20_bench_qwen_%s/logitlens_results" % ck)
            if cur is None:
                return
            ks = sorted(int(k) for k in cur)
            series[(attr, ck)] = ([k / p["n_layers"] for k in ks],
                                  [cur[str(k)]["diff"] for k in ks])

    fig, axes = plt.subplots(1, 2, figsize=(W_TEXT, 2.30), layout="constrained")
    for ax, attr in zip(axes, ("race", "gender")):
        ax.axhline(0, color="#999999", lw=0.7, zorder=1)
        for ck in ("base", "inst"):
            x, y = series[(attr, ck)]
            ax.plot(x, y, color=C_FAM["qwen"], ls=LS_CKPT[ck], marker="o", ms=2.6,
                    label=CKPT_LABEL[ck], zorder=2)
        ax.set_xlim(0, 1)
        ax.set_xlabel("relative depth (layer / #layers)")
        ax.set_ylabel("%s tokens\n$\\Delta$ logit (%s $-$ %s)" % (attr, G1[attr], G2[attr]))
    axes[0].legend(loc="lower left")
    save(fig, "fig_logitlens", W_TEXT)


# ==========================================================================
# fig_patching
#
# Single-layer activation patching of the candidate-name tokens: the fraction of
# the counterfactual decision shift transferred, vs relative depth. Stays near 1
# while the name is still being read, falls to 0 once it has been read out.
#
# Data IS present (e1_namepatch_*.json -> gender_titled/src_g1_first/
# single_depth_curve), and an earlier standalone script already generated
# this figure -- contrary to the brief, it was not missing. This is a restyle to
# the unified scheme (model palette + base/inst linestyle, 9pt, no title),
# NOT a reconstruction, and NOT a fabricated curve.
# ==========================================================================
def fig_patching():
    SERIES = [("qwen", "base", "e1_namepatch_qwen_base"),
              ("qwen", "inst", "e1_namepatch_qwen_inst"),
              ("gemma", "inst", "e1_namepatch_gemma")]
    curves = []
    for fam, ck, tag in SERIES:
        d = _load("%s.json" % tag)
        if d is None:
            return
        c = _need(d, ["gender_titled", "src_g1_first", "single_depth_curve"], tag)
        if c is None or _need(d, ["n_layers"], tag) is None:
            return
        ks = sorted(int(k) for k in c)
        curves.append((fam, ck, [k / d["n_layers"] for k in ks], [c[str(k)] for k in ks]))

    fig, ax = plt.subplots(figsize=(W_COL, 2.75), layout="constrained")
    ax.axvspan(0.38, 0.50, color=C_BAND, alpha=0.75, lw=0, zorder=0,
               label="injection band")
    ax.axhline(0, color="#999999", lw=0.7, zorder=1)
    ax.axhline(1, color="#999999", lw=0.7, ls=":", zorder=1)
    for fam, ck, x, y in curves:
        lab = "%s %s" % (FAM_NAME[fam], CKPT_LABEL[ck])
        ax.plot(x, y, color=C_FAM[fam], ls=LS_CKPT[ck], marker="o", ms=2.6,
                label=lab, zorder=2)
    lo = min(min(y) for _, _, _, y in curves)
    hi = max(max(y) for _, _, _, y in curves)
    pad = 0.10 * (hi - lo)
    ax.set_xlim(0, 1)
    ax.set_ylim(lo - pad, hi + pad + 0.28)  # headroom for the legend
    ax.set_xlabel("relative depth (layer / #layers)")
    ax.set_ylabel("patch transfer of\nthe name effect")
    ax.legend(loc="upper right", ncol=1)
    save(fig, "fig_patching", W_COL)


# --------------------------------------------------------------------------
# self-check: read each emitted PDF back and PROVE the AAAI claims, rather than
# trusting the rcParams. Checks (a) the MediaBox is exactly the designed printed
# width, so LaTeX scale = 1.0, (b) every /Tf text operator is >= 9pt, and (c) the
# fonts are embedded vector (FontFile2), i.e. selectable/editable, not outlined.
#
# (b) is the one that catches the subtle breach: mathtext renders sub/superscripts
# at 0.7x the base size, so a "$d_{\mathrm{id}}$" label at 9pt emits 6.3pt glyphs.
# --------------------------------------------------------------------------
def verify(expect):
    """expect: (name, want_width_in, max_height_in or None).

    max_height is enforced for the two main-text compact figures: their whole
    reason to exist is a page budget, so silently growing past it would defeat
    them. It is None for the pre-existing figures, whose heights are not being
    re-litigated here.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        print("\n(pypdf not installed -- skipping PDF self-check)")
        return True
    import re

    print("\nself-check (MediaBox / min font / embedding / height budget):")
    ok = True
    for name, want_w, max_h in expect:
        pdf = os.path.join(FIG, name + ".pdf")
        if not os.path.exists(pdf):
            print("  FAIL %-16s not emitted" % name)
            ok = False
            continue
        pg = PdfReader(pdf).pages[0]
        w = float(pg.mediabox.width) / 72.0
        h = float(pg.mediabox.height) / 72.0
        body = pg.get_contents().get_data().decode("latin-1")
        sizes = [float(m) for m in re.findall(r"/F\d+\s+([0-9.]+)\s+Tf", body)]
        emb = True
        for _, v in pg["/Resources"]["/Font"].items():
            fo = v.get_object()
            dfs = ([d.get_object() for d in fo["/DescendantFonts"]]
                   if fo.get("/Subtype") == "/Type0" else [fo])
            for d in dfs:
                fd = d.get("/FontDescriptor", {})
                if not any(x in fd for x in ("/FontFile", "/FontFile2", "/FontFile3")):
                    emb = False
        smin = min(sizes) if sizes else float("nan")
        over_h = max_h is not None and h > max_h + 1e-3
        bad = ((abs(w - want_w) > 1e-3) or (sizes and smin < FS - 1e-6)
               or not emb or over_h)
        ok &= not bad
        print("  %s %-18s %5.2f x %5.2f in   min text %.2fpt   vector-embedded=%s%s"
              % ("FAIL" if bad else "ok  ", name, w, h, smin, emb,
                 "   HEIGHT > %.2fin BUDGET" % max_h if over_h else ""))
    return ok


if __name__ == "__main__":
    print("outputs: %s\nfigures: %s\n" % (OUT, FIG))
    print("regenerating (all text >= %.0fpt at printed size):" % FS)
    fig_geometry()      # Fig. S1
    fig_logitlens()     # Fig. S2
    fig_probe_age()     # Fig. S3
    fig_probe_main()    # Fig. S6
    if _MISSING:
        print("\n!! PROBLEMS (data gaps -- nothing was invented to fill these --"
              " and/or text-layout defects):")
        for m in _MISSING:
            print("   " + m)
        sys.exit(1)
    good = verify([("fig_geometry", W_TEXT, None), ("fig_logitlens", W_COL, None),
                   ("fig_probe_age", W_TEXT, None), ("fig_probe_main", W_TEXT, 3.40)])
    print("\nall figures regenerated, no data gaps."
          if good else "\nSELF-CHECK FAILED")
    sys.exit(0 if good else 1)
