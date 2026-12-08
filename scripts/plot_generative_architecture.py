#!/usr/bin/env python3
"""Main-text architecture figure for the *generative* Rescene.

The earlier architecture diagram (FigS2) predates the generative pivot: it shows
only the frozen trunk and the deterministic slow clock, so it no longer depicts
the system any result in the paper was produced with. This version keeps that
figure's content and palette but adds the two things that actually make the
emulator work — the SpectralGenHead and the inference-time perturbation operator
whose band limit is what makes the cascade measurable (Fig 3).

Drawn at the journal's 180 mm double-column width, as full-width rows rather than
a 2x2 grid: at 180 mm a half-width panel leaves ~85 mm for a six-stage flow,
which cannot hold legible 6-7 pt type inside the boxes. Full-width rows keep
every box wide enough for the label it carries.

The four rows are split across two files, at the same row heights in both:

  gen_fig_architecture         main text     a  one 6 h step of the deployed system
                                             b  perturbation construction / band limit
  gen_fig_architecture_detail  supplementary a  slow-clock LP / HP modules
                                             b  training recipes and ensemble rollout
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import DATA_DIR, PSF, ROOT  # noqa
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj  # noqa: E402
from plot_rescene_architecture import (  # noqa: E402
    NAVY, NAVY2, BLUE, LBLUE, ORANGE, LORANGE, GRAY, LGRAY, MGRAY, WHITE, EDGE, TEXT,
    rbox, label, arr, load_t2m_stack, draw_stack_fig,
)

# Type sizes, all expressed off the journal constants so they end at 6-7 pt on
# the printed page. FS_HEAD is the largest thing inside the diagram.
FS_HEAD = npj.FS_BODY           # 7.0  group headers, large math symbols
FS_MAIN = npj.FS_BODY - 0.5     # 6.5  primary in-box label
FS_SUB = npj.FS_SMALL           # 6.0  secondary in-box label, free annotation

LW_BOX = 0.6                    # default box outline
LW_GRP = 0.8                    # group container outline
LW_ARR = 0.6
MS_ARR = 4.0                    # arrow head, in points
MS_SM = 3.4


def line(ax, pts, c, lw=LW_ARR):
    """Arrow-less connector; arr() with ms=0 renders nothing."""
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=lw,
            solid_capstyle="round", solid_joinstyle="round", zorder=2,
            transform=ax.transAxes, clip_on=False)


GREEN = "#2f7d54"
LGREEN = "#dcece2"

# Figure geometry. Kept at module level so the layout can be checked without
# re-deriving it. Both figures are 180 mm wide; the row heights below are the
# physical millimetres each row occupied in the original single-file layout, so
# splitting the figure does not restretch any panel.
#
# Row a is taller than it was: the ERA5 input stack has to be large enough to
# read as an atmospheric field, and the two learned branches are stacked so the
# reader sees them run in parallel off the same trunk. 50 mm buys both and the
# sheet still ends well under the 170 mm page limit.
ROW_MM = {"a": 50.00, "b": 27.20, "c": 33.00, "d": 30.50}
TOP_MM = 5.50        # headroom for the bold panel letter of the first row
BOT_MM = 1.50        # trimmed away by the tight bbox; keeps nothing clipped

MAIN_H_MM = TOP_MM + ROW_MM["a"] + 8.80 + ROW_MM["b"] + BOT_MM        # 93.00


def _rows(fig_h_mm, rows, gap_mm):
    """Stack full-width rows top-down at fixed physical heights.

    rows      list of (key, x0, width) in figure fraction
    returns   {key: [x0, y0, w, h]} plus the y of every inter-row gap center
    """
    out, gaps = {}, []
    top = 1.0 - TOP_MM / fig_h_mm
    for i, (key, x0, w) in enumerate(rows):
        h = ROW_MM[key] / fig_h_mm
        out[key] = [x0, top - h, w, h]
        top -= h
        if i < len(rows) - 1:
            gaps.append(top - 0.5 * gap_mm / fig_h_mm)
            top -= gap_mm / fig_h_mm
    return out, gaps


# Row a starts further in than it used to: the enlarged ERA5 stack needs ~17 mm
# of margin to its left, so the drawing area gives that up rather than letting
# the stack collide with the trunk inlet.
AXES_MAIN, GAPS_MAIN = _rows(MAIN_H_MM, [("a", 0.132, 0.848), ("b", 0.045, 0.940)], 8.80)
# The panel letters would otherwise sit at two different x, because row a now
# begins 0.087 further right than row b. Expressed in row-a axes fractions, this
# dx puts a's letter on the same figure-x as b's.
DX_A = (0.045 - 0.012 * 0.940 - 0.132) / 0.848
# The supplementary detail sheet (rows c, d) is laid out in millimeters further
# down; see SHEET_W / SHEET_H.

# The rule that separated the deployed-system row from the rest of the old
# figure. It now sits 3.5 mm under row a, as it did before.
DIVIDER_Y = AXES_MAIN["a"][1] - 3.50 / MAIN_H_MM

# ERA5 globe stack, in figure coordinates: 16.8 x 9.3 mm, centered on the trunk
# inlet of panel a (axes-fraction y = GRP_MID on row a). Both edges are the old
# 11.9 x 6.6 mm scaled by sqrt(2), i.e. twice the glyph area at the same shape.
STACK_W, STACK_H_MM, STACK_OFF = 0.0933, 9.33, 0.0062
# The [69x120x240] caption is 16.3 mm wide at 6 pt (half-width 0.045 of the
# 180 mm sheet), so its center cannot go left of ~0.0485 without hanging off the
# canvas. The enlarged stack is centered at 0.0562, which clears that and still
# sits inside the stack's own x-span, so the caption reads as belonging to it.
STACK_LABEL_X = 0.0562

# Panel a: the frozen trunk feeds a splitter on the row centreline, and the two
# learned branches sit one above the other so they read as parallel rather than
# sequential. GRP_MID is the trunk -> split -> sum centreline; the two learned
# containers share a common left edge and width.
GRP_MID = 0.510
COL_L, COL_W = 0.150, 0.132          # splitter / context column
GRP_L, GRP_W = 0.340, 0.360          # learned group containers
BOX_L, BOX_W = 0.360, 0.320          # the single box inside each of them


def panel_a(ax):
    """a: one 6-h step of the deployed generative system.

    Deliberately coarse. The slow clock is opened up in the supplementary
    figure's row a and the generative head in row b of this one, so drawing
    either one's internals here would only say the same thing twice at half the
    type size. What the reader has to take away from this row is the wiring —
    input, frozen trunk, split, the two learned branches running in parallel off
    it, sum — and the three parameter counts that add up to the paper's 0.4 M.
    """
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    npj.panel(ax, "a", "Generative Rescene — one 6 h step", dx=DX_A, dy=1.03)
    col_r = COL_L + COL_W                       # 0.282, right edge of the column
    box_r = BOX_L + BOX_W                       # 0.680

    # --- fast clock (frozen). Spans the full band because it feeds both of the
    # learned branches that sit stacked to its right.
    rbox(ax, 0.000, 0.055, 0.128, 0.890, LBLUE, ec=NAVY, lw=LW_GRP, rs=0.03, z=1)
    label(ax, 0.064, 0.888, "Fast clock", fs=FS_HEAD, c=NAVY)
    rbox(ax, 0.014, 0.3225, 0.100, 0.375, NAVY, rs=0.022, lw=LW_BOX)
    label(ax, 0.064, 0.590, "Frozen", fs=FS_MAIN, c=WHITE)
    label(ax, 0.064, 0.518, "trunk", fs=FS_MAIN, c=WHITE)
    label(ax, 0.064, 0.412, "6 h step", fs=FS_SUB, c=LBLUE, weight="normal")
    label(ax, 0.064, 0.115, "0 trainable", fs=FS_SUB, c=NAVY, weight="normal")
    arr(ax, (-0.019, GRP_MID), (0.000, GRP_MID), c=NAVY, lw=LW_ARR, ms=MS_ARR)

    # --- splitter: blur, then the LP / HP bands it produces, in one element ---
    cx = COL_L + 0.5 * COL_W
    rbox(ax, COL_L, 0.330, COL_W, 0.360, LGRAY, ec=GRAY, rs=0.02, lw=LW_BOX)
    label(ax, cx, 0.640, "blur & split", fs=FS_SUB, c=GRAY)
    rbox(ax, 0.164, 0.485, 0.104, 0.100, BLUE, rs=0.018, lw=LW_BOX)
    label(ax, cx, 0.535, r"$LP$", fs=FS_MAIN, c=WHITE)
    rbox(ax, 0.164, 0.365, 0.104, 0.100, ORANGE, rs=0.018, lw=LW_BOX)
    label(ax, cx, 0.415, r"$HP$", fs=FS_MAIN, c=WHITE)
    arr(ax, (0.114, GRP_MID), (COL_L, GRP_MID), c=NAVY, lw=LW_ARR, ms=MS_ARR)

    # --- context, above the splitter so its feed does not cross the LP / HP
    # elbows on their way up to the slow clock.
    rbox(ax, COL_L, 0.720, COL_W, 0.225, NAVY2, rs=0.02, lw=LW_BOX)
    label(ax, cx, 0.892, "context", fs=FS_MAIN, c=WHITE)
    label(ax, cx, 0.818, r"cond · $LP_c$", fs=FS_SUB, c=LBLUE, weight="normal")
    label(ax, cx, 0.757, "DOY · lead · clim", fs=FS_SUB, c=LBLUE, weight="normal")

    # --- slow clock (learned, deterministic). One box; row a of the supplement
    # is the exploded view.
    rbox(ax, GRP_L, 0.520, GRP_W, 0.425, LORANGE, ec=ORANGE, lw=LW_GRP, rs=0.03, z=1)
    label(ax, 0.520, 0.895, "Slow clock", fs=FS_HEAD, c=ORANGE)
    rbox(ax, BOX_L, 0.600, BOX_W, 0.215, ORANGE, rs=0.02, lw=LW_BOX)
    label(ax, 0.520, 0.752, "deterministic update", fs=FS_MAIN, c=WHITE)
    label(ax, 0.520, 0.663, r"$y_{LP}$ and $HP'$", fs=FS_SUB, c=WHITE, weight="normal")
    label(ax, 0.520, 0.558, "0.33 M learned", fs=FS_SUB, c=ORANGE, weight="normal")
    # three feeds, on three separate y so no elbow rides on another
    arr(ax, (col_r, 0.782), (BOX_L, 0.782), c=NAVY, lw=LW_ARR, ms=MS_ARR)
    line(ax, [(col_r, 0.535), (0.302, 0.535), (0.302, 0.722)], BLUE)
    arr(ax, (0.302, 0.722), (BOX_L, 0.722), c=BLUE, lw=LW_ARR, ms=MS_ARR)
    line(ax, [(col_r, 0.415), (0.322, 0.415), (0.322, 0.655)], ORANGE)
    arr(ax, (0.322, 0.655), (BOX_L, 0.655), c=ORANGE, lw=LW_ARR, ms=MS_ARR)

    # --- generative head (learned, stochastic). One box; panel b is the
    # exploded view, and the band limit it draws is what Fig. 3 measures.
    rbox(ax, GRP_L, 0.055, GRP_W, 0.425, LGREEN, ec=GREEN, lw=LW_GRP, rs=0.03, z=1)
    label(ax, 0.520, 0.430, "Generative head", fs=FS_HEAD, c=GREEN)
    rbox(ax, BOX_L, 0.135, BOX_W, 0.215, GREEN, rs=0.02, lw=LW_BOX)
    label(ax, 0.520, 0.287, r"band-limited perturbation $p_t$", fs=FS_MAIN, c=WHITE)
    label(ax, 0.520, 0.198, r"fresh $z\sim\mathcal{N}(0,I)$ each step", fs=FS_SUB,
          c=LGREEN, weight="normal")
    label(ax, 0.520, 0.093, "0.06 M learned", fs=FS_SUB, c=GREEN, weight="normal")

    # --- sum + output. Both branches converge on the same vertical, one from
    # above and one from below, which is the whole point of the row.
    sx = 0.755
    rbox(ax, 0.735, 0.442, 0.040, 0.140, WHITE, ec=NAVY, lw=LW_GRP, rs=0.02, z=5)
    label(ax, sx, GRP_MID + 0.002, "+", fs=FS_HEAD + 1.0, c=NAVY)
    line(ax, [(box_r, 0.708), (sx, 0.708)], ORANGE)
    arr(ax, (sx, 0.708), (sx, 0.582), c=ORANGE, lw=LW_ARR, ms=MS_ARR)
    line(ax, [(box_r, 0.243), (sx, 0.243)], GREEN)
    arr(ax, (sx, 0.243), (sx, 0.442), c=GREEN, lw=LW_ARR, ms=MS_ARR)
    rbox(ax, 0.792, 0.400, 0.208, 0.225, LBLUE, ec=NAVY, rs=0.02, lw=LW_BOX)
    label(ax, 0.896, 0.565, r"$y_{t+1}=y_{LP}+HP'+p_t$", fs=FS_MAIN, c=NAVY)
    label(ax, 0.896, 0.455, "one ensemble member", fs=FS_SUB, c=GRAY, weight="normal")
    arr(ax, (0.775, 0.5125), (0.792, 0.5125), c=NAVY, lw=LW_ARR, ms=MS_ARR)


def panel_b(ax):
    """b: the generative head and the inference-time perturbation operator."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    npj.panel(ax, "b", "Perturbation: construction and band limit", dx=-0.012, dy=1.045)

    label(ax, 0.015, 0.945, "construction (learned once)", fs=FS_MAIN, c=GREEN, ha="left")
    stages = [(0.015, r"$z$", LGRAY, GRAY, GRAY), (0.216, r"$\times A_v(k)$", GREEN, GREEN, WHITE),
              (0.417, r"$\mathcal{F}^{-1}$", NAVY2, NAVY2, WHITE), (0.618, r"$\times\,m(x)$", NAVY, NAVY, WHITE),
              (0.819, r"$\times\,s_v$", NAVY, NAVY, WHITE)]
    for x, s, fc, ec, tc in stages:
        rbox(ax, x, 0.605, 0.166, 0.270, fc, ec=ec, rs=0.025, lw=LW_BOX)
        label(ax, x + 0.083, 0.740, s, fs=FS_MAIN, c=tc)
    for i in range(len(stages) - 1):
        arr(ax, (stages[i][0] + 0.166, 0.740), (stages[i + 1][0], 0.740), c=EDGE,
            lw=LW_ARR, ms=MS_SM)
    label(ax, 0.2825, 0.520, "measured ERA5 anomaly spectrum — not learned", fs=FS_SUB,
          c=GREEN, weight="normal")

    label(ax, 0.015, 0.400, "inference operator (applied every step)", fs=FS_MAIN,
          c=ORANGE, ha="left")
    ops = [(0.015, "AR(1)\n" + r"$\rho=0.9$"), (0.265, "low-pass\n" + r"$k\leq 20$"),
           (0.515, "mid-band\n" + r"$\times 0.54$"), (0.765, "per-var\nscale")]
    for x, s in ops:
        rbox(ax, x, 0.040, 0.220, 0.285, LORANGE, ec=ORANGE, rs=0.025, lw=LW_BOX)
        label(ax, x + 0.110, 0.1825, s, fs=FS_SUB, c=ORANGE)
    for i in range(len(ops) - 1):
        arr(ax, (ops[i][0] + 0.220, 0.1825), (ops[i + 1][0], 0.1825), c=ORANGE,
            lw=LW_ARR, ms=MS_SM)
    arr(ax, (0.875, 0.605), (0.875, 0.325), c=EDGE, lw=LW_ARR, ms=MS_SM)


# --------------------------------------------------------------- supplementary
# The supplementary detail figure (gen_fig_architecture_detail) is drawn in
# millimeters on a single sheet-sized axes with equal aspect, so box corners are
# truly round and every gap is a physical distance on the printed page.
#
# Colors follow the paper's one-color-per-system key (scripts/npj_style.py):
#   frozen trunk      raw-trunk sky blue      npj.RAW
#   slow clock        deterministic blue      npj.DET
#   generative head   this work, vermilion    npj.GEN
#   ERA5 input        black                   npj.ERA
# Learned operations are tinted boxes in their system color; tensors are white
# boxes with a gray outline; connectors are dark gray.
SHEET_W = 183.0                  # mm (npj.DOUBLE)
SHEET_H = 76.0                   # mm
D_INK = "0.10"                   # primary text
D_SOFT = "0.38"                  # secondary text
D_LINE = "0.30"                  # connectors
D_EDGE = "0.55"                  # tensor outlines
D_FS = npj.FS_BODY               # 7 pt, labels inside boxes
D_FS2 = npj.FS_SMALL             # 6 pt, secondary text
D_LW = 0.5                       # box outlines and connectors (pt)
D_HEAD = 4.2                     # arrow-head mutation scale


def _tint(c, f):
    """Mix color `c` with white; `f` is the share of white."""
    from matplotlib.colors import to_rgb
    return tuple(v + (1.0 - v) * f for v in to_rgb(c))


def _box(ax, x, y, w, h, *, fc="white", ec=D_EDGE, lw=D_LW, r=0.9, z=3):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, clip_on=False))


def _op(ax, x, y, w, h, c, **kw):
    """A learned operation of the system whose key color is `c`."""
    _box(ax, x, y, w, h, fc=_tint(c, 0.80), ec=c, **kw)


def _txt(ax, x, y, s, *, fs=D_FS, c=D_INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, zorder=8, clip_on=False, **kw)


def _arrow(ax, p0, p1, c=D_LINE):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=D_HEAD, lw=D_LW,
                                 color=c, shrinkA=0, shrinkB=0, zorder=4, clip_on=False))


def _poly(ax, pts, c=D_LINE):
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=D_LW,
            solid_joinstyle="miter", solid_capstyle="butt", zorder=4, clip_on=False)


def _letter(ax, letter, title, y):
    """npj.panel at a millimeter position on the sheet axes."""
    npj.panel(ax, letter, title, dx=1.5 / SHEET_W, dy=y / SHEET_H)


def panel_c(ax, letter="a", top=SHEET_H - 3.6):
    """Slow-clock LP / HP modules (deterministic wrapper, npj.DET)."""
    _letter(ax, letter, "Slow-clock modules", top)
    x_in, w_in = 4.0, 18.0                  # LP / HP input column
    x_out, w_out = 166.0, 14.0              # y_LP / HP' output column
    stages = [(30.0, "FiLM"), (64.0, "1×1"), (98.0, "CNN"), (132.0, "Spectral damping")]
    w_st = 26.0
    h = 8.5                                  # row box height
    y_lp, y_hp = 57.0, 37.5                  # row centers
    h_in = 5.0                               # side-input box height
    y_side_lp = y_lp + h / 2 + 3.2           # bottom of the LP side inputs
    y_side_hp = y_hp + h / 2 + 3.2

    # ---- low-pass path
    _txt(ax, x_in, y_lp + h / 2 + 1.0, "Low-pass path", fs=D_FS2, c=D_SOFT, ha="left", va="bottom")
    _box(ax, x_in, y_lp - h / 2, w_in, h)
    _txt(ax, x_in + w_in / 2, y_lp, r"$LP$")
    x_bl, w_bl = stages[0][0], stages[-1][0] + w_st - stages[0][0]
    _op(ax, x_bl, y_lp - h / 2, w_bl, h, npj.DET)
    _txt(ax, x_bl + w_bl / 2, y_lp + 1.6, r"Climatology blend $\alpha(h)$")
    _txt(ax, x_bl + w_bl / 2, y_lp - 1.9, r"$y_{LP}=(1-\alpha)\,LP+\alpha\,LP_c$", fs=D_FS2, c=D_SOFT)
    _box(ax, x_out, y_lp - h / 2, w_out, h)
    _txt(ax, x_out + w_out / 2, y_lp, r"$y_{LP}$")
    _arrow(ax, (x_in + w_in, y_lp), (x_bl, y_lp))
    _arrow(ax, (x_bl + w_bl, y_lp), (x_out, y_lp))
    # side inputs drop straight into the blend
    for xc, w, s in [(77.0, 22.0, r"$LP_c$ (climatology)"), (111.0, 14.0, "Conditions")]:
        _box(ax, xc - w / 2, y_side_lp, w, h_in)
        _txt(ax, xc, y_side_lp + h_in / 2, s, fs=D_FS2)
        _arrow(ax, (xc, y_side_lp), (xc, y_lp + h / 2))

    # ---- high-pass path
    _txt(ax, x_in, y_hp + h / 2 + 1.0, "High-pass path", fs=D_FS2, c=D_SOFT, ha="left", va="bottom")
    _box(ax, x_in, y_hp - h / 2, w_in, h)
    _txt(ax, x_in + w_in / 2, y_hp, r"$HP$")
    for i, (sx, st) in enumerate(stages):
        _op(ax, sx, y_hp - h / 2, w_st, h, npj.DET)
        _txt(ax, sx + w_st / 2, y_hp, st)
        nxt = stages[i + 1][0] if i < len(stages) - 1 else x_out
        _arrow(ax, (sx + w_st, y_hp), (nxt, y_hp))
    _box(ax, x_out, y_hp - h / 2, w_out, h)
    _txt(ax, x_out + w_out / 2, y_hp, r"$HP'$")
    _arrow(ax, (x_in + w_in, y_hp), (stages[0][0], y_hp))
    xc = stages[0][0] + w_st / 2
    _box(ax, xc - 7.0, y_side_hp, 14.0, h_in)
    _txt(ax, xc, y_side_hp + h_in / 2, "Conditions", fs=D_FS2)
    _arrow(ax, (xc, y_side_hp), (xc, y_hp + h / 2))


def panel_d(ax, letter="b", top=27.0):
    """Training recipes (left) and the ensemble rollout (right)."""
    _letter(ax, letter, "Training and ensemble rollout", top)
    y_sub = top - 2.6                        # sub-header baseline row

    # ---- what is trained how
    _txt(ax, 4.0, y_sub, "Training", fs=D_FS2, c=D_SOFT, ha="left")
    rows = [("Frozen trunk", "Never updated", npj.RAW),
            ("Slow clock", "Unrolled 10 days; MSE + seasonal + spectral", npj.DET),
            ("Generative head", "Single step; energy score + high-pass penalty", npj.GEN)]
    xw, ww, hh = 4.0, 25.0, 5.2
    for i, (name, how, c) in enumerate(rows):
        yc = y_sub - 6.2 - 6.9 * i
        _op(ax, xw, yc - hh / 2, ww, hh, c)
        _txt(ax, xw + ww / 2, yc, name)
        _txt(ax, xw + ww + 2.5, yc, how, fs=D_FS2, ha="left")

    # ---- ensemble rollout
    x0 = 98.0
    _txt(ax, x0, y_sub, "Ensemble rollout", fs=D_FS2, c=D_SOFT, ha="left")
    yc, hb = y_sub - 9.6, 10.0
    yb = yc - hb / 2
    # initial condition (ERA5)
    _box(ax, x0, yb, 14.0, hb, ec=npj.ERA)
    _txt(ax, x0 + 7.0, yc + 1.8, r"IC $x_0$")
    _txt(ax, x0 + 7.0, yc - 2.0, "ERA5", fs=D_FS2, c=D_SOFT)
    # N members, drawn as a short stack
    xm, wm, st = 119.0, 16.0, 1.1
    for k in (2, 1):
        _box(ax, xm + k * st, yb + k * st, wm, hb, fc=_tint(npj.GEN, 0.80), ec=npj.GEN, z=3 - k)
    _box(ax, xm, yb, wm, hb, fc=npj.GEN, ec=npj.GEN, z=4)
    _txt(ax, xm + wm / 2, yc + 1.8, "Member", c="white")
    _txt(ax, xm + wm / 2, yc - 2.0, r"$n=1\ldots N$", fs=D_FS2, c="white")
    # one 6 h step of the full system, with fresh noise
    xs, ws = 143.0, 15.0
    _box(ax, xs, yb, ws, hb, ec=D_LINE)
    _txt(ax, xs + ws / 2, yc + 1.8, "6 h step")
    _txt(ax, xs + ws / 2, yc - 2.0, r"Fresh $z$", fs=D_FS2, c=npj.GEN)
    # output
    xo, wo = 163.5, 17.5
    _op(ax, xo, yb, wo, hb, npj.GEN)
    _txt(ax, xo + wo / 2, yc + 1.8, "100 years")
    _txt(ax, xo + wo / 2, yc - 2.0, "146 100 steps", fs=D_FS2, c=D_SOFT)
    _arrow(ax, (x0 + 14.0, yc), (xm, yc))
    _arrow(ax, (xm + wm + 2 * st, yc), (xs, yc))
    _arrow(ax, (xs + ws, yc), (xo, yc))
    # autoregressive feedback: the predicted state is the next input
    yl = yb - 3.2
    _poly(ax, [(xs + ws / 2, yb), (xs + ws / 2, yl), (xm + wm / 2, yl)], c=npj.GEN)
    _arrow(ax, (xm + wm / 2, yl), (xm + wm / 2, yb), c=npj.GEN)
    _txt(ax, (xs + ws / 2 + xm + wm / 2) / 2, yl - 0.6, "Feed predicted state at every step",
         fs=D_FS2, c=npj.GEN, va="top")


def _width_anchor(fig):
    """Pin the saved width to 180 mm.

    npj.save crops with bbox_inches="tight" and pad_inches=0.02, so the file is
    only as wide as the widest drawn element. The two figures here have
    different right-most elements, which would print them at slightly different
    scales — and therefore at different effective type sizes — on a 180 mm
    column. An invisible full-width rule inset by exactly the 0.02 in pad makes
    both crops come out at 180.0 mm.
    """
    pad = 0.02 / npj.DOUBLE                      # pad_inches as a figure fraction
    fig.add_artist(plt.Line2D([pad, 1.0 - pad], [0.5, 0.5],
                              transform=fig.transFigure, color="none", lw=0))


def figure_main(lat, lon, fields_in, out: Path):
    """Main text: the deployed 6 h step (a) and the perturbation operator (b)."""
    fig = npj.figure(npj.DOUBLE, height_mm=MAIN_H_MM)
    fig.patch.set_facecolor(WHITE)
    ax_a = fig.add_axes(AXES_MAIN["a"])
    ax_b = fig.add_axes(AXES_MAIN["b"])
    for ax in (ax_a, ax_b):
        ax.set_facecolor(WHITE)

    panel_a(ax_a); panel_b(ax_b)

    # ERA5 input stack, centered on the trunk inlet of panel a. Its figure-y has
    # to be re-derived from the row rectangle now that the canvas is shorter.
    ax_x0, ax_y0, ax_w, ax_h = AXES_MAIN["a"]
    stack_h = STACK_H_MM / MAIN_H_MM
    inlet_y = ax_y0 + GRP_MID * ax_h
    # draw_stack_fig staggers its four glyphs upward, so the visual center of the
    # stack is half a stagger above the rectangle it is given.
    stack_y0 = inlet_y - 0.5 * (stack_h + 3 * STACK_OFF * 0.9)
    draw_stack_fig(fig, lon, lat, fields_in, (0.002, stack_y0, STACK_W, stack_h),
                   n_show=4, offset=STACK_OFF)
    fig.text(STACK_LABEL_X, stack_y0 - 1.155 / MAIN_H_MM, r"$x_t$ ERA5", ha="center",
             va="top", fontsize=FS_SUB, fontweight="bold", color=GRAY)
    fig.text(STACK_LABEL_X, stack_y0 - 3.795 / MAIN_H_MM, r"$[69{\times}120{\times}240]$",
             ha="center", va="top", fontsize=FS_SUB, color=GRAY)

    fig.add_artist(plt.Line2D([0.020, 0.988], [DIVIDER_Y, DIVIDER_Y],
                              transform=fig.transFigure, color=MGRAY, lw=0.4))
    _width_anchor(fig)
    npj.save(fig, out)


def figure_detail(out: Path):
    """Supplement: slow-clock internals (a) and training / ensemble rollout (b), Ham-style blocks and map slabs."""
    import numpy as np
    import ham_diagram as hd
    W, H = 183.0, 84.0
    d = np.load(PSF / "fig1_schematic_fields.npz",
                allow_pickle=True)
    lon, lat = d["lon"], d["lat"]
    RAWC, DETC, GENC = npj.RAW, npj.DET, npj.GEN
    INK, GRY = "0.1", "0.42"
    SW, SH, FSI = 13.0, 6.5, 4.8
    sk = SH * hd.SKEW
    fig = npj.figure(npj.DOUBLE, height_mm=H)
    ax = hd.canvas(fig, W, H)

    def T(x, y, s, fs=6.0, c=INK, ha="center", weight="normal", ls=1.0):
        ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va="center", fontweight=weight, zorder=9, linespacing=ls)

    def block(x, yc, w, lab, col=DETC, h=7.5, dd=3.0, txt="white"):
        hd.cuboid(ax, x, yc - h / 2, w, h, dd, col)
        T(x + w / 2, yc, lab, fs=FSI, c=txt, ls=0.95)
        return x + w + dd * np.cos(np.deg2rad(35.0))

    def slab_at(xl, yc, field=None, cmap="RdYlBu_r", sym=False, label=None, below=False):
        x, y = xl - sk / 2, yc - SH / 2
        if field is None:
            hd.blank_slab(ax, x, y, SW, SH, fc="0.93", edge="0.45")
        else:
            m = float(np.percentile(np.abs(field), 99.0)) if sym else None
            hd.slab(ax, x, y, SW, SH, field, lon, lat, cmap=cmap, vmin=(-m if sym else None), vmax=(m if sym else None))
        if label:
            T(xl + SW / 2 + sk / 2 - sk / 2, yc + (-5.4 if below else 5.4), label, fs=6.0)
        return xl + SW + sk / 2          # right edge mid x

    def letter(x, y, s, title):
        ax.text(x, y, s, fontsize=npj.FS_PANEL, fontweight="bold", va="center", ha="left", color=INK)
        ax.text(x + 3.6, y, title, fontsize=npj.FS_TITLE, va="center", ha="left", color=INK)

    # ---------------------------------------------------------------- a: slow-clock modules
    letter(1.5, 81.0, "a", "Slow-clock modules")
    hd.region(ax, 26.0, 44.5, 104.0, 33.0, DETC)
    Y1, Y2 = 68.0, 52.0
    r = slab_at(5.0, Y1, d["lp"], label=r"Low-pass $LP$")
    hd.arrow(ax, (r + 0.3, Y1), (35.8, Y1))
    e = block(36.0, Y1, 24.0, "Climatology blend " + r"$\alpha(h)$")
    T(48.0, 75.0, r"Climatology $LP_c$, lead $h$, day of year", fs=FSI, c=GRY)
    hd.arrow(ax, (48.0, 73.9), (48.0, 73.2), lw=0.5, ms=3.5)
    T(87.0, Y1 + 3.0, r"$y_{LP}=(1-\alpha)\,LP+\alpha\,LP_c$", fs=6.0, c=hd.shade(DETC, -0.35))
    r = slab_at(5.0, Y2, d["hp"], cmap="RdBu_r", sym=True, label=r"High-pass $HP$", below=True)
    hd.arrow(ax, (r + 0.3, Y2), (35.8, Y2))
    x = xe = 36.0
    for w, lab in ((10.0, "FiLM"), (8.0, "1×1 conv"), (10.0, "CNN"), (16.0, "Spectral damping")):
        if x > 36.0:
            hd.arrow(ax, (xe + 0.2, Y2), (x - 0.2, Y2), lw=0.5, ms=3.5)
        xe = block(x, Y2, w, lab)
        x = xe + 3.0
    T(41.0, 59.4, "Lead, day of year", fs=FSI, c=GRY)
    hd.arrow(ax, (41.0, 58.4), (41.0, 57.7), lw=0.5, ms=3.5)
    sx, sy = 136.0, 60.0
    hd.path(ax, [(e + 0.2, Y1), (sx, Y1), (sx, sy + 1.6)])
    hd.path(ax, [(xe + 0.2, Y2), (sx, Y2), (sx, sy - 1.6)])
    hd.plus(ax, sx, sy, r=1.5)
    T(sx - 6.2, Y1 + 1.6, r"$y_{LP}$", fs=6.0)
    T(sx - 6.2, Y2 + 1.6, r"$HP'$", fs=6.0)
    hd.arrow(ax, (sx + 1.6, sy), (143.6, sy))
    slab_at(144.0, sy, d["slow"], label=r"Slow-clock output $y_{LP}+HP'$")

    # ---------------------------------------------------------------- b: training and ensemble rollout
    letter(1.5, 37.5, "b", "Training and ensemble rollout")
    T(4.0, 31.5, "Training", fs=6.0, c=GRY, ha="left")
    rows = ((RAWC, "Frozen trunk", "Never updated"),
            (DETC, "Slow clock", "Unrolled for 10 days; MSE + seasonal + spectral loss"),
            (GENC, "Generative head", "Single step; energy score + high-pass penalty"))
    for i, (col, name, desc) in enumerate(rows):
        yc = 24.5 - 8.5 * i
        hd.cuboid(ax, 5.0, yc - 2.5, 6.0, 5.0, 2.2, col)
        T(15.0, yc, name, fs=6.0, ha="left", weight="bold", c=hd.shade(col, -0.35))
        T(38.0, yc, desc, fs=6.0, ha="left", c=INK)
    T(100.0, 31.5, "Ensemble rollout", fs=6.0, c=GRY, ha="left")
    Yr = 18.0
    r = slab_at(100.0, Yr, d["x_t"], label=r"Initial state $x_0$")
    hd.arrow(ax, (r + 0.3, Yr), (122.0, Yr))
    for k in (2, 1):
        hd.blank_slab(ax, 122.0 - sk / 2 + 1.4 * k, Yr - SH / 2 + 1.4 * k, SW, SH, fc="0.95", edge="0.5")
    r = slab_at(122.0, Yr, d["y"], label=None)
    T(129.5, Yr - 5.6, r"Members $n=1\ldots N$", fs=6.0)
    hd.arrow(ax, (r + 0.3, Yr), (145.8, Yr))
    for j, col in enumerate((RAWC, DETC, GENC)):
        hd.cuboid(ax, 146.0 + 3.6 * j, Yr - 4.0, 2.6, 8.0, 2.0, col)
    T(152.0, Yr - 6.6, "6-h step,\nfresh noise", fs=FSI, c=GRY, ls=0.95)
    hd.arrow(ax, (157.4, Yr), (161.0, Yr))
    T(171.0, Yr + 1.6, "100 years", fs=6.0, weight="bold")
    T(171.0, Yr - 1.8, "146 100 steps", fs=FSI, c=GRY)
    hd.path(ax, [(153.0, Yr + 5.6), (153.0, Yr + 9.6), (131.0, Yr + 9.6), (131.0, Yr + 5.0)], lw=0.5, color="0.45", ms=3.5)
    T(142.0, Yr + 11.0, "Each member feeds back its own state", fs=FSI, c=GRY)
    npj.save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--out", default=str(PSF / "gen_fig_architecture.png"))
    args = ap.parse_args()

    npj.use()
    plt.rcParams.update({"mathtext.fontset": "dejavusans",
                         "figure.facecolor": WHITE, "savefig.facecolor": WHITE,
                         "axes.facecolor": WHITE})

    lat, lon, fields_in = load_t2m_stack(Path(args.root_dir),
                                         [f"2022_{i:04d}.h5" for i in (0, 40, 80, 120)], split="test")

    out = Path(args.out)
    figure_main(lat, lon, fields_in, out)
    figure_detail(out.with_name(out.stem + "_detail" + out.suffix))


if __name__ == "__main__":
    main()
