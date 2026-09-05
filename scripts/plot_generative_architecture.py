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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj  # noqa: E402
from paths import DATA_DIR, PSF  # noqa: E402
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
ROW_MM = {"a": 41.25, "b": 27.20, "c": 33.00, "d": 30.50}
TOP_MM = 5.50        # headroom for the bold panel letter of the first row
BOT_MM = 1.50        # trimmed away by the tight bbox; keeps nothing clipped

MAIN_H_MM = TOP_MM + ROW_MM["a"] + 8.80 + ROW_MM["b"] + BOT_MM        # 84.25 -> 84
DETAIL_H_MM = TOP_MM + ROW_MM["c"] + 6.50 + ROW_MM["d"] + BOT_MM      # 77.00


def _rows(fig_h_mm, rows, gap_mm):
    """Stack full-width rows top-down at fixed physical heights.

    rows      list of (key, x0, width) in figure fraction
    returns   {key: [x0, y0, w, h]} plus the y of every inter-row gap centre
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


AXES_MAIN, GAPS_MAIN = _rows(MAIN_H_MM, [("a", 0.100, 0.880), ("b", 0.045, 0.940)], 8.80)
# Rows c and d are narrower than a and b — their right-hand annotations stop
# around x = 0.92. On their own sheet that would leave all the slack on one
# side, so they start further in and sit centred on the 180 mm width.
AXES_DETAIL, _ = _rows(DETAIL_H_MM, [("c", 0.057, 0.940), ("d", 0.057, 0.940)], 6.50)

# The rule that separated the deployed-system row from the rest of the old
# figure. It now sits 3.5 mm under row a, as it did before.
DIVIDER_Y = AXES_MAIN["a"][1] - 3.50 / MAIN_H_MM

# ERA5 globe stack, in figure coordinates: 11.9 x 6.6 mm, centred 0.8 mm below
# the trunk inlet of panel a (axes-fraction y = GRP_MID on row a).
STACK_W, STACK_H_MM, STACK_OFF = 0.066, 6.60, 0.0035
# The [69x120x240] caption is 16.3 mm wide at 6 pt, so centring it on the stack
# would push it off the left edge of the sheet. 0.0485 is the leftmost centre
# that keeps it on the canvas; it still sits inside the stack's own x-span.
STACK_LABEL_X = 0.0485

# Panel a shares one band for the three coloured group containers, so the row
# has a single top and a single bottom line and no group leaves dead space
# under it. GRP_MID is the trunk -> blur -> sum centreline.
GRP_B, GRP_T = 0.100, 0.945
GRP_HEAD_Y, GRP_FOOT_Y = 0.880, 0.155
GRP_MID = 0.490


def panel_a(ax):
    """a: one 6-h step of the deployed generative system."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    npj.panel(ax, "a", "Generative Rescene — one 6 h step", dx=-0.012, dy=1.03)
    grp_h = GRP_T - GRP_B

    # --- fast clock (frozen) ---
    rbox(ax, 0.000, GRP_B, 0.114, grp_h, LBLUE, ec=NAVY, lw=LW_GRP, rs=0.03, z=1)
    label(ax, 0.057, GRP_HEAD_Y, "Fast clock", fs=FS_HEAD, c=NAVY)
    rbox(ax, 0.012, 0.260, 0.090, 0.460, NAVY, rs=0.022, lw=LW_BOX)
    label(ax, 0.057, 0.610, "Frozen", fs=FS_MAIN, c=WHITE)
    label(ax, 0.057, 0.530, "trunk", fs=FS_MAIN, c=WHITE)
    label(ax, 0.057, 0.390, "6 h step", fs=FS_SUB, c=LBLUE, weight="normal")
    label(ax, 0.057, GRP_FOOT_Y, "0 trainable", fs=FS_SUB, c=NAVY, weight="normal")
    arr(ax, (-0.022, GRP_MID), (0.000, GRP_MID), c=NAVY, lw=LW_ARR, ms=MS_ARR)

    # --- blur / split ---
    rbox(ax, 0.130, 0.390, 0.073, 0.200, LGRAY, ec=GRAY, rs=0.02, lw=LW_BOX)
    label(ax, 0.1665, 0.540, "blur", fs=FS_SUB, c=GRAY)
    label(ax, 0.1665, 0.442, "split", fs=FS_SUB, c=GRAY)
    arr(ax, (0.102, GRP_MID), (0.130, GRP_MID), c=NAVY, lw=LW_ARR, ms=MS_ARR)
    rbox(ax, 0.130, 0.670, 0.073, 0.130, BLUE, rs=0.02, lw=LW_BOX)
    label(ax, 0.1665, 0.735, r"$LP$", fs=FS_HEAD, c=WHITE)
    rbox(ax, 0.130, 0.215, 0.073, 0.130, ORANGE, rs=0.02, lw=LW_BOX)
    label(ax, 0.1665, 0.280, r"$HP$", fs=FS_HEAD, c=WHITE)
    arr(ax, (0.1665, 0.590), (0.1665, 0.670), c=BLUE, lw=LW_ARR, ms=MS_SM)
    arr(ax, (0.1665, 0.390), (0.1665, 0.345), c=ORANGE, lw=LW_ARR, ms=MS_SM)

    # --- context. The LP line passes above it and the HP line below it, so the
    # DOY box sits under the context box rather than on top of the LP path.
    rbox(ax, 0.220, 0.495, 0.148, 0.210, NAVY2, rs=0.02, lw=LW_BOX)
    label(ax, 0.294, 0.645, "context", fs=FS_MAIN, c=WHITE)
    label(ax, 0.294, 0.555, r"cond, $LP_c$", fs=FS_SUB, c=LBLUE, weight="normal")
    rbox(ax, 0.220, 0.320, 0.148, 0.115, LGRAY, ec=GRAY, rs=0.02, lw=LW_BOX)
    label(ax, 0.294, 0.3775, "DOY · lead · clim", fs=FS_SUB, c=GRAY)
    arr(ax, (0.294, 0.435), (0.294, 0.495), c=NAVY, lw=LW_ARR, ms=MS_SM)

    # --- slow clock (learned, deterministic) ---
    rbox(ax, 0.385, GRP_B, 0.132, grp_h, LORANGE, ec=ORANGE, lw=LW_GRP, rs=0.03, z=1)
    label(ax, 0.451, GRP_HEAD_Y, "Slow clock", fs=FS_HEAD, c=ORANGE)
    rbox(ax, 0.396, 0.545, 0.110, 0.220, ORANGE, rs=0.02, lw=LW_BOX)
    label(ax, 0.451, 0.695, r"$\alpha(h)$-blend", fs=FS_MAIN, c=WHITE)
    label(ax, 0.451, 0.598, r"$y_{LP}$", fs=FS_SUB, c=WHITE, weight="normal")
    rbox(ax, 0.396, 0.225, 0.110, 0.215, NAVY, rs=0.02, lw=LW_BOX)
    label(ax, 0.451, 0.372, r"$r_\theta$", fs=FS_HEAD, c=WHITE)
    label(ax, 0.451, 0.280, r"$HP'$", fs=FS_SUB, c=LBLUE, weight="normal")
    label(ax, 0.451, GRP_FOOT_Y, "0.33 M learned", fs=FS_SUB, c=ORANGE, weight="normal")

    arr(ax, (0.203, 0.735), (0.396, 0.745), c=BLUE, lw=LW_ARR, ms=MS_ARR)
    arr(ax, (0.203, 0.280), (0.396, 0.300), c=ORANGE, lw=LW_ARR, ms=MS_ARR)
    arr(ax, (0.368, 0.590), (0.396, 0.610), c=NAVY, lw=LW_ARR, ms=MS_ARR)

    # --- generative head (learned, stochastic) ---
    rbox(ax, 0.533, GRP_B, 0.169, grp_h, LGREEN, ec=GREEN, lw=LW_GRP, rs=0.03, z=1)
    label(ax, 0.6175, GRP_HEAD_Y, "Generative head", fs=FS_HEAD, c=GREEN)
    rbox(ax, 0.545, 0.640, 0.145, 0.130, LGRAY, ec=GRAY, rs=0.02, lw=LW_BOX)
    label(ax, 0.6175, 0.705, r"$z\sim\mathcal{N}(0,I)$", fs=FS_SUB, c=GRAY)
    rbox(ax, 0.545, 0.395, 0.145, 0.210, GREEN, rs=0.02, lw=LW_BOX)
    label(ax, 0.6175, 0.536, r"$A_v(k)$ envelope", fs=FS_SUB, c=WHITE)
    label(ax, 0.6175, 0.443, "fixed to ERA5", fs=FS_SUB, c=LGREEN, weight="normal")
    rbox(ax, 0.545, 0.225, 0.145, 0.130, NAVY, rs=0.02, lw=LW_BOX)
    label(ax, 0.6175, 0.290, r"$m(x)\cdot s_v$", fs=FS_SUB, c=WHITE)
    label(ax, 0.6175, GRP_FOOT_Y, "0.06 M learned", fs=FS_SUB, c=GREEN, weight="normal")
    arr(ax, (0.6175, 0.640), (0.6175, 0.605), c=GRAY, lw=LW_ARR, ms=MS_SM)
    arr(ax, (0.6175, 0.395), (0.6175, 0.355), c=GREEN, lw=LW_ARR, ms=MS_SM)

    # --- sum + output, in line at the end of the row ---
    rbox(ax, 0.743, 0.430, 0.035, 0.120, WHITE, ec=NAVY, lw=LW_GRP, rs=0.02, z=5)
    label(ax, 0.7605, GRP_MID, "+", fs=FS_HEAD + 1.0, c=NAVY)
    # generative head -> sum, up the corridor between the group and the sum
    line(ax, [(0.690, 0.290), (0.7225, 0.290), (0.7225, GRP_MID)], GREEN)
    arr(ax, (0.7225, GRP_MID), (0.743, GRP_MID), c=GREEN, lw=LW_ARR, ms=MS_SM)
    # slow clock -> sum, routed BELOW the generative head so no box is crossed
    line(ax, [(0.451, GRP_B), (0.451, 0.048), (0.7605, 0.048)], ORANGE)
    arr(ax, (0.7605, 0.048), (0.7605, 0.430), c=ORANGE, lw=LW_ARR, ms=MS_ARR)
    rbox(ax, 0.794, 0.383, 0.206, 0.215, LBLUE, ec=NAVY, rs=0.02, lw=LW_BOX)
    label(ax, 0.897, 0.528, r"$y_{t+1}=y_{LP}+HP'+p_t$", fs=FS_MAIN, c=NAVY)
    label(ax, 0.897, 0.432, "one ensemble member", fs=FS_SUB, c=GRAY, weight="normal")
    arr(ax, (0.778, GRP_MID), (0.794, GRP_MID), c=NAVY, lw=LW_ARR, ms=MS_ARR)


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
           (0.515, "mid-band\n" + r"$\times 0.55$"), (0.765, "per-var\nscale")]
    for x, s in ops:
        rbox(ax, x, 0.040, 0.220, 0.285, LORANGE, ec=ORANGE, rs=0.025, lw=LW_BOX)
        label(ax, x + 0.110, 0.1825, s, fs=FS_SUB, c=ORANGE)
    for i in range(len(ops) - 1):
        arr(ax, (ops[i][0] + 0.220, 0.1825), (ops[i + 1][0], 0.1825), c=ORANGE,
            lw=LW_ARR, ms=MS_SM)
    arr(ax, (0.875, 0.605), (0.875, 0.325), c=EDGE, lw=LW_ARR, ms=MS_SM)


def panel_c(ax, letter="c"):
    """Slow-clock LP / HP modules. Row c of the old figure, a of the supplement."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    npj.panel(ax, letter, "Slow-clock modules", dx=-0.012, dy=1.06)

    # Each side input sits directly over the box it feeds and drops straight in,
    # so no connector has to cut across another element.
    # --- LP branch ---
    rbox(ax, 0.015, 0.535, 0.105, 0.260, BLUE, rs=0.02, lw=LW_BOX)
    label(ax, 0.0675, 0.665, r"$LP$", fs=FS_HEAD, c=WHITE)
    rbox(ax, 0.330, 0.865, 0.100, 0.135, LBLUE, ec=NAVY, rs=0.02, lw=LW_BOX)
    label(ax, 0.380, 0.9325, r"$LP_c$", fs=FS_MAIN, c=NAVY)
    rbox(ax, 0.450, 0.865, 0.100, 0.135, LGRAY, ec=GRAY, rs=0.02, lw=LW_BOX)
    label(ax, 0.500, 0.9325, "cond", fs=FS_SUB, c=GRAY)
    rbox(ax, 0.320, 0.535, 0.240, 0.260, ORANGE, rs=0.025, lw=LW_BOX)
    label(ax, 0.440, 0.717, r"$\alpha(h)$", fs=FS_MAIN, c=WHITE)
    label(ax, 0.440, 0.612, "blend", fs=FS_SUB, c=WHITE, weight="normal")
    rbox(ax, 0.615, 0.535, 0.120, 0.260, NAVY, rs=0.02, lw=LW_BOX)
    label(ax, 0.675, 0.665, r"$y_{LP}$", fs=FS_HEAD, c=WHITE)
    arr(ax, (0.120, 0.665), (0.320, 0.665), c=NAVY, lw=LW_ARR, ms=MS_ARR)
    arr(ax, (0.380, 0.865), (0.380, 0.795), c=NAVY, lw=LW_ARR, ms=MS_ARR)
    arr(ax, (0.500, 0.865), (0.500, 0.795), c=GRAY, lw=LW_ARR, ms=MS_ARR)
    arr(ax, (0.560, 0.665), (0.615, 0.665), c=NAVY, lw=LW_ARR, ms=MS_ARR)
    label(ax, 0.755, 0.665, r"$=(1-\alpha)LP+\alpha LP_c$", fs=FS_SUB, c=GRAY,
          ha="left", weight="normal")

    # --- HP branch ---
    rbox(ax, 0.015, 0.055, 0.105, 0.260, ORANGE, rs=0.02, lw=LW_BOX)
    label(ax, 0.0675, 0.185, r"$HP$", fs=FS_HEAD, c=WHITE)
    rbox(ax, 0.180, 0.390, 0.105, 0.130, LGRAY, ec=GRAY, rs=0.02, lw=LW_BOX)
    label(ax, 0.2325, 0.455, "cond", fs=FS_SUB, c=GRAY)
    xs = [0.150, 0.335, 0.520, 0.705]
    for i, (sx, st) in enumerate(zip(xs, ["FiLM", "1×1", "CNN", "spec.\ndamp"])):
        rbox(ax, sx, 0.055, 0.165, 0.260, NAVY if i % 2 == 0 else NAVY2, rs=0.02, lw=LW_BOX)
        label(ax, sx + 0.0825, 0.185, st, fs=FS_SUB, c=WHITE)
        if i < len(xs) - 1:
            arr(ax, (sx + 0.165, 0.185), (xs[i + 1], 0.185), c=EDGE, lw=LW_ARR, ms=MS_SM)
    arr(ax, (0.120, 0.185), (0.150, 0.185), c=NAVY, lw=LW_ARR, ms=MS_ARR)
    arr(ax, (0.2325, 0.390), (0.2325, 0.315), c=ORANGE, lw=LW_ARR, ms=MS_ARR)
    label(ax, 0.890, 0.185, r"$HP'$", fs=FS_HEAD, c=ORANGE, ha="left")


def panel_d(ax, letter="d"):
    """Training recipes and ensemble rollout. Row d of the old figure, b here."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    npj.panel(ax, letter, "Training and ensemble rollout", dx=-0.012, dy=1.045)

    # training recipes
    rows = [(0.920, "frozen trunk", "never updated", NAVY, LBLUE),
            (0.755, "slow clock", "AR-unrolled 10 d, MSE + seasonal + spectral", ORANGE, LORANGE),
            (0.590, "generative head", "single-step, energy score + high-pass penalty", GREEN, LGREEN)]
    for y, name, how, c, fc in rows:
        rbox(ax, 0.015, y - 0.0725, 0.235, 0.145, fc, ec=c, rs=0.02, lw=LW_BOX)
        label(ax, 0.1325, y, name, fs=FS_MAIN, c=c)
        label(ax, 0.275, y, how, fs=FS_SUB, c=GRAY, ha="left", weight="normal")

    # rollout
    rbox(ax, 0.015, 0.120, 0.115, 0.300, LBLUE, ec=NAVY, rs=0.025, lw=LW_BOX)
    label(ax, 0.0725, 0.270, "IC $x_0$", fs=FS_MAIN, c=NAVY)
    for i, dy in enumerate((0.000, 0.015, 0.030)):
        rbox(ax, 0.215 + dy, 0.110 + dy, 0.145, 0.300, WHITE if i < 2 else NAVY,
             ec=NAVY, rs=0.025, z=3 + i, lw=LW_BOX)
    label(ax, 0.3175, 0.355, "member", fs=FS_MAIN, c=WHITE)
    label(ax, 0.3175, 0.245, r"$n=1\ldots N$", fs=FS_SUB, c=LBLUE, weight="normal")
    rbox(ax, 0.435, 0.120, 0.155, 0.300, LORANGE, ec=ORANGE, rs=0.025, lw=LW_BOX)
    label(ax, 0.5125, 0.340, r"$y_{6\mathrm{h}}$", fs=FS_HEAD, c=ORANGE)
    label(ax, 0.5125, 0.210, "fresh $z$ each step", fs=FS_SUB, c=GRAY, weight="normal")
    rbox(ax, 0.680, 0.120, 0.175, 0.300, NAVY, rs=0.025, lw=LW_BOX)
    label(ax, 0.7675, 0.320, "10 years", fs=FS_MAIN, c=WHITE)
    label(ax, 0.7675, 0.215, "14 610 steps", fs=FS_SUB, c=LBLUE, weight="normal")
    arr(ax, (0.130, 0.270), (0.215, 0.270), c=NAVY, lw=LW_ARR, ms=MS_ARR)
    arr(ax, (0.390, 0.270), (0.435, 0.270), c=NAVY, lw=LW_ARR, ms=MS_ARR)
    arr(ax, (0.590, 0.270), (0.680, 0.270), c=NAVY, lw=LW_ARR, ms=MS_ARR)
    line(ax, [(0.5125, 0.120), (0.5125, 0.048), (0.3175, 0.048)], ORANGE)
    arr(ax, (0.3175, 0.048), (0.3175, 0.110), c=ORANGE, lw=LW_ARR, ms=MS_ARR)
    label(ax, 0.415, 0.012, "feed predicted state", fs=FS_SUB, c=ORANGE, weight="normal")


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

    # ERA5 input stack, centred on the trunk inlet of panel a. Its figure-y has
    # to be re-derived from the row rectangle now that the canvas is shorter.
    ax_x0, ax_y0, ax_w, ax_h = AXES_MAIN["a"]
    stack_h = STACK_H_MM / MAIN_H_MM
    inlet_y = ax_y0 + GRP_MID * ax_h
    # draw_stack_fig staggers its four glyphs upward, so the visual centre of the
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
    """Supplement: slow-clock internals (a) and training / rollout (b)."""
    fig = npj.figure(npj.DOUBLE, height_mm=DETAIL_H_MM)
    fig.patch.set_facecolor(WHITE)
    ax_c = fig.add_axes(AXES_DETAIL["c"])
    ax_d = fig.add_axes(AXES_DETAIL["d"])
    for ax in (ax_c, ax_d):
        ax.set_facecolor(WHITE)

    panel_c(ax_c, letter="a")
    panel_d(ax_d, letter="b")
    _width_anchor(fig)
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
