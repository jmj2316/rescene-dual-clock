#!/usr/bin/env python3
"""Nature Portfolio (npj) figure conventions, in one place.

The figures in this paper were originally drawn 15-19 inches wide. Reproduced at
the journal's 180 mm double-column width that is a 2.5-2.7x reduction, which
turns 9 pt text into ~3.4 pt — below the legibility floor. The fix is to draw at
the true final size and set type in real points, so what you see is what prints.

Nature Portfolio artwork spec used here:
  width        89 mm (single column), 120 mm (1.5 column), 180 mm (double)
  max height   170 mm with caption on the same page (247 mm full page)
  type         sans-serif, 5-7 pt at final size; 7 pt body, 8 pt bold panel letter
  panel labels bold lower-case a, b, c — no parentheses, no trailing period
  rules        >= 0.25 pt
  format       vector (PDF) for line art, alongside a raster preview
"""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt

MM = 1.0 / 25.4
SINGLE, ONE_HALF, DOUBLE = 89 * MM, 120 * MM, 180 * MM   # inches
MAX_H = 170 * MM

FS_BODY = 7.0       # axis labels, tick labels, legends
FS_SMALL = 6.0      # footnotes, secondary annotation
FS_PANEL = 8.0      # bold panel letter
FS_TITLE = 7.0      # optional short panel title next to the letter

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": FS_BODY,
    "axes.labelsize": FS_BODY,
    "axes.titlesize": FS_TITLE,
    "xtick.labelsize": FS_BODY - 0.5,
    "ytick.labelsize": FS_BODY - 0.5,
    "legend.fontsize": FS_BODY - 0.5,
    "axes.linewidth": 0.5,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.0,
    "lines.markersize": 2.6,
    "patch.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.0,
    "legend.labelspacing": 0.35,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 600,
    "pdf.fonttype": 42,          # embed as TrueType, keeps text editable
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


def use():
    """Apply the journal rcParams. Call once at the top of a figure script."""
    plt.rcParams.update(RC)


def figure(width: float = DOUBLE, height_mm: float | None = None,
           aspect: float | None = None) -> matplotlib.figure.Figure:
    """A figure at true final size.

    width      inches — pass SINGLE / ONE_HALF / DOUBLE
    height_mm  explicit height in millimetres (clamped to the 170 mm page limit)
    aspect     height/width, used when height_mm is not given
    """
    use()
    if height_mm is not None:
        h = min(height_mm * MM, MAX_H)
    else:
        h = width * (aspect if aspect is not None else 0.62)
        h = min(h, MAX_H)
    return plt.figure(figsize=(width, h))


GAP_PT = 9.0   # letter-to-title gap, in points — see note below


def panel(ax, letter: str, title: str = "", *, dx: float = -0.075, dy: float = 1.035,
          gap_pt: float = GAP_PT):
    """Bold lower-case panel letter, with an optional short title beside it.

    Nature style puts the description in the caption, so `title` should be a few
    words at most — or nothing.

    The title is offset from the letter in POINTS, not in axes fractions. An axes
    fraction is meaningless here: the same 0.045 that clears the letter on a
    180 mm panel is under half a millimetre on a 25 mm one, which renders as
    "aERA5". A points offset is identical in every panel of every figure, which
    is what makes the letter-title gap look deliberate across a figure set.
    """
    ax.annotate(letter.lower(), xy=(dx, dy), xycoords="axes fraction",
                fontsize=FS_PANEL, fontweight="bold", va="bottom", ha="left",
                annotation_clip=False)
    if title:
        ax.annotate(title, xy=(dx, dy), xycoords="axes fraction",
                    xytext=(gap_pt, 0), textcoords="offset points",
                    fontsize=FS_TITLE, va="bottom", ha="left", color="0.15",
                    annotation_clip=False)


def despine(*axes):
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)


def save(fig, path, *, pdf: bool = True):
    """Write the raster preview and, for line art, the vector the journal wants."""
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=600, bbox_inches="tight", pad_inches=0.02)
    if pdf:
        fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {p}" + (f" (+ .pdf)" if pdf else ""), flush=True)
