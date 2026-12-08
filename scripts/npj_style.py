#!/usr/bin/env python3
"""Figure conventions for this paper, in one place: the style of Ham et al.'s Nature papers.

  width        183 mm double column (also 120 mm 1.5 column, 89 mm single); height <= 170 mm
  type         Liberation Sans (Arial metrics), 7 pt labels, 6 pt ticks and legends, 8 pt bold panel letters
  panel labels bold lower-case a, b, c at the top-left, no parentheses; a few words of title beside it at most
  colors       one color per system in every figure (Okabe-Ito, color-blind safe):
               ERA5 black, generative ensemble (this work) vermilion, deterministic wrapper blue,
               raw trunk sky blue, ECMWF IFS bluish green, persistence orange, climatology gray
  lines        this work drawn on top and thickest; references thinner; 95 % ranges as light shading
  axes         left and bottom spines only, ticks outward, no grid, no legend frame
  maps         Robinson projection, filled contours on discrete levels (never raw pixels),
               RdBu_r for signed fields, YlOrRd for positive ones, thin dark coastlines,
               horizontal color bar below the map row
  matrices     shaded cells with a color bar; values go in the text or the tables, not in the cells
  format       vector PDF (fonts embedded as TrueType) beside a 400-dpi PNG; no figure-level title

All figures are drawn at their true final size so that what is on screen is what prints.
"""
from __future__ import annotations

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

MM = 1.0 / 25.4
SINGLE, ONE_HALF, DOUBLE = 89 * MM, 120 * MM, 183 * MM   # inches
MAX_H = 170 * MM

FS_BODY = 7.0       # axis labels
FS_TICK = 6.0       # tick labels, legends
FS_SMALL = 6.0      # secondary annotation
FS_PANEL = 8.0      # bold panel letter
FS_TITLE = 7.0      # optional short panel title next to the letter

# one color per system, in every figure
ERA = "#000000"      # ERA5 (observations)
GEN = "#D55E00"      # generative ensemble / member (this work)
GEN_LIGHT = "#F4B183"
DET = "#0072B2"      # deterministic wrapper
RAW = "#56B4E9"      # raw frozen trunk
IFS = "#009E73"      # ECMWF IFS (S2S)
PERS = "#E69F00"     # persistence
CLIM = "#8C8C8C"     # climatology
WARM = "#CC79A7"     # second accent (wind energy and other secondary quantities)
GRAY = "#8C8C8C"
CMAP_DIV = "RdBu_r"  # signed fields (anomalies, differences)
CMAP_SEQ = "YlOrRd"  # positive fields (sigma, power)
CMAP_MAT = "Blues"   # matrices of non-negative ratios
COAST_LW = 0.3
COAST_COLOR = "0.15"
SHADE_ALPHA = 0.2

RC = {
    # explicit family list = per-glyph fallback: Liberation Sans first, DejaVu Sans only for glyphs it lacks (e.g. U+207B)
    "font.family": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",   # covers U+207B etc. inside strings that also contain $...$
    "font.size": FS_BODY,
    "axes.labelsize": FS_BODY,
    "axes.titlesize": FS_TITLE,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_TICK,
    "axes.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "lines.linewidth": 1.0,
    "lines.markersize": 2.6,
    "patch.linewidth": 0.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "axes.labelpad": 2.0,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 0.9,
    "legend.labelspacing": 0.3,
    "legend.borderaxespad": 0.2,
    "axes.unicode_minus": True,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 400,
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
    height_mm  explicit height in millimeters (clamped to the 170 mm page limit)
    aspect     height/width, used when height_mm is not given
    """
    use()
    if height_mm is not None:
        h = min(height_mm * MM, MAX_H)
    else:
        h = width * (aspect if aspect is not None else 0.62)
        h = min(h, MAX_H)
    return plt.figure(figsize=(width, h))


GAP_PT = 8.0   # letter-to-title gap, in points


def panel(ax, letter: str, title: str = "", *, dx: float = -0.075, dy: float = 1.035,
          gap_pt: float = GAP_PT):
    """Bold lower-case panel letter, with an optional short title beside it.

    The title is offset from the letter in points, so the letter-title gap is identical in every panel.
    """
    ax.annotate(letter.lower(), xy=(dx, dy), xycoords="axes fraction",
                fontsize=FS_PANEL, fontweight="bold", va="bottom", ha="left",
                annotation_clip=False)
    if title:
        ax.annotate(title, xy=(dx, dy), xycoords="axes fraction",
                    xytext=(gap_pt, 0), textcoords="offset points",
                    fontsize=FS_TITLE, va="bottom", ha="left", color="0.1",
                    annotation_clip=False)


def despine(*axes):
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)


def coast(ax, lw: float = COAST_LW, color: str = COAST_COLOR):
    """Thin dark coastlines on a cartopy axes."""
    ax.coastlines(linewidth=lw, color=color)


def levels(vmin: float, vmax: float, n: int = 12):
    """Discrete contour levels; symmetric about zero when vmin == -vmax."""
    return np.linspace(vmin, vmax, n + 1)


def mapf(ax, lon, lat, field, lev, cmap=CMAP_DIV, extend="both"):
    """Filled contours of a lat-lon field on a cartopy axes (cyclic in longitude), the house map look.

    lon, lat are 1-D (degrees); field is (lat, lon). Returns the contour set for the color bar.
    """
    import cartopy.crs as ccrs
    from cartopy.util import add_cyclic_point
    f, lon_c = add_cyclic_point(np.asarray(field), coord=np.asarray(lon))
    cs = ax.contourf(lon_c, np.asarray(lat), f, levels=lev, cmap=cmap, extend=extend,
                     transform=ccrs.PlateCarree())
    coast(ax)
    ax.set_global()
    try:
        ax.spines["geo"].set_linewidth(0.4)
    except Exception:
        pass
    return cs


def dotci(ax, x, y, lo=None, hi=None, color=GEN, marker="o", ms=3.2, label=None, lw=0.8, zorder=3):
    """A point estimate with its 95 % interval as a vertical whisker (the house replacement for bars)."""
    x = np.atleast_1d(x); y = np.atleast_1d(y)
    if lo is not None and hi is not None:
        ax.vlines(x, lo, hi, color=color, lw=lw, zorder=zorder)
    ax.plot(x, y, marker, color=color, ms=ms, mec="white", mew=0.4, ls="none", label=label, zorder=zorder + 1)


def hbar(fig, mappable, axes, label: str = "", *, pad: float = 0.012, height: float = 0.010,
         shrink: float = 1.0, ticks=None, extend: str = "neither"):
    """Horizontal color bar hung directly below one axes or a group of axes.

    `axes` may be one axes or a list; the bar spans their combined width (times `shrink`)
    and sits `pad` below the lowest one, in figure fractions. Call after the final layout.
    """
    axes = list(axes) if hasattr(axes, "__iter__") else [axes]
    x0 = min(a.get_position().x0 for a in axes)
    x1 = max(a.get_position().x1 for a in axes)
    y0 = min(a.get_position().y0 for a in axes)
    w = (x1 - x0) * shrink
    cax = fig.add_axes([x0 + (x1 - x0 - w) / 2, y0 - pad - height, w, height])
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend=extend, ticks=ticks)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=FS_TICK, length=1.5, width=0.4, pad=1.0)
    if label:
        cb.set_label(label, fontsize=FS_BODY, labelpad=1.5)
    return cb


def save(fig, path, *, pdf: bool = True):
    """Write the raster preview and the vector file the journal wants."""
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=400, bbox_inches="tight", pad_inches=0.02)
    if pdf:
        fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {p}" + (f" (+ .pdf)" if pdf else ""), flush=True)
