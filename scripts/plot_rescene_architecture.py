#!/usr/bin/env python3
"""High-impact-journal Rescene architecture figure (navy / orange / gray)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_DIR, PSF  # noqa: E402

from analog_lrf.config import MODEL_VARIABLES
from stormer.data.iterative_dataset import get_data_given_path

# Professional palette (close to reference ocean-GAN figure)
NAVY = "#1B3A5C"
NAVY2 = "#2E5A88"
BLUE = "#4A90C4"
LBLUE = "#D6E8F5"
ORANGE = "#E07A3D"
LORANGE = "#F5D5C0"
GRAY = "#5A6570"
LGRAY = "#EEF1F4"
MGRAY = "#C5CCD4"
WHITE = "#FFFFFF"
EDGE = "#1A2330"
TEXT = "#1A2330"


def rbox(ax, x, y, w, h, fc, *, ec=EDGE, lw=1.15, rs=0.02, z=3, alpha=1.0):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.004,rounding_size={rs}",
            linewidth=lw,
            edgecolor=ec,
            facecolor=fc,
            alpha=alpha,
            transform=ax.transAxes,
            zorder=z,
            clip_on=False,
        )
    )


def label(ax, x, y, s, *, fs=9, c=TEXT, ha="center", va="center", weight="bold", style="normal"):
    ax.text(
        x,
        y,
        s,
        transform=ax.transAxes,
        fontsize=fs,
        color=c,
        ha=ha,
        va=va,
        fontweight=weight,
        fontstyle=style,
        zorder=6,
        clip_on=False,
    )


def arr(ax, p0, p1, *, c=EDGE, lw=1.1, ms=9, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=ms,
            lw=lw,
            color=c,
            linestyle=ls,
            zorder=2,
            clip_on=False,
        )
    )


def panel_tag(ax, letter, title):
    label(ax, 0.0, 0.98, letter, fs=13, ha="left", va="top", weight="bold")
    label(ax, 0.045, 0.975, title, fs=10, ha="left", va="top", weight="bold", c=NAVY)


def load_t2m_stack(root_dir: Path, files: list[str], split: str = "test"):
    jt = list(MODEL_VARIABLES).index("2m_temperature")
    lat_full = np.load(root_dir / "lat.npy")
    lon = np.load(root_dir / "lon.npy")
    lat = lat_full[1:] if lat_full.size == 121 else lat_full
    fields = []
    for name in files:
        path = root_dir / split / name
        if not path.exists():
            path = root_dir / "train" / name
        x = get_data_given_path(str(path), list(MODEL_VARIABLES))
        fields.append(x[jt])
    return lat, lon, np.stack(fields, axis=0)


def draw_stack_fig(fig, lon, lat, fields, rect, *, cmap="RdYlBu_r", vmin=240, vmax=310, n_show=4, offset=0.006):
    """Stacked Mollweide ERA5 glyphs in figure coordinates (same as fig0 pipeline)."""
    import cartopy.crs as ccrs

    lon2d, lat2d = np.meshgrid(lon, lat)
    n = min(n_show, fields.shape[0])
    idxs = np.linspace(0, fields.shape[0] - 1, n).astype(int)
    left0, bottom0, width, height = rect
    for k, i in enumerate(idxs):
        left = left0 + k * offset
        bottom = bottom0 + k * offset * 0.9
        iax = fig.add_axes([left, bottom, width, height], projection=ccrs.Mollweide())
        iax.set_global()
        iax.pcolormesh(
            lon2d,
            lat2d,
            fields[i],
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            shading="auto",
        )
        try:
            iax.coastlines(linewidth=0.3, color="k", alpha=0.55)
        except Exception:
            pass
        iax.set_frame_on(False)
        iax.set_zorder(20 + k)


def axes_to_fig_rect(ax_rect, ax_box):
    """Map axes-fraction box (x,y,w,h) inside panel ax_rect (fig L,B,W,H) → figure rect."""
    al, ab, aw, ah = ax_rect
    x, y, w, h = ax_box
    return (al + aw * x, ab + ah * y, aw * w, ah * h)


def panel_a(ax):
    """A: one-step Rescene architecture — clean L→R flow."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_tag(ax, "A", "Rescene architecture (one 6 h step)")

    # Fast clock (ERA5 stack sits to the left of this panel in figure coords)
    rbox(ax, 0.06, 0.28, 0.28, 0.58, LBLUE, ec=NAVY, lw=1.5, rs=0.03)
    label(ax, 0.20, 0.80, "Fast clock", fs=10, c=NAVY)
    rbox(ax, 0.10, 0.42, 0.20, 0.30, NAVY, rs=0.022)
    label(ax, 0.20, 0.61, "Frozen Sonny", fs=9, c=WHITE)
    label(ax, 0.20, 0.53, "trunk", fs=8, c=LBLUE, weight="normal")
    label(ax, 0.20, 0.46, "6 h step", fs=8, c=LBLUE, weight="normal")
    label(ax, 0.20, 0.32, r"$x^{\mathrm{trunk}}$", fs=9, c=NAVY)
    arr(ax, (0.00, 0.58), (0.06, 0.58), c=NAVY, lw=1.25)

    # Split
    rbox(ax, 0.46, 0.48, 0.10, 0.20, LGRAY, ec=GRAY, rs=0.02)
    label(ax, 0.51, 0.61, "blur", fs=8, c=GRAY)
    label(ax, 0.51, 0.54, "split", fs=8, c=GRAY)
    arr(ax, (0.42, 0.58), (0.46, 0.58), c=NAVY)

    rbox(ax, 0.46, 0.74, 0.10, 0.12, BLUE, rs=0.02)
    label(ax, 0.51, 0.80, r"$LP$", fs=11, c=WHITE)
    rbox(ax, 0.46, 0.30, 0.10, 0.12, ORANGE, rs=0.02)
    label(ax, 0.51, 0.36, r"$HP$", fs=11, c=WHITE)
    arr(ax, (0.51, 0.68), (0.51, 0.74), c=BLUE, ms=8)
    arr(ax, (0.51, 0.48), (0.51, 0.42), c=ORANGE, ms=8)

    # Context (above slow)
    rbox(ax, 0.60, 0.78, 0.14, 0.12, LGRAY, ec=GRAY, rs=0.02)
    label(ax, 0.67, 0.86, "DOY · lead · clim", fs=7.5, c=GRAY)
    rbox(ax, 0.60, 0.58, 0.14, 0.14, NAVY2, rs=0.02)
    label(ax, 0.67, 0.68, "context", fs=8, c=WHITE)
    label(ax, 0.67, 0.61, r"cond, $LP_c$", fs=7.5, c=LBLUE, weight="normal")
    arr(ax, (0.67, 0.78), (0.67, 0.72), c=NAVY)

    # Slow clock
    rbox(ax, 0.78, 0.22, 0.20, 0.64, LORANGE, ec=ORANGE, lw=1.55, rs=0.03)
    label(ax, 0.88, 0.80, "Slow clock", fs=10, c=ORANGE)
    rbox(ax, 0.805, 0.56, 0.15, 0.18, ORANGE, rs=0.02)
    label(ax, 0.88, 0.68, r"$\alpha$-blend", fs=9, c=WHITE)
    label(ax, 0.88, 0.60, r"$y_{LP}$", fs=8, c=WHITE, weight="normal")
    rbox(ax, 0.805, 0.32, 0.15, 0.18, NAVY, rs=0.02)
    label(ax, 0.88, 0.44, r"$r_\theta$", fs=10, c=WHITE)
    label(ax, 0.88, 0.36, r"$HP'$", fs=8, c=LBLUE, weight="normal")

    arr(ax, (0.56, 0.80), (0.805, 0.66), c=BLUE, lw=1.05)
    arr(ax, (0.56, 0.36), (0.805, 0.40), c=ORANGE, lw=1.05)
    arr(ax, (0.74, 0.65), (0.805, 0.65), c=NAVY, lw=1.05)

    # Output (text only — no bottom ERA5 stack)
    rbox(ax, 0.78, 0.04, 0.20, 0.12, LBLUE, ec=NAVY, rs=0.02)
    label(ax, 0.88, 0.10, r"$y_{t+1}=y_{LP}+HP'$", fs=8, c=NAVY)
    arr(ax, (0.88, 0.32), (0.88, 0.16), c=NAVY, lw=1.2)


def panel_b(ax):
    """B: Slow-clock LP / HP modules (detail)."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_tag(ax, "B", "Slow-clock modules")

    # LP path
    label(ax, 0.02, 0.88, "LP path", fs=8, c=BLUE, ha="left")
    rbox(ax, 0.02, 0.62, 0.12, 0.18, BLUE, rs=0.02)
    label(ax, 0.08, 0.71, r"$LP$", fs=10, c=WHITE)
    rbox(ax, 0.18, 0.78, 0.12, 0.12, LBLUE, ec=NAVY, rs=0.02)
    label(ax, 0.24, 0.84, r"$LP_c$", fs=9, c=NAVY)
    rbox(ax, 0.18, 0.48, 0.12, 0.12, LGRAY, ec=GRAY, rs=0.02)
    label(ax, 0.24, 0.54, "cond", fs=8, c=GRAY)
    rbox(ax, 0.36, 0.58, 0.20, 0.22, ORANGE, rs=0.025)
    label(ax, 0.46, 0.72, r"$\alpha(h)$", fs=9, c=WHITE)
    label(ax, 0.46, 0.64, "blend", fs=8, c=WHITE, weight="normal")
    rbox(ax, 0.62, 0.62, 0.14, 0.18, NAVY, rs=0.02)
    label(ax, 0.69, 0.71, r"$y_{LP}$", fs=10, c=WHITE)

    arr(ax, (0.14, 0.71), (0.36, 0.70), c=NAVY)
    arr(ax, (0.24, 0.78), (0.42, 0.80), c=NAVY)
    arr(ax, (0.24, 0.60), (0.42, 0.62), c=GRAY)
    arr(ax, (0.56, 0.69), (0.62, 0.71), c=NAVY)

    label(ax, 0.80, 0.71, r"$=(1-\alpha)LP+\alpha LP_c$", fs=7.5, c=GRAY, ha="left", weight="normal")

    # HP path
    label(ax, 0.02, 0.38, "HP path", fs=8, c=ORANGE, ha="left")
    rbox(ax, 0.02, 0.10, 0.12, 0.18, ORANGE, rs=0.02)
    label(ax, 0.08, 0.19, r"$HP$", fs=10, c=WHITE)
    rbox(ax, 0.18, 0.26, 0.12, 0.12, LGRAY, ec=GRAY, rs=0.02)
    label(ax, 0.24, 0.32, "cond", fs=8, c=GRAY)

    # residual stages
    stages = ["FiLM", "1×1", "CNN", "spec.\ndamp"]
    xs = [0.36, 0.50, 0.64, 0.78]
    for i, (sx, st) in enumerate(zip(xs, stages)):
        fc = NAVY if i % 2 == 0 else NAVY2
        rbox(ax, sx, 0.10, 0.12, 0.18, fc, rs=0.02)
        label(ax, sx + 0.06, 0.19, st, fs=7.5, c=WHITE)
        if i < len(xs) - 1:
            arr(ax, (sx + 0.12, 0.19), (xs[i + 1], 0.19), c=EDGE, ms=7)

    arr(ax, (0.14, 0.19), (0.36, 0.19), c=NAVY)
    arr(ax, (0.24, 0.26), (0.42, 0.28), c=GRAY)
    label(ax, 0.92, 0.19, r"$HP'$", fs=10, c=ORANGE, ha="left")


def panel_c(ax):
    """C: training."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_tag(ax, "C", "Training")

    # legend
    ax.plot([0.62, 0.70], [0.92, 0.92], transform=ax.transAxes, color=NAVY, lw=1.3, solid_capstyle="round")
    label(ax, 0.72, 0.92, "Forward", fs=7, c=GRAY, ha="left", weight="normal")
    ax.plot([0.62, 0.70], [0.86, 0.86], transform=ax.transAxes, color=ORANGE, lw=1.3, ls="--", solid_capstyle="round")
    label(ax, 0.72, 0.86, "Loss", fs=7, c=GRAY, ha="left", weight="normal")

    rbox(ax, 0.05, 0.55, 0.22, 0.22, LBLUE, ec=NAVY, rs=0.02)
    label(ax, 0.16, 0.70, "Input $x_t$", fs=8, c=NAVY)
    label(ax, 0.16, 0.62, "+ DOY, lead, clim", fs=7, c=GRAY, weight="normal")

    rbox(ax, 0.36, 0.52, 0.28, 0.28, NAVY, rs=0.025)
    label(ax, 0.50, 0.72, "Rescene", fs=9, c=WHITE)
    label(ax, 0.50, 0.64, "Fast frozen", fs=7, c=LBLUE, weight="normal")
    label(ax, 0.50, 0.58, "Slow trainable", fs=7, c=LORANGE, weight="normal")

    rbox(ax, 0.72, 0.55, 0.22, 0.22, LORANGE, ec=ORANGE, rs=0.02)
    label(ax, 0.83, 0.70, r"Pred $y_{t+1}$", fs=8, c=ORANGE)
    label(ax, 0.83, 0.62, "6 h step", fs=7, c=GRAY, weight="normal")

    arr(ax, (0.27, 0.66), (0.36, 0.66), c=NAVY, lw=1.2)
    arr(ax, (0.64, 0.66), (0.72, 0.66), c=NAVY, lw=1.2)

    # ERA5 target globe drawn later; keep label only
    label(ax, 0.50, 0.08, r"ERA5 target  $x_{t+1}^{\mathrm{gt}}$", fs=8, c=GRAY)

    # loss arrows (dashed orange)
    arr(ax, (0.78, 0.55), (0.58, 0.28), c=ORANGE, lw=1.15, ls="--", ms=8)
    arr(ax, (0.50, 0.28), (0.50, 0.52), c=ORANGE, lw=1.0, ls="--", ms=8)


def panel_d(ax):
    """D: autoregressive inference."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_tag(ax, "D", "Inference (autoregressive rollout)")

    items = [
        (0.04, "IC\n$x_0$", LBLUE, NAVY, NAVY),
        (0.28, "Rescene", NAVY, NAVY, WHITE),
        (0.52, r"$y_{6\mathrm{h}}$", LORANGE, ORANGE, ORANGE),
        (0.72, r"$\cdots$", LGRAY, GRAY, GRAY),
    ]
    for x, lab, fc, ec, tc in items:
        rbox(ax, x, 0.48, 0.16, 0.28, fc, ec=ec, rs=0.025)
        label(ax, x + 0.08, 0.62, lab, fs=9, c=tc)

    arr(ax, (0.20, 0.62), (0.28, 0.62), c=NAVY)
    arr(ax, (0.44, 0.62), (0.52, 0.62), c=NAVY)
    arr(ax, (0.68, 0.62), (0.72, 0.62), c=NAVY)

    # feedback loop
    arr(ax, (0.60, 0.48), (0.60, 0.30), c=ORANGE, lw=1.15)
    arr(ax, (0.60, 0.30), (0.36, 0.30), c=ORANGE, lw=1.15)
    arr(ax, (0.36, 0.30), (0.36, 0.48), c=ORANGE, lw=1.15)
    label(ax, 0.48, 0.34, "feed predicted state", fs=7.5, c=ORANGE, weight="normal")
    label(ax, 0.48, 0.22, "+ DOY clim / lead $h$", fs=7.5, c=GRAY, weight="normal")

    rbox(ax, 0.78, 0.10, 0.18, 0.22, NAVY, rs=0.02)
    label(ax, 0.87, 0.24, r"$y_{T}$", fs=10, c=WHITE)
    label(ax, 0.87, 0.15, "long horizon", fs=7, c=LBLUE, weight="normal")
    arr(ax, (0.88, 0.48), (0.88, 0.32), c=NAVY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument(
        "--out",
        default=str(PSF / "fig0b_rescene_architecture.png"),
    )
    args = ap.parse_args()

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "axes.facecolor": WHITE,
        }
    )

    root = Path(args.root_dir)
    files_in = [f"2022_{i:04d}.h5" for i in (0, 40, 80, 120)]
    files_out = [f"2022_{i:04d}.h5" for i in (200, 400, 600, 800)]
    lat, lon, fields_in = load_t2m_stack(root, files_in, split="test")
    _, _, fields_out = load_t2m_stack(root, files_out, split="test")

    fig = plt.figure(figsize=(12.5, 8.2), facecolor=WHITE)

    # 2x2 layout; leave left margin for ERA5 stack in panel A
    rect_a = [0.08, 0.48, 0.55, 0.48]
    rect_c = [0.03, 0.04, 0.46, 0.40]
    ax_a = fig.add_axes(rect_a)
    ax_b = fig.add_axes([0.65, 0.48, 0.33, 0.48])
    ax_c = fig.add_axes(rect_c)
    ax_d = fig.add_axes([0.52, 0.04, 0.46, 0.40])

    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.set_facecolor(WHITE)

    panel_a(ax_a)
    panel_b(ax_b)
    panel_c(ax_c)
    panel_d(ax_d)

    # Left ERA5 stack only (no bottom stack in A)
    draw_stack_fig(
        fig,
        lon,
        lat,
        fields_in,
        (0.002, 0.68, 0.072, 0.16),
        n_show=4,
        offset=0.004,
    )
    fig.text(
        0.040,
        0.655,
        r"$x_t$ ERA5",
        ha="center",
        va="top",
        fontsize=8,
        fontweight="bold",
        color=GRAY,
    )
    fig.text(
        0.040,
        0.630,
        r"$[V{\times}120{\times}240]$",
        ha="center",
        va="top",
        fontsize=7,
        color=GRAY,
    )
    draw_stack_fig(
        fig,
        lon,
        lat,
        fields_out,
        axes_to_fig_rect(rect_c, (0.38, 0.16, 0.20, 0.22)),
        n_show=3,
        offset=0.004,
    )

    # subtle panel separators
    fig.add_artist(plt.Line2D([0.635, 0.635], [0.48, 0.96], transform=fig.transFigure, color=MGRAY, lw=0.7))
    fig.add_artist(plt.Line2D([0.03, 0.97], [0.455, 0.455], transform=fig.transFigure, color=MGRAY, lw=0.7))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=340, facecolor=WHITE, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
