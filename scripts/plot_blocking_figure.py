#!/usr/bin/env python3
"""Blocking frequency of the 10-year generative free run vs ERA5 (and the
deterministic run as the pre-generative reference).

Atmospheric blocking is a demanding test: it requires persistent, large-amplitude
quasi-stationary ridges — exactly the behaviour a climatology-anchored emulator
destroys. Tibaldi-Molteni style 2-D index: at each longitude, a day is blocked if
the Z500 meridional gradient south of 60N is positive (GHGS>0) and the gradient
north of it is strongly negative (GHGN < -1 dam/deg), averaged over +/-5 deg
latitude shifts.

Drawn at true final journal size (npj_style): 180 mm double column, 6-7 pt type,
bold lower-case panel letters; 600 dpi PNG plus a vector PDF.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj
from paths import PSF

G = 9.80665
GEN_C, ERA_C, DET_C = "#2166ac", "#111111", "#4d9221"
npj.use()
SECTORS = {"Atlantic\n60°W–30°E": (-60, 30), "Europe\n0–60°E": (0, 60),
           "Pacific\n150°E–120°W": (150, 240)}


def label(ax, letter, title="", *, dx=-0.05, dy=1.02, gap_mm=2.8):
    """Bold panel letter with an optional short title a fixed gap to its right.

    npj_style.panel uses a fixed offset in axes fractions, which collides with the
    letter on narrow panels; this keeps the gap constant in millimetres.
    """
    npj.panel(ax, letter, dx=dx, dy=dy)
    if title:
        w_in = ax.get_position().width * ax.figure.get_size_inches()[0]
        ax.text(dx + (gap_mm * npj.MM) / w_in, dy, title, transform=ax.transAxes,
                fontsize=npj.FS_TITLE, va="bottom", ha="left", color="0.15")


def blocking(z, lat, lon, thresh=-1.0):
    """Fraction of days blocked at each longitude, and the daily blocked-longitude count."""
    out = np.zeros(lon.size); daily = np.zeros(z.shape[0])
    for d0 in (-5.0, 0.0, 5.0):
        js = np.argmin(np.abs(lat - (40.0 + d0)))
        j0 = np.argmin(np.abs(lat - (60.0 + d0)))
        jn = np.argmin(np.abs(lat - (80.0 + d0)))
        ghgs = (z[:, j0, :] - z[:, js, :]) / (lat[j0] - lat[js])
        ghgn = (z[:, jn, :] - z[:, j0, :]) / (lat[jn] - lat[j0])
        blk = (ghgs > 0) & (ghgn < thresh)
        out += blk.mean(0); daily += blk.any(1).astype(float)
    return out / 3.0, daily / 3.0


def sector_mean(freq, lon, lo, hi):
    l = lon % 360; lo %= 360; hi %= 360
    m = (l >= lo) & (l <= hi) if lo <= hi else ((l >= lo) | (l <= hi))
    return float(freq[m].mean())


def draw(lon, eb, gb, db):
    fig = npj.figure(npj.DOUBLE, height_mm=65)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 1.15, 1.00], wspace=0.30,
                          left=0.055, right=0.99, top=0.90, bottom=0.20)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(lon, 100 * eb, color=ERA_C, lw=1.0, label="ERA5 (10 y)")
    ax.plot(lon, 100 * gb, color=GEN_C, lw=1.0, label="generative (10 y)")
    if db is not None:
        ax.plot(lon, 100 * db, color=DET_C, lw=0.8, ls="--", label="deterministic (10 y)")
    ax.set_xlabel("longitude (°E)", labelpad=1.5)
    ax.set_ylabel("blocked days (%)", labelpad=2)
    ax.set_xlim(0, 360); ax.set_xticks(np.arange(0, 361, 60))
    # headroom so the sector labels and the legend clear the ERA5 peak
    ymax = 100 * max(eb.max(), gb.max())
    ax.set_ylim(-0.35, ymax * 1.45)
    label(ax, "a", "blocking frequency", dx=-0.055, dy=1.03)
    # legend sits below the sector labels and above the right-hand data
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93), borderaxespad=0.0,
              handlelength=1.4, labelspacing=0.3)
    for lo, hi, nm, xt, ha in [(0, 60, "Euro-Atlantic", 4, "left"),
                               (150, 240, "Pacific", 195, "center")]:
        ax.axvspan(lo, hi, color="0.9", lw=0, zorder=0)
        ax.text(xt, ymax * 1.44, nm, ha=ha, va="top",
                fontsize=npj.FS_SMALL, color="0.45")

    ax2 = fig.add_subplot(gs[0, 1])
    names = list(SECTORS); x = np.arange(len(names)); wd = 0.26
    for i, (arr, lab, col) in enumerate([(eb, "ERA5", ERA_C), (gb, "generative", GEN_C)] +
                                        ([(db, "determ.", DET_C)] if db is not None else [])):
        vals = [100 * sector_mean(arr, lon, *SECTORS[n]) for n in names]
        ax2.bar(x + i * wd, vals, width=wd, color=col, lw=0, label=lab)
    ax2.set_xticks(x + wd); ax2.set_xticklabels(names, fontsize=npj.FS_SMALL - 0.5)
    ax2.set_xlim(-0.45, len(names) - 1 + 2 * wd + 0.45)
    ax2.set_ylabel("blocked days (%)", labelpad=2)
    ax2.set_ylim(0, max(100 * sector_mean(eb, lon, *SECTORS[n]) for n in names) * 1.42)
    label(ax2, "b", "by sector", dx=-0.155, dy=1.03)
    ax2.legend(loc="upper right", borderaxespad=0.0, handlelength=1.0,
               handletextpad=0.4, labelspacing=0.25)

    ax3 = fig.add_subplot(gs[0, 2])
    r = np.corrcoef(gb, eb)[0, 1]
    amp = gb.mean() / eb.mean()
    ax3.scatter(100 * eb, 100 * gb, s=2.0, color=GEN_C, alpha=0.65, linewidths=0)
    hi = max(100 * eb.max(), 100 * gb.max()) * 1.08
    ax3.plot([0, hi], [0, hi], "k--", lw=0.7)
    ax3.set_xlim(0, hi); ax3.set_ylim(0, hi); ax3.set_aspect("equal")
    ax3.set_xlabel("ERA5 (%)", labelpad=1.5); ax3.set_ylabel("generative (%)", labelpad=2)
    label(ax3, "c", "per longitude", dx=-0.26, dy=1.03)
    # upper-left is empty (all points sit below the 1:1 line) -> no scatter is hidden
    ax3.text(0.05, 0.95, f"pattern r = {r:.2f}\nfrequency = {amp*100:.0f}%",
             transform=ax3.transAxes, ha="left", va="top", fontsize=npj.FS_SMALL,
             fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", lw=0.4))
    for a in (ax, ax2, ax3):
        a.tick_params(pad=1.5)
    npj.despine(ax, ax2, ax3)
    npj.save(fig, PSF / "gen_fig_blocking.png")

    print(f"  ERA5 mean {100*eb.mean():.2f}% | generative {100*gb.mean():.2f}% "
          f"({amp*100:.0f}%) | pattern r={r:.2f}")
    if db is not None:
        print(f"  deterministic {100*db.mean():.2f}% ({db.mean()/eb.mean()*100:.0f}%), "
              f"r={np.corrcoef(db, eb)[0,1]:.2f}")
    for n in names:
        print(f"  {n.splitlines()[0]:10s}: ERA5 {100*sector_mean(eb,lon,*SECTORS[n]):5.2f}%  "
              f"gen {100*sector_mean(gb,lon,*SECTORS[n]):5.2f}%")


def main():
    gd = np.load(PSF / "gen_climate_cache_10y.npz", allow_pickle=True)
    lat = gd["lat"]; lon = gd["lon"]
    gz = gd["gen_z"].astype(np.float64) / (10 * G)
    ed = np.load(PSF / "nam_sam_eof_cache_v2_10y.npz", allow_pickle=True)
    ez = ed["era_z"].astype(np.float64)
    dz = ed["dual_z"].astype(np.float64) if "dual_z" in ed.files else None

    gb, gday = blocking(gz, lat, lon)
    eb, eday = blocking(ez, lat, lon)
    db = blocking(dz, lat, lon)[0] if dz is not None else None
    draw(lon, eb, gb, db)


if __name__ == "__main__":
    main()
