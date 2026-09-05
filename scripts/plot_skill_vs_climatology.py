#!/usr/bin/env python3
"""Honest skill relative to climatology: ACC and RMSE skill score (RMSESS).

At S2S/seasonal range, low RMSE is not skill — a climatology forecast attains it
by construction. This figure reports skill *relative to climatology*:
  ACC     (anomaly correlation; climatology = 0)
  RMSESS  = 1 - RMSE_model / RMSE_clim   (climatology = 0; >0 beats climatology)

Reads acc_maps/acc_vs_lead.csv (the `*_dual` = Rescene and `*_raw` RMSE/ACC columns plus rmse_clim, 8-IC mean).
Message: Rescene sits ~at climatology in RMSE (RMSESS ~ 0, slightly negative
for Z500/MSLP); its only sustained positive anomaly skill is 2 m temperature
(ACC ~ 0.37) from the seasonal cycle. The raw trunk collapses far below
climatology.

Drawn at true final size (Nature Portfolio 180 mm double column) — see
scripts/npj_style.py.
"""
from __future__ import annotations
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import cartopy.crs as ccrs

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as nps
from paths import RUN_DIR, PSF

CSV = RUN_DIR / "acc_maps" / "acc_vs_lead.csv"
OUT = PSF

VARS = {
    "2m_temperature": ("T2m", "#1b7837"),
    "geopotential_500": ("Z500", "#2166ac"),
    "mean_sea_level_pressure": ("MSLP", "#762a83"),
}

nps.use()

# ---- figure canvas, in millimetres -------------------------------------------------
FIG_W_MM, FIG_H_MM = 180.0, 86.0

# left block: 2 x 2 Robinson maps
MAP_X0, MAP_W, MAP_GX = 3.0, 43.0, 3.0
MAP_ASPECT = 0.5072                      # Robinson global height / width
MAP_H = MAP_W * MAP_ASPECT
MAP_Y0, MAP_GY = 5.0, 9.2                # top of first row, row pitch gap
CBAR = (17.0, 67.0, 60.0, 2.4)           # x, y, w, h
# right block: e (by scale) over f (ACC)
RX, RW = 104.0, 72.0
PE = (RX, 5.0, RW, 24.0)
PF = (RX, 40.0, RW, 39.0)


def ax_mm(fig, x, y, w, h, **kw):
    """Axes placed in millimetres, y measured downward from the top edge."""
    return fig.add_axes([x / FIG_W_MM, 1.0 - (y + h) / FIG_H_MM,
                         w / FIG_W_MM, h / FIG_H_MM], **kw)


def plabel(ax, letter, title, *, dy=1.04, gap_mm=2.6, ax_w_mm=1.0):
    """nps.panel, but with the letter/title gap set in millimetres so it stays
    readable on narrow axes (the helper's default gap is a width fraction)."""
    nps.panel(ax, letter, dx=0.0, dy=dy)
    ax.text(gap_mm / ax_w_mm, dy, title, transform=ax.transAxes,
            fontsize=nps.FS_TITLE, va="bottom", ha="left", color="0.15")


def load():
    rows = list(csv.DictReader(open(CSV)))
    data = {}
    for v in VARS:
        r = [x for x in rows if x["variable"] == v]
        r.sort(key=lambda x: float(x["lead_days"]))
        lead = np.array([float(x["lead_days"]) for x in r])
        data[v] = {
            "lead": lead,
            "acc_dual": np.array([float(x["acc_dual"]) for x in r]),
            "acc_raw": np.array([float(x["acc_raw"]) for x in r]),
            "rmsess_dual": np.array([1 - float(x["rmse_dual"]) / float(x["rmse_clim"]) for x in r]),
            "rmsess_raw": np.array([1 - float(x["rmse_raw"]) / float(x["rmse_clim"]) for x in r]),
        }
    return data


def _band(a, w, lo, hi):
    """r.m.s. of the part of an anomaly field inside a total-wavenumber band."""
    f = a * np.sqrt(w)
    F = np.fft.rfft2(f, norm="ortho")
    H, W2 = f.shape
    ky = np.fft.fftfreq(H)[:, None] * H
    kx = np.fft.rfftfreq(W2)[None, :] * W2
    k = np.sqrt(ky ** 2 + kx ** 2)
    return float(np.sqrt((np.abs(F) ** 2 * ((k >= lo) & (k <= hi))).sum()))


def field_block(fig):
    """Panels a–d: the day-30 anomaly fields the ACC curves are computed from,
    plus panel e, the scale-by-scale amplitude of the same fields."""
    f = np.load(OUT / "fig2_day30_fields.npz", allow_pickle=True)
    lat, lon = f["lat"], f["lon"]
    w = np.cos(np.deg2rad(lat))[:, None]; w = w / w.mean()
    truth = f["a_truth"]
    items = [("ERA5", truth), ("Rescene, det.", f["a_det"]),
             ("generative member", f["a_mem"][0]), ("generative ens-mean", f["a_ens"])]
    lo = np.concatenate([lon, [360.0]])
    vmax = 18.0
    for i, (nm, a) in enumerate(items):
        x = MAP_X0 + (i % 2) * (MAP_W + MAP_GX)
        y = MAP_Y0 + (i // 2) * (MAP_H + MAP_GY)
        ax = ax_mm(fig, x, y, MAP_W, MAP_H,
                   projection=ccrs.Robinson(central_longitude=180))
        ac = np.concatenate([a, a[:, :1]], axis=1)          # close the 0/360 seam
        m = ax.pcolormesh(lo, lat, ac, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                          transform=ccrs.PlateCarree(), shading="auto", rasterized=True)
        ax.coastlines(linewidth=0.25, color="0.25"); ax.set_global()
        pct = 100 * np.sqrt((a ** 2 * w).mean()) / np.sqrt((truth ** 2 * w).mean())
        plabel(ax, chr(97 + i), nm, dy=1.06, ax_w_mm=MAP_W)
        ax.text(0.5, -0.16, ("amplitude 100 % (reference)" if i == 0
                             else f"amplitude {pct:.0f} % of ERA5"),
                transform=ax.transAxes, ha="center", va="top", fontsize=nps.FS_SMALL,
                color="0.25" if i == 0 else ("#b2182b" if pct < 80 else "#1b7837"))

    cx, cy, cw, ch = CBAR
    cax = ax_mm(fig, cx, cy, cw, ch)
    cb = fig.colorbar(m, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("Z500 anomaly at day 30 (dam; vs WeatherBench-2 1990–2017 climatology)",
                 fontsize=nps.FS_SMALL, labelpad=2)
    cb.ax.tick_params(labelsize=nps.FS_SMALL - 0.5, length=1.8, width=0.4, pad=1.5)
    cb.outline.set_linewidth(0.4)

    # ---- panel e: scale-by-scale amplitude, the quantitative version of the maps
    ax = ax_mm(fig, *PE)
    bands = [(1, 7, "k 1–7\nplanetary"), (8, 19, "k 8–19\nsynoptic"), (20, 60, "k ≥ 20\nsmall")]
    x = np.arange(3); wd = 0.38
    for j, (nm, a, c) in enumerate([("deterministic", f["a_det"], "#b2182b"),
                                    ("generative member", f["a_mem"][0], "#2166ac")]):
        v = [100 * _band(a, w, lo_, hi_) / _band(truth, w, lo_, hi_) for lo_, hi_, _ in bands]
        ax.bar(x + j * wd, v, width=wd, color=c, label=nm)
    ax.axhline(100, color="k", ls=":", lw=0.8)
    ax.text(2.68, 106, "ERA5", fontsize=nps.FS_SMALL, color="0.3", ha="right")
    ax.set_xticks(x + wd / 2); ax.set_xticklabels([n for *_, n in bands])
    ax.set_ylabel("amplitude (% of ERA5)")
    ax.set_ylim(0, 195); ax.set_xlim(-0.45, 2.85)
    ax.tick_params(length=1.8, pad=1.5)
    nps.panel(ax, "e", "amplitude by scale", dx=-0.10, dy=1.04)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.02), handlelength=1.1)
    nps.despine(ax)


def main():
    d = load()
    fig = plt.figure(figsize=(FIG_W_MM * nps.MM, FIG_H_MM * nps.MM))
    field_block(fig)
    axA = ax_mm(fig, *PF)

    figB = nps.figure(nps.ONE_HALF, height_mm=72.0)
    axB = figB.add_axes([0.135, 0.115, 0.845, 0.845])

    # ---- Panel f: ACC ----
    axA.axhline(0, color="0.5", lw=0.7, ls=":")
    for v, (lab, c) in VARS.items():
        L = d[v]["lead"]
        axA.plot(L, d[v]["acc_dual"], "-o", color=c, lw=1.2, ms=2.6, label=lab, zorder=4)
        axA.plot(L, d[v]["acc_raw"], "--", color=c, lw=0.8, alpha=0.6, zorder=3)
    axA.set_xscale("log")
    axA.set_xticks([1, 3, 7, 14, 30, 60, 90]); axA.set_xticklabels([1, 3, 7, 14, 30, 60, 90])
    axA.set_xlabel("forecast lead (days)", labelpad=2)
    axA.set_ylabel("anomaly correlation (ACC)", labelpad=2)
    axA.set_ylim(-0.15, 1.05)
    axA.tick_params(length=1.8, pad=1.5)
    nps.panel(axA, "f", "anomaly skill vs climatology (8-IC mean)", dx=-0.10, dy=1.04)
    style_h = [mlines.Line2D([], [], color="0.35", lw=1.2, marker="o", ms=2.6),
               mlines.Line2D([], [], color="0.35", lw=0.8, ls="--", alpha=0.7)]
    leg1 = axA.legend(loc="upper right", bbox_to_anchor=(1.01, 1.03), ncol=3,
                      columnspacing=0.8, handlelength=1.2)
    axA.add_artist(leg1)
    axA.legend(style_h, ["Rescene", "raw trunk"], loc="upper right",
               bbox_to_anchor=(1.01, 0.84), handlelength=1.4)
    axA.annotate("only T2m keeps\nreal anomaly skill\n(seasonal signal)",
                 xy=(30, 0.355), xytext=(3.0, 0.185), va="center",
                 fontsize=nps.FS_SMALL, color="#1b7837", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#1b7837", lw=0.7,
                                 shrinkA=2, shrinkB=2))
    nps.despine(axA)

    # ---- Supplementary figure: RMSESS ----
    floor = -1.6
    axB.axhline(0, color="0.5", lw=0.7, ls=":")
    axB.axhspan(floor, 0, color="#f2dede", alpha=0.35, zorder=0)
    for v, (lab, c) in VARS.items():
        L = d[v]["lead"]
        axB.plot(L, d[v]["rmsess_dual"], "-o", color=c, lw=1.2, ms=2.6, label=lab, zorder=4)
        rr = np.clip(d[v]["rmsess_raw"], floor, 1)
        axB.plot(L, rr, "--", color=c, lw=0.8, alpha=0.6, zorder=3)
        off = d[v]["rmsess_raw"] < floor
        if off.any():
            axB.plot(L[off], np.full(off.sum(), floor), "v", color=c, ms=2.6, clip_on=False)
    axB.set_xscale("log")
    axB.set_xticks([1, 3, 7, 14, 30, 60, 90]); axB.set_xticklabels([1, 3, 7, 14, 30, 60, 90])
    axB.set_xlabel("forecast lead (days)", labelpad=2)
    axB.set_ylabel("RMSE skill score  (1 − RMSE/RMSE$_{clim}$)", labelpad=2)
    axB.set_ylim(floor, 0.55)
    axB.tick_params(length=1.8, pad=1.5)
    nps.panel(axB, "a", "RMSE skill score vs climatology (8-IC mean)", dx=-0.115, dy=1.015)
    legB = axB.legend(loc="lower left", bbox_to_anchor=(0.0, 0.005), ncol=3,
                      columnspacing=0.8, handlelength=1.2)
    axB.add_artist(legB)
    axB.legend(style_h, ["Rescene", "raw trunk"], loc="lower left",
               bbox_to_anchor=(0.0, 0.055), ncol=2, columnspacing=0.8,
               handlelength=1.4)
    axB.annotate("Rescene ≈ climatology (RMSESS ≈ 0);\nraw trunk collapses ↓",
                 xy=(3.0, -0.10), xytext=(1.25, -0.52), va="center",
                 fontsize=nps.FS_SMALL, color="0.25", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="0.4", lw=0.7,
                                 shrinkA=2, shrinkB=2))
    nps.despine(axB)

    nps.save(fig, OUT / "skill_vs_climatology.png")
    nps.save(figB, OUT / "rmsess_vs_climatology.png")


if __name__ == "__main__":
    main()
