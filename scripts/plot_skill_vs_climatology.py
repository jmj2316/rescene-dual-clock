#!/usr/bin/env python3
"""Skill relative to climatology: ACC and RMSE skill score (RMSESS).

At S2S/seasonal range, low RMSE is not skill — a climatology forecast attains it
by construction. This figure reports skill *relative to climatology*:
  ACC     (anomaly correlation; climatology = 0)
  RMSESS  = 1 - RMSE_model / RMSE_clim   (climatology = 0; >0 beats climatology)

Reads acc_maps/acc_vs_lead.csv (dual & raw RMSE/ACC and rmse_clim, 8-IC mean).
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
sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import PSF, RUN_DIR  # noqa

RUN = RUN_DIR
CSV = RUN / "acc_maps" / "acc_vs_lead.csv"
OUT = PSF

VARS = {                       # variable -> (label, marker); color encodes the system, not the variable
    "geopotential_500": ("Z500", "o"),
    "mean_sea_level_pressure": ("MSLP", "^"),
    "2m_temperature": ("T2m", "s"),
}

nps.use()

# ---- figure canvas, in millimeters -------------------------------------------------
FIG_W_MM, FIG_H_MM = 183.0, 84.0

# left block: 2 x 2 Robinson maps
MAP_X0, MAP_W, MAP_GX = 2.0, 44.0, 3.0
MAP_ASPECT = 0.5072                      # Robinson global height / width
MAP_H = MAP_W * MAP_ASPECT
MAP_Y0, MAP_GY = 5.0, 9.5                # top of first row, row pitch gap
CBAR = (14.0, 66.5, 67.0, 2.0)           # x, y, w, h
# right block: e (by scale) over f (ACC)
RX, RW = 108.0, 72.0
PE = (RX, 5.0, RW, 25.0)
PF = (RX, 41.0, RW, 37.0)


def ax_mm(fig, x, y, w, h, **kw):
    """Axes placed in millimeters, y measured downward from the top edge."""
    return fig.add_axes([x / FIG_W_MM, 1.0 - (y + h) / FIG_H_MM,
                         w / FIG_W_MM, h / FIG_H_MM], **kw)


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


def field_block(fig):
    """Panels a–d: the day-30 anomaly fields; panel e: their amplitude by scale."""
    f = np.load(OUT / "fig2_day30_fields.npz", allow_pickle=True)
    lat, lon = f["lat"], f["lon"]
    w = np.cos(np.deg2rad(lat))[:, None]; w = w / w.mean()
    truth = f["a_truth"]
    items = [("ERA5", truth), ("Deterministic wrapper", f["a_det"]),
             ("Generative member", f["a_mem"][0]), ("Ensemble mean", f["a_ens"])]
    lev = nps.levels(-18.0, 18.0, 12)
    for i, (nm, a) in enumerate(items):
        x = MAP_X0 + (i % 2) * (MAP_W + MAP_GX)
        y = MAP_Y0 + (i // 2) * (MAP_H + MAP_GY)
        ax = ax_mm(fig, x, y, MAP_W, MAP_H, projection=ccrs.Robinson(central_longitude=180))
        m = nps.mapf(ax, lon, lat, a, lev, cmap=nps.CMAP_DIV)
        pct = 100 * np.sqrt((a ** 2 * w).mean()) / np.sqrt((truth ** 2 * w).mean())
        nps.panel(ax, chr(97 + i), nm, dx=0.0, dy=1.05)
        ax.text(0.5, -0.06, "Amplitude 100%" if i == 0 else f"Amplitude {pct:.0f}% of ERA5",
                transform=ax.transAxes, ha="center", va="top", fontsize=nps.FS_SMALL, color="0.3")

    cx, cy, cw, ch = CBAR
    cax = ax_mm(fig, cx, cy, cw, ch)
    cb = fig.colorbar(m, cax=cax, orientation="horizontal", ticks=np.arange(-18, 19, 6))
    cb.set_label("Z500 anomaly at day 30 (dam)", fontsize=nps.FS_BODY, labelpad=1.5)
    cb.ax.tick_params(labelsize=nps.FS_TICK, length=1.5, width=0.4, pad=1.0)
    cb.outline.set_linewidth(0.4)

    # ---- panel e: scale-by-scale amplitude, the quantitative version of the maps
    ax = ax_mm(fig, *PE)
    names = ["k 1–7\nplanetary", "k 8–19\nsynoptic", "k ≥ 20\nsmall"]
    x = np.arange(3)
    T95 = 2.571     # two-sided 95 % Student t for 6 initial conditions (5 d.o.f.)
    ax.axhline(100, color=nps.ERA, ls="--", lw=0.6)
    ax.text(2.42, 103, "ERA5", fontsize=nps.FS_SMALL, color=nps.ERA, ha="right", va="bottom")
    for j, (nm, key, c) in enumerate([("Deterministic wrapper", "bnd_det", nps.DET),
                                      ("Generative member", "bnd_mem", nps.GEN)]):
        A = np.asarray(f[key], float)                       # (n_ic, 3 bands), % of ERA5
        m_ = A.mean(0); ci = T95 * A.std(0, ddof=1) / np.sqrt(A.shape[0])
        xx = x + (j - 0.5) * 0.22
        ax.plot(xx, m_, "-", color=c, lw=0.6, alpha=0.6, zorder=2)
        nps.dotci(ax, xx, m_, m_ - ci, m_ + ci, color=c, ms=3.6, label=nm)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("Amplitude (% of ERA5)")
    ax.set_ylim(0, 210); ax.set_xlim(-0.5, 2.5)
    nps.panel(ax, "e", "Anomaly amplitude by scale, day 30", dx=-0.13, dy=1.04)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=0.8)


def _sys_legend(ax, loc, anchor):
    h = [mlines.Line2D([], [], color=nps.DET, lw=1.2), mlines.Line2D([], [], color=nps.RAW, lw=0.9, ls="--")]
    return ax.legend(h, ["Deterministic wrapper", "Raw trunk"], loc=loc, bbox_to_anchor=anchor, handlelength=1.6)


def _var_legend(ax, loc, anchor, ncol=3):
    h = [mlines.Line2D([], [], color="0.3", lw=0, marker=mk, ms=3.0) for _, mk in VARS.values()]
    return ax.legend(h, [lab for lab, _ in VARS.values()], loc=loc, bbox_to_anchor=anchor, ncol=ncol,
                     handlelength=0.8, columnspacing=0.8)


def main():
    d = load()
    fig = plt.figure(figsize=(FIG_W_MM * nps.MM, FIG_H_MM * nps.MM))
    field_block(fig)
    axA = ax_mm(fig, *PF)

    figB = nps.figure(nps.ONE_HALF, height_mm=72.0)
    axB = figB.add_axes([0.135, 0.115, 0.845, 0.845])

    # ---- panel f: ACC ----
    axA.axhline(0, color="0.6", lw=0.5)
    for v, (lab, mk) in VARS.items():
        L = d[v]["lead"]
        axA.plot(L, d[v]["acc_raw"], "--", marker=mk, mfc="white", color=nps.RAW, lw=0.8, ms=2.6, zorder=3)
        axA.plot(L, d[v]["acc_dual"], "-", marker=mk, color=nps.DET, lw=1.1, ms=2.8, zorder=4)
    axA.set_xscale("log")
    axA.set_xticks([1, 3, 7, 14, 30, 60, 90]); axA.set_xticklabels([1, 3, 7, 14, 30, 60, 90])
    axA.minorticks_off()
    axA.set_xlabel("Forecast lead (days)")
    axA.set_ylabel("Anomaly correlation")
    axA.set_ylim(-0.15, 1.05)
    nps.panel(axA, "f", "Anomaly correlation (8 initial conditions)", dx=-0.13, dy=1.04)
    axA.add_artist(_sys_legend(axA, "upper right", (1.0, 1.02)))
    _var_legend(axA, "upper right", (1.0, 0.80))
    axA.text(32, 0.47, "T2m: seasonal cycle", fontsize=nps.FS_SMALL, color="0.35", ha="center", va="bottom")

    # ---- Supplementary figure: RMSESS ----
    floor = -1.6
    axB.axhline(0, color="0.6", lw=0.5)
    for v, (lab, mk) in VARS.items():
        L = d[v]["lead"]
        rr = np.clip(d[v]["rmsess_raw"], floor, 1)
        axB.plot(L, rr, "--", marker=mk, mfc="white", color=nps.RAW, lw=0.8, ms=2.6, zorder=3)
        off = d[v]["rmsess_raw"] < floor
        if off.any():
            axB.plot(L[off], np.full(off.sum(), floor), "v", color=nps.RAW, ms=2.6, clip_on=False)
        axB.plot(L, d[v]["rmsess_dual"], "-", marker=mk, color=nps.DET, lw=1.1, ms=2.8, zorder=4)
    axB.set_xscale("log")
    axB.set_xticks([1, 3, 7, 14, 30, 60, 90]); axB.set_xticklabels([1, 3, 7, 14, 30, 60, 90])
    axB.minorticks_off()
    axB.set_xlabel("Forecast lead (days)")
    axB.set_ylabel("RMSE skill score (1 − RMSE/RMSE$_{\\mathrm{clim}}$)")
    axB.set_ylim(floor, 1.05)
    axB.add_artist(_sys_legend(axB, "lower left", (0.0, 0.08)))
    _var_legend(axB, "lower left", (0.0, 0.0))
    axB.text(1.0, -0.06, "Climatology", fontsize=nps.FS_SMALL, color="0.45", ha="left", va="top")

    nps.save(fig, OUT / "skill_vs_climatology.png")
    nps.save(figB, OUT / "rmsess_vs_climatology.png")


if __name__ == "__main__":
    main()
