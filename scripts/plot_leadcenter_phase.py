#!/usr/bin/env python3
"""ACC-recovery vs long-run-stability as a function of the climatology-blend
center (lead_center), swept at inference (no retraining).

The trained slow clock relaxes to climatology with a blend whose 50% point sits
at ~3.7 days (lead_center 4.5) — which crushes the trunk's day-3..14 anomaly
skill. Here we delay that blend (larger lead_center) and measure, per setting:
  * ACC(lead) for Z500 / T2m / MSLP  (does anomaly skill come back?)
  * RMSE(lead) to day 90              (does the free run stay stable?)

Reads leadcenter_sweep/lc*/acc_vs_lead.csv.

House style (npj_style): the blend-center variants of the deterministic wrapper
are one blue ramp (light = earliest blend, dark = latest), the raw trunk is sky
blue and dashed, climatology gray and dotted; one legend under the panels.
"""
from __future__ import annotations
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj
sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import PSF, RUN_DIR  # noqa

RUN = RUN_DIR
SWEEP = PSF / "leadcenter_sweep"
OUT = PSF

LC_VALUES = [4.5, 6.0, 6.5, 7.0, 8.0]
# one hue (the deterministic wrapper's blue), light -> dark as the blend is delayed
_RAMP = LinearSegmentedColormap.from_list("det_ramp", [(0.0, "#9EB7D3"), (0.5, npj.DET),
                                                      (1.0, "#0B2B4C")])
LC_COLORS = [_RAMP(x) for x in (0.0, 0.28, 0.5, 0.74, 1.0)]
VARS = {"geopotential_500": "Z500", "2m_temperature": "T2m", "mean_sea_level_pressure": "MSLP"}
UNITS = {"geopotential_500": "m$^{2}$ s$^{-2}$", "2m_temperature": "K",
         "mean_sea_level_pressure": "Pa"}
RMSE_TICKS = {"geopotential_500": [400, 600, 1000, 1400], "2m_temperature": [2, 3, 4],
              "mean_sea_level_pressure": [300, 500, 700, 1000]}
LEAD_TICKS = [1, 3, 7, 14, 30, 60, 90]


def load(lc):
    f = SWEEP / f"lc{lc}" / "acc_vs_lead.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f)))
    out = {}
    for v in VARS:
        r = [x for x in rows if x["variable"] == v]
        r.sort(key=lambda x: float(x["lead_days"]))
        out[v] = {
            "lead": np.array([float(x["lead_days"]) for x in r]),
            "acc_dual": np.array([float(x["acc_dual"]) for x in r]),
            "rmse_dual": np.array([float(x["rmse_dual"]) for x in r]),
            "rmse_clim": np.array([float(x["rmse_clim"]) for x in r]),
            "acc_raw": np.array([float(x["acc_raw"]) for x in r]),
        }
    return out


def main():
    data = {lc: load(lc) for lc in LC_VALUES}
    data = {lc: d for lc, d in data.items() if d is not None}
    if not data:
        raise SystemExit("no sweep CSVs found yet")
    lcs = list(data.keys())

    npj.use()
    fig = npj.figure(npj.DOUBLE, height_mm=100)
    gs = fig.add_gridspec(2, 3, left=0.068, right=0.992, top=0.950, bottom=0.150,
                          hspace=0.40, wspace=0.30)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)])
    lc_handles = []
    for j, (v, lab) in enumerate(VARS.items()):
        axU = axes[0, j]  # ACC
        axL = axes[1, j]  # RMSE / stability
        any_d = data[lcs[0]][v]
        axU.axhline(0, color="0.75", lw=0.5, zorder=1)
        h_clim, = axL.plot(any_d["lead"], any_d["rmse_clim"], ":", color=npj.CLIM, lw=1.0,
                           label="Climatology", zorder=2)
        # raw-trunk ACC (upper bound before any blend), same for all lc
        h_raw, = axU.plot(any_d["lead"], any_d["acc_raw"], "--", color=npj.RAW, lw=1.0,
                          label="Raw trunk (no blend)", zorder=2)
        hs = []
        for lc in lcs:
            c = LC_COLORS[LC_VALUES.index(lc)]
            d = data[lc][v]
            blend50 = np.expm1(lc) / 24.0  # days
            lbl = f"{lc} ({blend50:.0f} d" + (", trained)" if lc == LC_VALUES[0] else ")")
            lw = 1.3 if lc == LC_VALUES[0] else 0.9
            kw = dict(color=c, lw=lw, ms=2.4, mec="white", mew=0.3, label=lbl,
                      zorder=5 if lc == LC_VALUES[0] else 4)
            h, = axU.plot(d["lead"], d["acc_dual"], "-o", **kw)
            axL.plot(d["lead"], np.clip(d["rmse_dual"], None, any_d["rmse_clim"].max() * 6),
                     "-o", **kw)
            hs.append(h)
        if j == 0:
            lc_handles = hs
        for ax in (axU, axL):
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(LEAD_TICKS))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlim(0.85, 105)
        axU.set_ylim(-0.15, 1.0)
        npj.panel(axU, "abc"[j], f"{lab} anomaly skill")
        axL.set_yscale("log")
        axL.yaxis.set_major_locator(FixedLocator(RMSE_TICKS[v]))
        axL.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        axL.yaxis.set_minor_locator(NullLocator())
        npj.panel(axL, "def"[j], f"{lab} stability")
        axL.set_xlabel("Forecast lead (days)")
        axU.set_ylabel(f"{lab} ACC")
        axL.set_ylabel(f"{lab} RMSE ({UNITS[v]})")

    # one legend under the panels: the five blend centers, then the two references
    leg = fig.legend(lc_handles + [h_raw, h_clim],
                     [h.get_label() for h in lc_handles] + ["Raw trunk (no blend)", "Climatology"],
                     loc="lower center", ncol=7, bbox_to_anchor=(0.56, 0.0),
                     handlelength=2.0, columnspacing=1.3, borderaxespad=0.1)
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
    fig.text(bb.x0 - 0.004, (bb.y0 + bb.y1) / 2, "Blend center (50 % point):",
             ha="right", va="center", fontsize=npj.FS_TICK)
    npj.save(fig, OUT / "leadcenter_phase_diagram.png")

    # console summary: ACC@7d and stability (rmse_dual@90d / clim@90d)
    print("\nlc   | Z500 ACC@7d | T2m ACC@7d | Z500 RMSE@90d / clim | stable?", flush=True)
    for lc in lcs:
        z = data[lc]["geopotential_500"]; t = data[lc]["2m_temperature"]
        i7 = int(np.argmin(np.abs(z["lead"] - 7))); i90 = int(np.argmin(np.abs(z["lead"] - 90)))
        ratio = z["rmse_dual"][i90] / z["rmse_clim"][i90]
        print(f"{lc:<4} | {z['acc_dual'][i7]:+.2f}       | {t['acc_dual'][i7]:+.2f}      | "
              f"{z['rmse_dual'][i90]:.0f} / {z['rmse_clim'][i90]:.0f} ({ratio:.1f}x) | "
              f"{'YES' if ratio < 1.5 else 'NO (blows up)'}", flush=True)


if __name__ == "__main__":
    main()
