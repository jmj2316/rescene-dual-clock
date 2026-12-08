#!/usr/bin/env python3
"""S2S verification of the generative ensemble vs the deterministic Rescene,
ECMWF IFS (S2S) and climatology, leads 25-45 days.

IFS and deterministic-Dual numbers are the previously computed 91-IC means; the
generative numbers come from gen_vs_s2s_acc.json (24 ICs x 8 members, same leads and
same verification). Top row: ensemble-mean RMSE vs the references. Bottom row:
CRPS — what the ensemble adds that a deterministic forecast cannot provide.

House style (npj_style): one color per system (IFS bluish green, deterministic
wrapper blue, generative ensemble vermilion and drawn on top, climatology gray),
left/bottom spines only, one frameless legend under the panels.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import PSF, S2S_JSON  # noqa
GEN = S2S_JSON
LEADS = [25, 30, 35, 40, 45]

# previously computed reference means (91 ICs)
DET = {"geopotential_500": [886, 894, 891, 902, 899],
       "temperature_850": [3.64, 3.63, 3.64, 3.66, 3.64],
       "mean_sea_level_pressure": [7.61, 7.68, 7.72, 7.79, 7.75],
       "specific_humidity_700": [1.67, 1.67, 1.66, 1.67, 1.66]}
IFS = {"geopotential_500": [1117, 1123, 1128, 1125, 1127],
       "temperature_850": [4.68, 4.71, 4.69, 4.74, 4.67],
       "mean_sea_level_pressure": [9.94, 10.0, 10.2, 10.0, 10.1],
       "specific_humidity_700": [2.21, 2.23, 2.25, 2.25, 2.24]}
LAB = {"geopotential_500": ("Z500", "m$^{2}$ s$^{-2}$"), "temperature_850": ("T850", "K"),
       "mean_sea_level_pressure": ("MSLP", "hPa"), "specific_humidity_700": ("Q700", "g kg$^{-1}$")}


def main():
    d = json.load(open(GEN))
    keys = [str(L * 24) for L in LEADS]
    npj.use()
    fig = npj.figure(npj.DOUBLE, height_mm=92)
    gs = fig.add_gridspec(2, 4, left=0.062, right=0.992, top=0.950, bottom=0.150,
                          hspace=0.42, wspace=0.42)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(2)])
    for i, (vk, (lab, unit)) in enumerate(LAB.items()):
        ens = [d["mean"][k][vk]["ens_rmse"] for k in keys]
        mem = [d["mean"][k][vk]["member_rmse"] for k in keys]
        clim = [d["mean"][k][vk]["clim_rmse"] for k in keys]
        crps = [d["mean"][k][vk]["crps"] for k in keys]

        ax = axes[0, i]
        ax.plot(LEADS, clim, "--", color=npj.CLIM, lw=0.8, label="Climatology", zorder=2)
        ax.plot(LEADS, IFS[vk], "-s", color=npj.IFS, lw=0.8, ms=2.4, label="ECMWF IFS", zorder=3)
        ax.plot(LEADS, DET[vk], "-^", color=npj.DET, lw=0.8, ms=2.6, label="Deterministic wrapper",
                zorder=3)
        ax.plot(LEADS, mem, ":o", color=npj.GEN, lw=0.8, ms=2.2, mfc="white", mew=0.6,
                label="Single generative member", zorder=4)
        ax.plot(LEADS, ens, "-o", color=npj.GEN, lw=1.4, ms=2.8, mec="white", mew=0.4,
                label="Generative ensemble mean", zorder=5)
        allv = np.concatenate([ens, mem, clim, IFS[vk], DET[vk]])
        lo, hi = float(allv.min()), float(allv.max())
        ax.set_ylim(lo - 0.25 * (hi - lo), hi + 0.15 * (hi - lo))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_ylabel(f"{lab} RMSE ({unit})")
        npj.panel(ax, "abcd"[i], lab)

        ax = axes[1, i]
        ax.plot(LEADS, crps, "-o", color=npj.GEN, lw=1.4, ms=2.8, mec="white", mew=0.4, zorder=5)
        ax.set_ylim(0, max(crps) * 1.3)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel("Forecast lead (days)")
        ax.set_ylabel(f"{lab} CRPS ({unit})")
        npj.panel(ax, "efgh"[i], f"{lab} ensemble CRPS")
        for a in axes[:, i]:
            a.set_xticks(LEADS)
            a.set_xlim(23, 47)

    # one legend for the whole figure; the CRPS row is the generative ensemble
    h, l = axes[0, 0].get_legend_handles_labels()
    order = ["Generative ensemble mean", "Single generative member", "Deterministic wrapper",
             "ECMWF IFS", "Climatology"]
    hh = [h[l.index(o)] for o in order]
    fig.legend(hh, order, loc="lower center", ncol=5, bbox_to_anchor=(0.53, 0.0),
               handlelength=2.2, columnspacing=1.6, borderaxespad=0.1)
    npj.save(fig, PSF / "gen_fig_s2s_rmse.png")
    for vk, (lab, unit) in LAB.items():
        e = d["mean"]["600"][vk]
        print(f"  {lab}@25d: gen-ens {e['ens_rmse']:.2f} | det {DET[vk][0]} | IFS {IFS[vk][0]} | clim {e['clim_rmse']:.2f}")


if __name__ == "__main__":
    main()
