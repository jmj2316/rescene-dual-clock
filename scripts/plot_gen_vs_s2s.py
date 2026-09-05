#!/usr/bin/env python3
"""S2S verification of the generative ensemble vs the deterministic Rescene,
ECMWF IFS (S2S) and climatology, leads 25-45 days.

IFS and deterministic-Rescene numbers are the previously computed 91-IC means; the
generative numbers come from the S2S verification table written by
scripts/compare_generative_vs_s2s.py (24 ICs x 8 members, same leads and same
verification; one canonical file at scripts/paths.py:S2S_JSON, by default
$PSF/gen_vs_s2s_acc.json). Top row: ensemble-mean RMSE vs the references. Bottom row:
CRPS — what the ensemble adds that a deterministic forecast cannot provide.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj
from paths import PSF, S2S_JSON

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
LAB = {"geopotential_500": ("Z500", "m² s⁻²"), "temperature_850": ("T850", "K"),
       "mean_sea_level_pressure": ("MSLP", "hPa"), "specific_humidity_700": ("Q700", "g kg⁻¹")}
C_GEN, C_DET, C_IFS, C_CLIM, C_MEM = "#2166ac", "#4d9221", "#b2182b", "#777777", "#8c6bb1"

def main():
    d = json.load(open(GEN))
    keys = [str(L * 24) for L in LEADS]
    npj.use()
    fig = npj.figure(npj.DOUBLE, height_mm=108)
    axes = fig.subplots(2, 4)
    for i, (vk, (lab, unit)) in enumerate(LAB.items()):
        ens = [d["mean"][k][vk]["ens_rmse"] for k in keys]
        mem = [d["mean"][k][vk]["member_rmse"] for k in keys]
        clim = [d["mean"][k][vk]["clim_rmse"] for k in keys]
        crps = [d["mean"][k][vk]["crps"] for k in keys]
        ax = axes[0, i]
        ax.plot(LEADS, IFS[vk], "-s", color=C_IFS, lw=1.0, ms=2.6, label="ECMWF IFS (S2S)")
        ax.plot(LEADS, DET[vk], "-^", color=C_DET, lw=1.0, ms=2.8, label="Rescene (deterministic)")
        ax.plot(LEADS, ens, "-o", color=C_GEN, lw=1.2, ms=3.0, label="Generative ens-mean")
        ax.plot(LEADS, mem, ":o", color=C_MEM, lw=0.9, ms=2.4, label="Generative single member")
        ax.plot(LEADS, clim, "--", color=C_CLIM, lw=0.9, label="climatology")
        ax.set_xticks(LEADS)
        ax.set_ylabel(f"{lab} RMSE ({unit})")
        ax.set_ylim(0, max(max(mem), max(IFS[vk])) * 1.2)
        npj.panel(ax, "abcd"[i], f"  {lab}")
        ax = axes[1, i]
        ax.plot(LEADS, crps, "-o", color=C_GEN, lw=1.2, ms=2.8, label="Generative CRPS")
        ax.set_xticks(LEADS); ax.set_xlabel("forecast lead (days)")
        ax.set_ylabel(f"{lab} CRPS ({unit})")
        ax.set_ylim(0, max(crps) * 1.35)
        npj.panel(axes[1, i], "efgh"[i], f"  {lab} probabilistic")
        npj.despine(axes[0, i], axes[1, i])

    # single shared legend below the panels — a per-axes legend does not fit a
    # 45 mm-wide panel at 180 mm figure width
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h1, l1 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="lower center", ncol=6, frameon=False,
               fontsize=npj.FS_BODY - 0.5, bbox_to_anchor=(0.5, 0.052),
               handlelength=1.3, columnspacing=0.6, handletextpad=0.4, borderaxespad=0.0)
    fig.tight_layout(rect=(0, 0.115, 1, 1.0), w_pad=1.1, h_pad=1.3)
    npj.save(fig, PSF / "gen_fig_s2s_rmse.png")
    for vk, (lab, unit) in LAB.items():
        e = d["mean"]["600"][vk]
        print(f"  {lab}@25d: gen-ens {e['ens_rmse']:.2f} | det {DET[vk][0]} | IFS {IFS[vk][0]} | clim {e['clim_rmse']:.2f}")


if __name__ == "__main__":
    main()
