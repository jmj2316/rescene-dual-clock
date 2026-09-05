#!/usr/bin/env python3
"""Why RMSE misleads at subseasonal range — and what our ensemble is actually good at.

a  RMSE ranks forecasts by ACTIVITY, not skill: climatology < our ensemble mean
   < IFS < persistence. Damping any forecast toward climatology lowers RMSE.
b  ACC (amplitude-invariant) reverses the ranking: IFS and even persistence beat
   our climatology-anchored ensemble on Z500/T850/MSLP. Only Q700 is a genuine win.
c  Damping demonstration on our own fields: shrinking the forecast anomaly
   toward the ensemble mean monotonically lowers RMSE while adding no information.
d  Per-variable ACC at 30 days — where the one genuine win sits.

Reads the S2S verification table written by scripts/compare_generative_vs_s2s.py
(24 ICs x 8 members, leads 25-45 d; one canonical file at
scripts/paths.py:S2S_JSON, by default $PSF/gen_vs_s2s_acc.json) and
ensemble_gen_cal.npz (fields for the damping demo).

Drawn at the Nature Portfolio double-column width (180 mm) as a 2x2 panel block,
so the type sizes in npj_style are the sizes that reach the page.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj
from paths import PSF, NORM_DIR, S2S_JSON

JS = S2S_JSON
NPZ = PSF / "ensemble_gen_cal.npz"
LEADS = [25, 30, 35, 40, 45]
G = 9.80665
LAB = {"geopotential_500": ("Z500", "m² s⁻²"), "temperature_850": ("T850", "K"),
       "mean_sea_level_pressure": ("MSLP", "hPa"), "specific_humidity_700": ("Q700", "g kg⁻¹")}
C = {"gen": "#2166ac", "ifs": "#b2182b", "clim": "#777777", "pers": "#f1a340", "mem": "#8c6bb1"}


def main():
    npj.use()
    d = json.load(open(JS))
    keys = [str(L * 24) for L in LEADS]
    get = lambda vk, k: [d["mean"][kk][vk].get(k) for kk in keys]

    # 180 mm x 118 mm: four ~70 x 40 mm panels, well inside the 170 mm page limit.
    fig = npj.figure(npj.DOUBLE, height_mm=118)
    gs = fig.add_gridspec(2, 2, left=0.075, right=0.985, top=0.925, bottom=0.150,
                          wspace=0.26, hspace=0.50)

    # a — RMSE for Z500: the misleading ranking
    vk = "geopotential_500"
    axA = fig.add_subplot(gs[0, 0])
    for k, lab in [("clim_rmse", "climatology"), ("ens_rmse", "generative ens-mean"),
                   ("ifs_rmse", "ECMWF IFS"), ("pers_rmse", "persistence")]:
        col = C["clim"] if "clim" in k else C["gen"] if "ens" in k else C["ifs"] if "ifs" in k else C["pers"]
        axA.plot(LEADS, get(vk, k), "-o", color=col, lw=1.0, ms=2.6, label=lab)
    axA.set_xticks(LEADS)
    axA.set_xlabel("lead (days)")
    axA.set_ylabel("Z500 RMSE (m² s⁻²)")
    # dropped below mid-height so the legend sits in the gap between the IFS and
    # ensemble-mean curves rather than touching the IFS line
    axA.legend(loc="center right", bbox_to_anchor=(1.0, 0.42),
               fontsize=npj.FS_SMALL, borderpad=0.2, labelspacing=0.3)
    # note goes in the empty top-left corner: every curve is lower than this there
    axA.text(0.02, 0.98, "lower = less active,\nnot more skilful", transform=axA.transAxes,
             fontsize=npj.FS_SMALL, color="0.35", ha="left", va="top", style="italic")
    npj.panel(axA, "a", "RMSE ranks by activity")

    # b — ACC for Z500: the ranking reverses
    axB = fig.add_subplot(gs[0, 1])
    axB.axhline(0, color="0.6", lw=0.5, ls=":")
    for k, lab, col in [("acc_ens", "generative ens-mean", C["gen"]),
                        ("acc_mem", "generative member", C["mem"]),
                        ("acc_ifs", "ECMWF IFS", C["ifs"]),
                        ("acc_pers", "persistence", C["pers"])]:
        axB.plot(LEADS, get(vk, k), "-o", color=col, lw=1.0, ms=2.6, label=lab)
    axB.set_xticks(LEADS)
    axB.set_xlabel("lead (days)")
    axB.set_ylabel("Z500 ACC")
    axB.set_ylim(0, 0.38)
    axB.legend(loc="upper right", ncol=2, fontsize=npj.FS_SMALL, borderpad=0.2,
               columnspacing=0.8, handlelength=1.2, handletextpad=0.4)
    npj.panel(axB, "b", "ACC reverses the ranking")

    # c — damping demo on our own fields
    e = np.load(NPZ, allow_pickle=True)
    w = np.cos(np.deg2rad(np.linspace(-90, 90, 120))); w /= w.mean(); w = w[:, None]
    zstd = float(np.mean(np.load(NORM_DIR / "normalize_std.npz")["geopotential_500"]))
    axC = fig.add_subplot(gs[1, 0])
    alphas = np.linspace(1.0, 0.0, 11)
    for L, col in [(30, "#2166ac"), (90, "#67a9cf")]:
        mem = e[f"members_geopotential_500_{L}d"].astype(float)
        tru = e[f"truth_geopotential_500_{L}d"].astype(float)
        base = mem.mean(0); m0 = mem[0]
        r = [math.sqrt(((((base + a * (m0 - base)) - tru) ** 2) * w).mean()) * zstd / (10 * G)
             for a in alphas]
        axC.plot(alphas, r, "-o", color=col, lw=1.0, ms=2.4, label=f"lead {L} d")
    axC.invert_xaxis()
    axC.set_xlabel("forecast anomaly amplitude α\n(1 = full, 0 = fully damped)")
    axC.set_ylabel("Z500 RMSE (dam)")
    axC.legend(loc="lower left", fontsize=npj.FS_SMALL, borderpad=0.2)
    axC.text(0.5, 0.96, "no information added", transform=axC.transAxes,
             fontsize=npj.FS_SMALL, color="0.35", ha="center", va="top", style="italic")
    npj.panel(axC, "c", "damping alone lowers RMSE")

    # d — per-variable ACC at 30 days
    axD = fig.add_subplot(gs[1, 1])
    names = list(LAB.keys()); x = np.arange(len(names)); wdt = 0.22
    for i, (k, lab, col) in enumerate([("acc_ens", "generative", C["gen"]),
                                       ("acc_ifs", "IFS", C["ifs"]),
                                       ("acc_pers", "persistence", C["pers"])]):
        vals = [d["mean"]["720"][n].get(k) or 0 for n in names]
        axD.bar(x + i * wdt, vals, width=wdt, color=col, label=lab)
    axD.set_xticks(x + wdt)
    axD.set_xticklabels([LAB[n][0] for n in names])
    axD.set_ylabel("ACC at 30-day lead")
    axD.axhline(0, color="k", lw=0.5)
    axD.set_ylim(0, 0.365)
    # upper-left is clear of every bar (tallest bar there is 0.24)
    axD.legend(loc="upper left", fontsize=npj.FS_SMALL, borderpad=0.2,
               handlelength=1.1, handletextpad=0.4, labelspacing=0.3)
    npj.panel(axD, "d", "only Q700 is a genuine win")

    npj.despine(axA, axB, axC, axD)
    fig.text(0.5, 0.006,
             "24 initial conditions × 8 members, leads 25–45 days, verified against held-out "
             "ERA5 2022.\nIFS = operational ECMWF S2S. Persistence = the initial state held fixed.",
             ha="center", va="bottom", fontsize=npj.FS_SMALL, color="0.4", linespacing=1.35)

    npj.save(fig, PSF / "gen_fig_s2s_honest.png")


if __name__ == "__main__":
    main()
