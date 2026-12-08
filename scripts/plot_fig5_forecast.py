#!/usr/bin/env python3
"""Figure 5 — calibration, and what RMSE and ACC show at 25-45 days.

Two blocks:

  block 1 (a-c)  Calibration of the 16-member ensemble. Spread/skill settles at
                 0.8-1.0 from day 7, CRPS saturates rather than drifting, and the
                 Z500 rank histogram is close to flat.

  block 2 (d-g)  RMSE and ACC against ECMWF IFS (S2S), persistence and the
                 1979-2018 climatology, 24 initial conditions of 2022.
                 d  RMSE orders forecasts by anomaly amplitude: climatology < the
                    ensemble mean < IFS < persistence.
                 e  Damping the forecast anomaly toward the ensemble mean lowers
                    its RMSE monotonically while adding no information.
                 f  Z500 ACC about the 1979-2018 climatology against lead.
                 g  ACC at 30 days by variable; every value is below 0.11.

Merges the plotting logic of scripts/plot_phase2_figures.py (phase2_calibration)
and scripts/plot_s2s_honest.py (gen_fig_s2s_honest) into one main figure. Those
scripts are left untouched; other work depends on them.

Reads ensemble_gen_cal.npz (calibration + damping demo) and gen_vs_s2s_acc.json
(the 24-IC x 8-member S2S comparison).

Drawn at true final size — Nature Portfolio double column, 180 x 168 mm — so the
type sizes in npj_style are the sizes that reach the page.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import NORM_DIR, PSF, S2S_JSON  # noqa
NORM = NORM_DIR
NPZ = PSF / "ensemble_gen_cal.npz"
JS = S2S_JSON
OUT = PSF / "gen_fig5_forecast.png"

G = 9.80665
LEADS_CAL = [1, 3, 7, 14, 30, 60, 90]
LEADS_S2S = [25, 30, 35, 40, 45]

# calibration block: one color per verified field
VARS = {"geopotential_500": ("Z500", 1 / (10 * G)),
        "2m_temperature": ("T2m", 1.0),
        "mean_sea_level_pressure": ("MSLP", 0.01)}
VC = ["#A63A00", "#D55E00", "#F4A582"]          # one hue (generative ensemble), one shade per field
VM = ["o", "s", "^"]

# comparison block: one color per forecast system
C = {"gen": npj.GEN, "ifs": npj.IFS, "clim": npj.CLIM, "pers": npj.PERS, "mem": npj.GEN_LIGHT}
LAB = {"geopotential_500": "Z500", "temperature_850": "T850",
       "mean_sea_level_pressure": "MSLP", "specific_humidity_700": "Q700"}

LW, MS = 1.1, 2.6

# npj.panel takes its letter offset as an axes fraction, so the same dx lands at a
# different figure-x on a 3-column row than on a 2-column row. These two values put
# every panel letter on the same vertical line down the page (~5 mm from the edge).
DX3, DX2 = -0.128, -0.075

# ---------------------------------------------------------------- page geometry
# Laid out in millimetres from the top of a 168 mm canvas, then converted to
# figure fractions. Doing the arithmetic in mm is what keeps the two row gaps
# (which have to hold tick labels, an axis label and the next row's panel
# letters) legible at this density.
H_MM = 152.0


def _y(mm: float) -> float:
    """Figure-fraction y for a distance `mm` below the top of the canvas."""
    return 1.0 - mm / H_MM


ROW1 = (_y(6.0), _y(40.0))      # calibration axes
ROW2 = (_y(55.0), _y(89.0))     # RMSE / damping axes
ROW3 = (_y(104.0), _y(138.0))   # ACC axes
HDR_A, HDR_B = _y(3.6), _y(60.0)
FOOT = _y(167.0)   # bottom edge of the two-line provenance footnote


# ------------------------------------------------------------------ calibration
def calibration_stats(d):
    """spread/skill, CRPS and rank histograms per field — from plot_phase2_figures."""
    std_full = d["norm_std"]
    names = list(d["track_names"])
    tidx = d["track_idx"]
    nlat = d["members_geopotential_500_7d"].shape[-2]
    w = np.cos(np.deg2rad(np.linspace(-90, 90, nlat)))
    w /= w.mean()
    w = w[:, None]
    leads = [L for L in LEADS_CAL if f"members_geopotential_500_{L}d" in d]
    out = {}
    for vk, (lab, uf) in VARS.items():
        ch = int(tidx[names.index(vk)])
        conv = float(np.mean(std_full[ch])) * uf
        ss, crps, ranks = [], [], {}
        M = 0
        for L in leads:
            if f"truth_{vk}_{L}d" not in d:
                continue
            mem = d[f"members_{vk}_{L}d"].astype(np.float64)
            tru = d[f"truth_{vk}_{L}d"].astype(np.float64)
            M = mem.shape[0]
            em = mem.mean(0)
            sp = math.sqrt((mem.var(0) * w).mean())
            sk = math.sqrt((((em - tru) ** 2) * w).mean())
            ss.append(sp / max(sk, 1e-9))
            t1 = np.mean(np.abs(mem - tru[None]), 0)
            dd = np.abs(mem[:, None] - mem[None]).mean((0, 1))
            crps.append(float(((t1 - 0.5 * dd) * w).mean()) * conv)
            if L in (7, 30, 90):
                ys, xs = np.meshgrid(np.arange(0, tru.shape[0], 3),
                                     np.arange(0, tru.shape[1], 3), indexing="ij")
                rr = (mem[:, ys, xs].reshape(M, -1) < tru[ys, xs].reshape(-1)[None]).sum(0)
                ranks[L] = np.bincount(rr, minlength=M + 1) / rr.size
        out[vk] = dict(lab=lab, leads=leads, ss=ss, crps=crps, ranks=ranks, M=M)
    return out


def _logleads(ax):
    ax.set_xscale("log")
    ax.set_xticks(LEADS_CAL)
    ax.set_xticklabels([str(L) for L in LEADS_CAL])
    ax.minorticks_off()


def panel_spread_skill(ax, S):
    ax.axhline(1.0, color="0.5", ls="--", lw=0.5)
    for vk, c, mk in zip(VARS, VC, VM):
        s = S[vk]
        ax.plot(s["leads"], s["ss"], "-", marker=mk, color=c, lw=LW, ms=MS, label=s["lab"])
    ax.set_ylim(0, 2.75)
    _logleads(ax)
    ax.set_xlabel("Forecast lead (days)")
    ax.set_ylabel("Spread / ensemble-mean RMSE")
    ax.legend(loc="upper right", handlelength=1.3)
    npj.panel(ax, "a", dx=DX3, title="Spread–skill ratio")


def panel_crps(ax, S):
    ax.axhline(1.0, color="0.5", ls="--", lw=0.5)
    for vk, c, mk in zip(VARS, VC, VM):
        s = S[vk]
        ax.plot(s["leads"], np.array(s["crps"]) / max(s["crps"][-1], 1e-9),
                "-", marker=mk, color=c, lw=LW, ms=MS, label=s["lab"])
    ax.set_ylim(0.80, 1.62)
    _logleads(ax)
    ax.set_xlabel("Forecast lead (days)")
    ax.set_ylabel("CRPS relative to day 90")
    ax.legend(loc="upper right", handlelength=1.3)
    npj.panel(ax, "b", dx=DX3, title="CRPS against lead")


def panel_rank(ax, S):
    s = S["geopotential_500"]
    M = s["M"]
    for L, c in zip([7, 30, 90], ["#F4B183", "#D55E00", "#7F2704"]):
        if L in s["ranks"]:
            ax.step(np.arange(M + 1), s["ranks"][L], where="mid", color=c, lw=1.0, label=f"Day {L}")
    ax.axhline(1.0 / (M + 1), color="0.5", ls="--", lw=0.5)
    ax.set_xticks(np.arange(0, M + 1, 4))
    ax.set_xlim(-0.5, M + 0.5)
    ax.set_xlabel("Rank of ERA5 among members")
    ax.set_ylabel("Frequency")
    ax.set_ylim(0, 0.145)
    ax.legend(loc="upper right", ncol=3, columnspacing=0.7, handlelength=1.1)
    npj.panel(ax, "c", dx=DX3, title="Z500 rank histogram")


# ------------------------------------------------------------- RMSE / ACC block
def panel_rmse(ax, get):
    for k, lab, col, lw in [("clim_rmse", "Climatology", C["clim"], LW), ("pers_rmse", "Persistence", C["pers"], LW),
                            ("ifs_rmse", "ECMWF IFS", C["ifs"], LW), ("ens_rmse", "Generative ensemble mean", C["gen"], 1.4)]:
        ax.plot(LEADS_S2S, get(k), "-o", color=col, lw=lw, ms=MS, label=lab)
    ax.set_xticks(LEADS_S2S)
    ax.set_xlim(23.5, 46.5)
    ax.set_ylim(760, 1330)
    ax.set_xlabel("Lead (days)")
    ax.set_ylabel("Z500 RMSE (m$^{2}$ s$^{-2}$)")
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.42), ncol=2, columnspacing=0.9, handlelength=1.3)
    npj.panel(ax, "d", dx=DX2, title="Z500 RMSE, 25–45 days")


def panel_damping(ax, e):
    w = np.cos(np.deg2rad(np.linspace(-90, 90, 120)))
    w /= w.mean()
    w = w[:, None]
    zstd = float(np.mean(np.load(NORM / "normalize_std.npz")["geopotential_500"]))
    alphas = np.linspace(1.0, 0.0, 11)
    for L, col in [(30, npj.GEN), (90, "#7F2704")]:
        mem = e[f"members_geopotential_500_{L}d"].astype(float)
        tru = e[f"truth_geopotential_500_{L}d"].astype(float)
        base = mem.mean(0)
        m0 = mem[0]
        r = [math.sqrt(((((base + a * (m0 - base)) - tru) ** 2) * w).mean()) * zstd / (10 * G)
             for a in alphas]
        ax.plot(alphas, r, "-o", color=col, lw=LW, ms=2.4, label=f"Day {L}")
    ax.invert_xaxis()
    ax.set_ylim(8.6, 13.9)
    ax.set_xlabel("Member anomaly amplitude α (1, full member; 0, ensemble mean)")
    ax.set_ylabel("Z500 RMSE (dam)")
    ax.legend(loc="lower left", handlelength=1.3)
    npj.panel(ax, "e", dx=DX2, title="RMSE of a damped member")


def panel_acc(ax, get):
    ax.axhline(0, color="0.6", lw=0.5)
    for k, lab, col, ls, lw in [("acc_pers", "Persistence", C["pers"], "-", LW), ("acc_ifs", "ECMWF IFS", C["ifs"], "-", LW),
                                ("acc_mem", "Generative member", C["gen"], "--", LW),
                                ("acc_ens", "Generative ensemble mean", C["gen"], "-", 1.4)]:
        ax.plot(LEADS_S2S, get(k), ls, marker="o", color=col, lw=lw, ms=MS, label=lab)
    ax.set_xticks(LEADS_S2S)
    ax.set_xlim(23.5, 46.5)
    ax.set_ylim(-0.08, 0.16)
    ax.set_xlabel("Lead (days)")
    ax.set_ylabel("Z500 anomaly correlation")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, columnspacing=0.8, handlelength=1.6)
    npj.panel(ax, "f", dx=DX2, title="Z500 ACC, 25–45 days")


def panel_acc_bars(ax, d):
    names = list(LAB.keys())
    x = np.arange(len(names))
    ax.axhline(0, color="0.6", lw=0.5)
    for i, (k, lab, col) in enumerate([("acc_pers", "Persistence", C["pers"]), ("acc_ifs", "ECMWF IFS", C["ifs"]),
                                       ("acc_ens", "Generative ensemble mean", C["gen"])]):
        vals = [d["mean"]["720"][n].get(k) or 0 for n in names]
        ax.plot(x + (i - 1) * 0.18, vals, "o", color=col, ms=3.6, mec="white", mew=0.4, label=lab, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([LAB[n] for n in names])
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylabel("Anomaly correlation, day 30")
    ax.set_ylim(-0.02, 0.16)
    ax.set_yticks([0, 0.05, 0.10, 0.15])
    ax.legend(loc="upper left", handlelength=0.8)
    npj.panel(ax, "g", dx=DX2, title="ACC at 30 days by variable")


# ------------------------------------------------------------------------ main
def main():
    npj.use()
    d = json.load(open(JS))
    keys = [str(L * 24) for L in LEADS_S2S]
    zget = lambda k: [d["mean"][kk]["geopotential_500"].get(k) for kk in keys]

    e = np.load(NPZ, allow_pickle=True)
    S = calibration_stats(e)

    fig = npj.figure(npj.DOUBLE, height_mm=H_MM)

    gs1 = fig.add_gridspec(1, 3, left=0.062, right=0.995, top=ROW1[0],
                           bottom=ROW1[1], wspace=0.34)
    axA = fig.add_subplot(gs1[0, 0])
    axB = fig.add_subplot(gs1[0, 1])
    axC = fig.add_subplot(gs1[0, 2])
    panel_spread_skill(axA, S)
    panel_crps(axB, S)
    panel_rank(axC, S)

    gs2 = fig.add_gridspec(1, 2, left=0.062, right=0.995, top=ROW2[0],
                           bottom=ROW2[1], wspace=0.20)
    axD = fig.add_subplot(gs2[0, 0])
    axE = fig.add_subplot(gs2[0, 1])
    panel_rmse(axD, zget)
    panel_damping(axE, e)

    gs3 = fig.add_gridspec(1, 2, left=0.062, right=0.995, top=ROW3[0],
                           bottom=ROW3[1], wspace=0.20)
    axF = fig.add_subplot(gs3[0, 0])
    axG = fig.add_subplot(gs3[0, 1])
    panel_acc(axF, zget)
    panel_acc_bars(axG, d)

    axes = (axA, axB, axC, axD, axE, axF, axG)
    npj.despine(*axes)

    npj.save(fig, OUT)


if __name__ == "__main__":
    main()
