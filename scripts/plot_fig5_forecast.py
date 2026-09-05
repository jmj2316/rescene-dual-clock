#!/usr/bin/env python3
"""Figure 5 — a calibrated ensemble, and why RMSE must not be read as skill.

Two strands, laid out top-to-bottom so they cannot be conflated:

  block 1 (a-c)  The ensemble is genuinely CALIBRATED. Spread/skill settles at
                 0.8-1.0 from day 7, CRPS saturates rather than drifting, and the
                 Z500 rank histogram is close to flat. This is a real capability
                 the deterministic model does not have.

  block 2 (d-g)  The apparent RMSE advantage over operational ECMWF IFS at 25-45
                 days is NOT a skill claim and is explicitly withdrawn here.
                 d  RMSE ranks forecast ACTIVITY: climatology < our ensemble mean
                    < IFS < persistence is exactly the anomaly-amplitude ordering.
                 e  Damping our own forecast toward the ensemble mean lowers its
                    RMSE monotonically while adding no information at all.
                 f  Under the amplitude-invariant ACC the ordering reverses: IFS
                    and even persistence are ahead of us on Z500.
                 g  Per-variable ACC at 30 days — only Q700 is a genuine win.

Merges the plotting logic of scripts/plot_phase2_figures.py (phase2_calibration)
and scripts/plot_s2s_honest.py (gen_fig_s2s_honest) into one main figure. Those
scripts are left untouched; other work depends on them.

Reads ensemble_gen_cal.npz (calibration + damping demo) and the S2S verification
table written by scripts/compare_generative_vs_s2s.py — the 24-IC x 8-member
comparison, one canonical file at scripts/paths.py:S2S_JSON (by default
$PSF/gen_vs_s2s_acc.json).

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
from paths import PSF, NORM_DIR, S2S_JSON

NPZ = PSF / "ensemble_gen_cal.npz"
JS = S2S_JSON
OUT = PSF / "gen_fig5_forecast.png"

G = 9.80665
LEADS_CAL = [1, 3, 7, 14, 30, 60, 90]
LEADS_S2S = [25, 30, 35, 40, 45]

# calibration block: one colour per verified field
VARS = {"geopotential_500": ("Z500", 1 / (10 * G)),
        "2m_temperature": ("T2m", 1.0),
        "mean_sea_level_pressure": ("MSLP", 0.01)}
VC = ["#2166ac", "#4d9221", "#762a83"]

# comparison block: one colour per forecast system
C = {"gen": "#2166ac", "ifs": "#b2182b", "clim": "#777777",
     "pers": "#f1a340", "mem": "#8c6bb1"}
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
# letters) honest at this density.
H_MM = 168.0


def _y(mm: float) -> float:
    """Figure-fraction y for a distance `mm` below the top of the canvas."""
    return 1.0 - mm / H_MM


ROW1 = (_y(9.0), _y(43.0))      # calibration axes
ROW2 = (_y(65.5), _y(99.5))     # RMSE / damping axes
ROW3 = (_y(115.5), _y(149.5))   # ACC axes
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
    for vk, c in zip(VARS, VC):
        s = S[vk]
        ax.plot(s["leads"], s["ss"], "-o", color=c, lw=LW, ms=MS, label=s["lab"])
    ax.axhline(1.0, color="k", ls=":", lw=0.8, label="calibrated")
    ax.set_ylim(0, 2.75)
    _logleads(ax)
    ax.set_xlabel("forecast lead (days)", labelpad=2)
    ax.set_ylabel("spread / ens-mean RMSE", labelpad=2)
    ax.legend(loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.3,
              fontsize=npj.FS_SMALL, borderpad=0.15, labelspacing=0.3,
              handletextpad=0.4)
    npj.panel(ax, "a", dx=DX3, title="spread–skill ratio")


def panel_crps(ax, S):
    for vk, c in zip(VARS, VC):
        s = S[vk]
        ax.plot(s["leads"], np.array(s["crps"]) / max(s["crps"][-1], 1e-9),
                "-o", color=c, lw=LW, ms=MS, label=s["lab"])
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.set_ylim(0.80, 1.62)
    _logleads(ax)
    ax.set_xlabel("forecast lead (days)", labelpad=2)
    ax.set_ylabel("CRPS (rel. day 90)", labelpad=2)
    ax.legend(loc="upper right", ncol=3, columnspacing=0.7, handlelength=1.1,
              fontsize=npj.FS_SMALL, borderpad=0.15, handletextpad=0.4)
    npj.panel(ax, "b", dx=DX3, title="CRPS saturates")


def panel_rank(ax, S):
    s = S["geopotential_500"]
    M = s["M"]
    wdt = 0.28
    for i, (L, c) in enumerate(zip([7, 30, 90], ["#c6dbef", "#6baed6", "#2166ac"])):
        if L in s["ranks"]:
            ax.bar(np.arange(M + 1) + i * wdt, s["ranks"][L], width=wdt, color=c,
                   label=f"{L} d")
    ax.axhline(1.0 / (M + 1), color="k", ls=":", lw=0.8)
    rt = np.arange(0, M + 1, 4)
    ax.set_xticks(rt + wdt)
    ax.set_xticklabels([str(int(r)) for r in rt])
    ax.set_xlabel("rank of truth among members", labelpad=2)
    ax.set_ylabel("frequency", labelpad=2)
    ax.set_ylim(0, 0.145)
    ax.legend(loc="upper right", ncol=3, columnspacing=0.7, handlelength=0.9,
              fontsize=npj.FS_SMALL, borderpad=0.15, handletextpad=0.4)
    npj.panel(ax, "c", dx=DX3, title="Z500 rank histogram")


# ------------------------------------------------------------- RMSE / ACC block
def panel_rmse(ax, get):
    for k, lab, col in [("clim_rmse", "climatology", C["clim"]),
                        ("ens_rmse", "generative ens-mean", C["gen"]),
                        ("ifs_rmse", "ECMWF IFS", C["ifs"]),
                        ("pers_rmse", "persistence", C["pers"])]:
        ax.plot(LEADS_S2S, get(k), "-o", color=col, lw=LW, ms=MS, label=lab)
    ax.set_xticks(LEADS_S2S)
    ax.set_xlim(23.5, 46.5)
    ax.set_ylim(840, 1330)
    ax.set_xlabel("lead (days)", labelpad=2)
    ax.set_ylabel("Z500 RMSE (m² s⁻²)", labelpad=2)
    # The curves split into a low pair (climatology, ensemble; max 950) and a high
    # pair (IFS, persistence; min 1115), leaving a clear horizontal band across the
    # whole panel. Two columns keep the legend inside it.
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.39), ncol=2,
              fontsize=npj.FS_SMALL, borderpad=0.15, labelspacing=0.3,
              columnspacing=0.9, handlelength=1.3, handletextpad=0.4)
    # note sits above the IFS/persistence pair on the left, clear of every curve
    ax.text(0.98, 0.97, "lower = less active, not more skilful",
            transform=ax.transAxes, fontsize=npj.FS_SMALL, color="0.35",
            ha="right", va="top", style="italic")
    npj.panel(ax, "d", dx=DX2, title="RMSE ranks by activity")


def panel_damping(ax, e):
    w = np.cos(np.deg2rad(np.linspace(-90, 90, 120)))
    w /= w.mean()
    w = w[:, None]
    zstd = float(np.mean(np.load(NORM_DIR / "normalize_std.npz")["geopotential_500"]))
    alphas = np.linspace(1.0, 0.0, 11)
    for L, col in [(30, "#2166ac"), (90, "#67a9cf")]:
        mem = e[f"members_geopotential_500_{L}d"].astype(float)
        tru = e[f"truth_geopotential_500_{L}d"].astype(float)
        base = mem.mean(0)
        m0 = mem[0]
        r = [math.sqrt(((((base + a * (m0 - base)) - tru) ** 2) * w).mean()) * zstd / (10 * G)
             for a in alphas]
        ax.plot(alphas, r, "-o", color=col, lw=LW, ms=2.4, label=f"lead {L} d")
    ax.invert_xaxis()
    ax.set_ylim(8.6, 13.9)
    ax.set_xlabel("forecast anomaly amplitude α   (1 = full, 0 = fully damped)",
                  labelpad=2)
    ax.set_ylabel("Z500 RMSE (dam)", labelpad=2)
    ax.legend(loc="lower left", fontsize=npj.FS_SMALL, borderpad=0.15,
              labelspacing=0.3, handlelength=1.3, handletextpad=0.4)
    # both curves fall away to the right, so the top-right corner is empty
    ax.text(0.98, 0.97, "no information added", transform=ax.transAxes,
            fontsize=npj.FS_SMALL, color="0.35", ha="right", va="top", style="italic")
    npj.panel(ax, "e", dx=DX2, title="damping alone lowers RMSE")


def panel_acc(ax, get):
    ax.axhline(0, color="0.6", lw=0.5, ls=":")
    for k, lab, col in [("acc_ens", "generative ens-mean", C["gen"]),
                        ("acc_mem", "generative member", C["mem"]),
                        ("acc_ifs", "ECMWF IFS", C["ifs"]),
                        ("acc_pers", "persistence", C["pers"])]:
        ax.plot(LEADS_S2S, get(k), "-o", color=col, lw=LW, ms=MS, label=lab)
    ax.set_xticks(LEADS_S2S)
    ax.set_xlim(23.5, 46.5)
    ax.set_ylim(0, 0.40)
    ax.set_xlabel("lead (days)", labelpad=2)
    ax.set_ylabel("Z500 ACC", labelpad=2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2,
              fontsize=npj.FS_SMALL, borderpad=0.15, columnspacing=0.8,
              handlelength=1.2, handletextpad=0.4, labelspacing=0.3)
    npj.panel(ax, "f", dx=DX2, title="ACC reverses the ranking")


def panel_acc_bars(ax, d):
    names = list(LAB.keys())
    x = np.arange(len(names))
    wdt = 0.24
    for i, (k, lab, col) in enumerate([("acc_ens", "generative", C["gen"]),
                                       ("acc_ifs", "ECMWF IFS", C["ifs"]),
                                       ("acc_pers", "persistence", C["pers"])]):
        vals = [d["mean"]["720"][n].get(k) or 0 for n in names]
        ax.bar(x + i * wdt, vals, width=wdt, color=col, label=lab)
    ax.set_xticks(x + wdt)
    ax.set_xticklabels([LAB[n] for n in names])
    ax.set_xlim(-0.45, len(names) - 0.30)
    ax.set_ylabel("ACC at 30-day lead", labelpad=2)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylim(0, 0.40)
    # the tallest bar over Z500/T850/MSLP is 0.24, so upper-left is clear
    ax.legend(loc="upper left", ncol=1, fontsize=npj.FS_SMALL, borderpad=0.15,
              handlelength=1.0, handletextpad=0.4, labelspacing=0.3)
    # no annotation here — the panel title already names the one genuine win, and
    # anything above the Q700 group either clips the axes top or the bar itself
    npj.panel(ax, "g", dx=DX2, title="only Q700 is a genuine win")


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
    for ax in axes:
        ax.tick_params(length=1.8, pad=1.5)
    npj.despine(*axes)

    # Block headers. These carry the argument: a reader who reads nothing but the
    # two grey lines still cannot come away thinking we claim to beat IFS.
    fig.text(0.062, HDR_A,
             "The ensemble is calibrated",
             ha="left", va="baseline", fontsize=npj.FS_BODY, color="0.15",
             fontweight="bold")
    fig.text(0.062, HDR_B,
             "At 25–45 days RMSE ranks forecast activity, not skill — "
             "no skill claim against IFS is made",
             ha="left", va="baseline", fontsize=npj.FS_BODY, color="0.15",
             fontweight="bold")

    # Two lines: at 6 pt a single line of this text is ~200 characters, which runs
    # past both edges of the 180 mm canvas and makes bbox_inches="tight" enlarge
    # the page instead of cropping it.

    npj.save(fig, OUT)


if __name__ == "__main__":
    main()
