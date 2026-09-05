#!/usr/bin/env python3
"""The cascade, measured rather than inferred.

Each 6-hour step decomposes exactly as
    x_{t+1} - x_t = [frozen trunk dynamics] + [slow clock] + [generative perturbation]
so the Z500 energy tendency of each term can be measured band by band. The
perturbation is spectrally cut at k = 20, so above k ~ 40 it contributes
essentially nothing — yet the trunk term stays positive there. The frozen
network is actively transferring energy to scales it is never forced at.

Drawn at the Nature Portfolio double-column width (180 mm) as a 2x2 panel
block, so the type sizes in npj_style are the sizes that reach the page.
"""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj
from paths import PSF

NPZ = PSF / "spectral_flux.npz"
C = {"trunk": "#2166ac", "slow": "#b2182b", "pert": "#f1a340", "total": "0.35"}

BOX = dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", lw=0.4)


def main():
    npj.use()
    d = np.load(NPZ, allow_pickle=True)
    k = d["k"].astype(float)
    T = {t: d[f"T_{t}"].astype(float) for t in ("trunk", "slow", "pert", "total")}
    kcut = float(d["pert_kcut"])

    # 180 mm x 120 mm: four ~70 x 42 mm panels, well inside the 170 mm page limit.
    fig = npj.figure(npj.DOUBLE, height_mm=120)
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.985, top=0.925, bottom=0.115,
                          wspace=0.30, hspace=0.40)

    # a — per-band tendencies, log-log so the whole cascade is visible at once
    ax = fig.add_subplot(gs[0, 0])
    sel = k >= 1
    for t, lab in [("trunk", "frozen trunk (dynamics), +"),
                   ("slow", "slow clock (damping), −"),
                   ("pert", "generative perturbation, +")]:
        ax.plot(k[sel], np.abs(T[t][sel]), color=C[t], lw=1.1, label=lab)
    ax.axvline(kcut, color="0.45", ls="--", lw=0.7)
    ax.text(kcut * 1.12, 2e8, "perturbation\ncut", fontsize=npj.FS_SMALL, color="0.4",
            va="top")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("total wavenumber $k$")
    ax.set_ylabel("|Z500 energy tendency|\n(m² s⁻² per 6 h)")
    ax.legend(loc="lower left", fontsize=npj.FS_SMALL, borderpad=0.2)
    npj.panel(ax, "a", "spectral energy budget of one step")


    # b — trunk vs perturbation above the cut; the decisive comparison
    ax = fig.add_subplot(gs[0, 1])
    hi = k >= 25
    kt, tt = k[hi], T["trunk"][hi]
    neg = tt <= 0
    ax.plot(kt, np.where(neg, np.nan, tt), color=C["trunk"], lw=1.2,
            label="frozen trunk (source)")
    if neg.any():           # two bins are weakly negative; show them, don't hide them
        ax.plot(kt[neg], np.abs(tt[neg]), "o", mfc="none", mec=C["trunk"], ms=3.4,
                mew=0.8, label="trunk, sign reversed")
    ax.plot(kt, np.abs(T["pert"][hi]), color=C["pert"], lw=1.2, label="|perturbation|")
    ax.set_yscale("log")
    ax.set_xlabel("total wavenumber $k$")
    ax.set_ylabel("energy tendency\n(m² s⁻² per 6 h)")
    ax.legend(loc="lower left", fontsize=npj.FS_SMALL, borderpad=0.2)
    npj.panel(ax, "b", "above the perturbation cut")

    # c — fractional growth rate: cascade vs uniform amplification.
    # Per-k this is noisy (E is tiny at k~60), so it is shown band-integrated.
    ax = fig.add_subplot(gs[1, 0])
    bands4 = [(1, 7, "k 1–7\nplanetary"), (8, 19, "k 8–19\nsynoptic"),
              (20, 39, "k 20–39\nmeso"), (40, 60, "k 40–60\ngrid")]
    E = d["T_base"].astype(float)
    gr = [T["trunk"][(k >= a_) & (k <= b_)].sum() / E[(k >= a_) & (k <= b_)].sum()
          for a_, b_, _ in bands4]
    ax.bar(range(4), gr, color=C["trunk"], width=0.58)
    # the dashed reference stops short of the right edge so its label sits in clear space
    ax.plot([-0.5, 3.4], [gr[0], gr[0]], color="0.45", ls="--", lw=0.7)
    ax.set_xlim(-0.55, 4.55)
    ax.text(3.52, gr[0], "uniform-\namplifier\nreference", fontsize=npj.FS_SMALL,
            color="0.45", ha="left", va="center", linespacing=1.15)
    ax.set_yscale("log"); ax.set_ylim(1e-3, 3)
    ax.set_xticks(range(4))
    ax.set_xticklabels([n for *_, n in bands4], fontsize=npj.FS_SMALL, linespacing=1.1)
    ax.set_ylabel("trunk fractional growth\n$T(k)/E(k)$ (per 6 h)")
    for i, v in enumerate(gr):
        ax.text(i, v * 1.35, f"{v:.3f}", ha="center", va="bottom",
                fontsize=npj.FS_SMALL, fontweight="bold")
    ax.text(0.015, 0.97, f"grid scale grows\n{gr[3]/gr[0]:.0f}× faster\nthan planetary",
            transform=ax.transAxes, ha="left", va="top", fontsize=npj.FS_SMALL,
            fontweight="bold", linespacing=1.15, bbox=BOX)
    npj.panel(ax, "c", "scale-selective growth")

    # d — band totals
    ax = fig.add_subplot(gs[1, 1])
    bands = [(1, 7, "k 1–7"), (8, 19, "k 8–19"), (20, 39, "k 20–39"), (40, 60, "k 40–60")]
    x = np.arange(len(bands)); wd = 0.24
    for i, (t, lab) in enumerate([("trunk", "trunk"), ("slow", "slow clock"),
                                  ("pert", "perturbation")]):
        vals = [T[t][(k >= a) & (k <= b)].sum() for a, b, _ in bands]
        ax.bar(x + i * wd, vals, width=wd, color=C[t], label=lab)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_yscale("symlog", linthresh=1e5)
    ax.set_xticks(x + wd)
    ax.set_xticklabels([n for *_, n in bands], fontsize=npj.FS_SMALL)
    ax.set_ylabel("band total\n(m² s⁻² per 6 h)")
    # legend sits in the title band, above the data, so no bar is ever covered
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.005), ncol=3,
              fontsize=npj.FS_SMALL, borderpad=0.15, columnspacing=0.9,
              handlelength=1.0, handletextpad=0.4)
    npj.panel(ax, "d", "budget by band")

    r = T["trunk"][k >= 40].sum() / max(abs(T["pert"][k >= 40].sum()), 1e-30)
    ax.text(0.985, 0.03, f"k ≥ 40:  trunk / |pert| = {r:.0f}×", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=npj.FS_SMALL, fontweight="bold", bbox=BOX)

    npj.despine(*fig.axes)
    fig.text(0.5, 0.008,
             f"Averaged over {int(d['n_avg'])} steps × 4 members after a 60-day spin-up. "
             f"The generative perturbation is spectrally cut at k = {kcut:.0f};\n"
             f"in c the dashed line is the planetary-band growth rate.",
             ha="center", va="bottom", fontsize=npj.FS_SMALL, color="0.4",
             linespacing=1.35)

    npj.save(fig, PSF / "gen_fig_spectral_flux.png")
    for a, b, nm in bands:
        m = (k >= a) & (k <= b)
        print(f"  {nm:8s} trunk {T['trunk'][m].sum():+.3e}  slow {T['slow'][m].sum():+.3e}  "
              f"pert {T['pert'][m].sum():+.3e}  net {T['total'][m].sum():+.3e}")
    print(f"  k>=40 trunk/|pert| ratio = {r:.0f}")


if __name__ == "__main__":
    main()
