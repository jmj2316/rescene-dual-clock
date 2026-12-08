#!/usr/bin/env python3
"""How much of the climatology nudge can be removed before the climate drifts?

The slow clock keeps a free-running frozen backbone stable by pulling the state
toward the day-of-year climatology every 6 h. That same nudge is what erases
low-frequency large-scale anomalies. Here we relax the nudge by a fraction beta,
applied only at large scales (total wavenumber <= 8), and measure the cost:

  a  global-mean T2m through a 10-year free run for each beta
  b  drift and variability vs beta — the stability budget
  c  what is bought: annular-mode PC persistence vs beta (top) and the EOF1
     pattern correlation with ERA5 (bottom)

beta = 0    : the published configuration (stable, but annular modes dead)
beta = 0.9  : nudge almost removed (climate drifts by several K)

House style (npj_style): the beta runs are one vermilion ramp (light = beta 0,
dark = largest beta); NAM solid with circles, SAM dashed with squares; ERA5 black.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import PSF  # noqa
G = 9.80665
# one hue (the generative run's vermilion), light -> dark as more of the nudge is undone
_RAMP = LinearSegmentedColormap.from_list("gen_ramp", [(0.0, npj.GEN_LIGHT), (0.55, npj.GEN),
                                                      (1.0, "#5E2600")])
RUNS = [(0.0, "gen_10y_weak.npz", _RAMP(0.0)),
        (0.3, "gen_10y_relax03.npz", _RAMP(0.45)),
        (0.6, "gen_10y_relax06.npz", _RAMP(0.75)),
        (0.9, "gen_10y_relax09.npz", _RAMP(1.0))]
# annular-mode PC e-folding measured with scripts/eval_annular_modes.py
TAU = {0.0: (1, 1), 0.3: (2, 2), 0.6: (4, 4)}   # beta -> (NAM, SAM) e-folding days
ERA_TAU = (9, 5)
PCORR = {0.0: (0.78, -0.40), 0.3: (0.41, 0.90), 0.6: (-0.06, 0.02)}  # beta -> (NAM r, SAM r)
MODE_STYLE = {"NAM": dict(ls="-", marker="o", ms=4.2, mfc="white", mew=0.8),
              "SAM": dict(ls="--", marker="s", ms=2.2, mec="white", mew=0.3)}


def main():
    npj.use()
    fig = npj.figure(npj.DOUBLE, height_mm=62)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.36,
                          left=0.062, right=0.992, top=0.905, bottom=0.165)
    axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1])
    gsC = gs[0, 2].subgridspec(2, 1, hspace=0.12)
    axC = fig.add_subplot(gsC[0]); axD = fig.add_subplot(gsC[1], sharex=axC)

    betas, drifts, sds, cols, base = [], [], [], [], None
    for i, (beta, fn, col) in enumerate(RUNS):
        p = PSF / fn
        if not p.exists():
            print(f"skip beta={beta}: {fn} missing"); continue
        d = np.load(p, allow_pickle=True)
        gm = d["gm_t2m"].astype(np.float64)          # (members, frames)
        t = np.arange(gm.shape[1]) / 365.25
        m = gm.mean(0)
        # annual means -> drift
        ny = gm.shape[1] // 365
        ann = np.array([m[y * 365:(y + 1) * 365].mean() for y in range(ny)])
        drift = np.polyfit(np.arange(ny), ann, 1)[0] * 100 if ny > 2 else np.nan
        if base is None:
            base = ann[0]
        axA.plot(t, m, color=col, lw=0.45, label=f"β = {beta}", zorder=10 - i)   # β = 0 on top
        betas.append(beta); drifts.append(drift); sds.append(float(ann.std(ddof=1))); cols.append(col)
        print(f"beta={beta}: {ny} y, annual-mean sd {ann.std(ddof=1):.2f} K, drift {drift:+.1f} K/100y")

    axA.set_xlabel("Simulation year"); axA.set_ylabel("Global-mean T2m (K)")
    axA.set_xlim(0, 10)
    npj.panel(axA, "a", "10-year free runs", dx=-0.055)
    # headroom so the legend never sits on the seasonal-cycle peaks
    lo, hi = axA.get_ylim()
    axA.set_ylim(lo, hi + 0.22 * (hi - lo))
    leg = axA.legend(ncol=4, loc="upper center", borderaxespad=0.1, columnspacing=1.6,
                     handlelength=1.8)
    for h in leg.legend_handles:
        h.set_linewidth(1.2)

    axB.plot(betas, sds, "-", color=npj.GEN, lw=0.8, zorder=2)
    for i, (b, s, c) in enumerate(zip(betas, sds, cols)):
        npj.dotci(axB, b, s, color=c, ms=4.0)
        last = i == len(betas) - 1     # labels sit below-right of the rising line, the last one above
        axB.annotate(f"{s:.3f} K", (b, s), textcoords="offset points",
                     xytext=(0, 4) if last else (4, -4), ha="center" if last else "left",
                     va="bottom" if last else "top", fontsize=npj.FS_SMALL)
    axB.set_xlabel("Nudge relaxation β (k ≤ 8)"); axB.set_ylabel("Annual-mean T2m σ (K)")
    npj.panel(axB, "b", "Cost: climate wander", dx=-0.09)
    axB.set_xlim(-0.08, max(betas) + 0.08)
    axB.set_xticks(betas)
    axB.set_ylim(0, max(sds) * 1.18)

    # c (top): persistence; ERA5 references are black and labeled at the right edge
    kb = sorted(TAU)
    for k, mode in enumerate(("NAM", "SAM")):
        st = MODE_STYLE[mode]
        if kb:
            axC.plot(kb, [TAU[b][k] for b in kb], color=npj.GEN, lw=1.1, label=mode, **st)
        axC.axhline(ERA_TAU[k], color=npj.ERA, lw=0.7, ls=st["ls"], zorder=1)
        axC.text(1.0, ERA_TAU[k] + 0.35, f"ERA5 {mode} ({ERA_TAU[k]} d)", transform=axC.get_yaxis_transform(),
                 ha="right", va="bottom", fontsize=npj.FS_SMALL, color=npj.ERA)
    axC.text(0.45, 0.4, "NAM = SAM", ha="center", va="bottom",
             fontsize=npj.FS_SMALL, color=npj.GEN)
    axC.set_ylim(0, 12.5); axC.set_yticks([0, 4, 8, 12])
    axC.set_ylabel("E-folding (days)")
    axC.legend(loc="upper left", ncol=2, borderaxespad=0.1, handlelength=2.2, columnspacing=1.2)
    npj.panel(axC, "c", "Annular-mode persistence and pattern", dx=-0.25, dy=1.07)
    plt.setp(axC.get_xticklabels(), visible=False)

    # c (bottom): EOF1 pattern correlation with ERA5
    kp = sorted(PCORR)
    for k, mode in enumerate(("NAM", "SAM")):
        axD.plot(kp, [PCORR[b][k] for b in kp], color=npj.GEN, lw=1.1, **MODE_STYLE[mode])
    axD.axhline(0, color="0.75", lw=0.5, zorder=1)
    axD.set_ylim(-0.6, 1.05); axD.set_yticks([-0.5, 0.0, 0.5, 1.0])
    axD.set_ylabel("Pattern correlation")
    axD.set_xlabel("Nudge relaxation β (k ≤ 8)")
    axD.set_xlim(-0.06, max(kb + kp) + 0.06)
    axD.set_xticks(sorted(set(kb + kp)))

    for ax in (axC, axD):
        ax.yaxis.set_label_coords(-0.17, 0.5)
    npj.despine(axA, axB, axC, axD)
    npj.save(fig, PSF / "gen_fig_nudge_relaxation.png")


if __name__ == "__main__":
    main()
