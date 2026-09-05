#!/usr/bin/env python3
"""How much of the climatology nudge can be removed before the climate drifts?

The slow clock keeps a free-running frozen backbone stable by pulling the state
toward the day-of-year climatology every 6 h. That same nudge is what erases
low-frequency large-scale anomalies. Here we relax the nudge by a fraction beta,
applied only at large scales (total wavenumber <= 8), and measure the cost:

  a  global-mean T2m through a 10-year free run for each beta
  b  drift and variability vs beta — the stability budget
  c  what is bought: annular-mode PC persistence vs beta

beta = 0    : the published configuration (stable, but annular modes dead)
beta = 0.9  : nudge almost removed (climate drifts by several K)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj
from paths import PSF

G = 9.80665
RUNS = [(0.0, "gen_10y_weak.npz", "#2166ac"),
        (0.3, "gen_10y_relax03.npz", "#4d9221"),
        (0.6, "gen_10y_relax06.npz", "#f1a340"),
        (0.9, "gen_10y_relax09.npz", "#b2182b")]
# annular-mode PC e-folding measured with scripts/eval_annular_modes.py
TAU = {0.0: (1, 1), 0.3: (2, 2), 0.6: (4, 4)}   # beta -> (NAM, SAM) e-folding days
ERA_TAU = (9, 5)
PCORR = {0.0: (0.78, -0.40), 0.3: (0.41, 0.90), 0.6: (-0.06, 0.02)}  # beta -> (NAM r, SAM r)

def main():
    npj.use()
    fig = npj.figure(npj.DOUBLE, height_mm=62)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1.0, 1.0], wspace=0.42,
                          left=0.080, right=0.922, top=0.90, bottom=0.135)
    axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1]); axC = fig.add_subplot(gs[0, 2])

    betas, drifts, sds, base = [], [], [], None
    for beta, fn, col in RUNS:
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
        axA.plot(t, m, color=col, lw=0.45, alpha=0.85, label=f"β = {beta}")
        betas.append(beta); drifts.append(drift); sds.append(float(ann.std(ddof=1)))
        print(f"beta={beta}: {ny} y, annual-mean sd {ann.std(ddof=1):.2f} K, drift {drift:+.1f} K/100y")

    axA.set_xlabel("simulation year"); axA.set_ylabel("global-mean T2m (K)")
    npj.panel(axA, "a", "  10-year free runs", dx=-0.055)
    # headroom so the legend never sits on the seasonal-cycle peaks
    lo, hi = axA.get_ylim()
    axA.set_ylim(lo, hi + 0.30 * (hi - lo))
    axA.legend(fontsize=npj.FS_BODY - 0.5, frameon=False, ncol=4, loc="upper center",
               borderaxespad=0.2, columnspacing=1.4, handletextpad=0.5)

    axB.plot(betas, sds, "-o", color="#b2182b", lw=1.1, ms=3.0)
    axB.set_xlabel("nudge relaxation β  (k ≤ 8)"); axB.set_ylabel("annual-mean T2m σ (K)")
    npj.panel(axB, "b", "  the cost: climate wander")
    axB.set_ylim(top=max(sds) * 1.10)          # headroom for the value labels
    for b, s in zip(betas, sds):
        axB.annotate(f"{s:.2f}", (b, s), textcoords="offset points", xytext=(0, 4),
                     ha="center", fontsize=npj.FS_SMALL)

    kb = sorted(TAU)
    if kb:
        axC.plot(kb, [TAU[b][0] for b in kb], "-o", color="#2166ac", lw=1.1, ms=3.0, label="NAM")
        axC.plot(kb, [TAU[b][1] for b in kb], "-s", color="#762a83", lw=1.1, ms=2.8, label="SAM")
    axC.axhline(ERA_TAU[0], color="#2166ac", ls=":", lw=0.9, label="ERA5 NAM (9 d)")
    axC.axhline(ERA_TAU[1], color="#762a83", ls=":", lw=0.9, label="ERA5 SAM (5 d)")
    axC.set_xlabel("nudge relaxation β"); axC.set_ylabel("annular-mode PC e-folding (days)")
    axC.set_ylim(0, 14)
    npj.panel(axC, "c", "  persistence vs pattern")
    axC.legend(fontsize=npj.FS_SMALL, frameon=False, loc="upper left", ncol=2,
               columnspacing=1.0, handletextpad=0.4, borderaxespad=0.15)
    axC2 = axC.twinx()
    kp = sorted(PCORR)
    axC2.plot(kp, [PCORR[b][0] for b in kp], "--o", color="#2166ac", lw=0.9, ms=2.6, alpha=0.55)
    axC2.plot(kp, [PCORR[b][1] for b in kp], "--s", color="#762a83", lw=0.9, ms=2.6, alpha=0.55)
    axC2.axhline(0, color="0.6", lw=0.5, ls=":")
    axC2.set_ylabel("EOF1 pattern correlation (dashed)")
    axC2.set_ylim(-1, 1.7)          # extra headroom -> legend band stays data-free
    axC2.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    axC2.spines["top"].set_visible(False)

    npj.despine(axA, axB)
    axC.spines["top"].set_visible(False)
    npj.save(fig, PSF / "gen_fig_nudge_relaxation.png")


if __name__ == "__main__":
    main()
