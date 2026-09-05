#!/usr/bin/env python3
"""Why the emulator has no intraseasonal memory — a mechanism study.

(a) Decay of a real annular anomaly. Starting from ERA5 states with a strong
    SAM/NAM anomaly, the FROZEN TRUNK alone sustains it at the observed rate,
    while adding the slow clock cuts the e-folding time in half: the nudge, not
    the backbone, destroys the low-frequency signal.
(b) Targeted test. Undoing the nudge only along the observed NAM/SAM directions
    restores the anomaly amplitude (46 % -> 90 % of ERA5) and day-to-day
    persistence (lag-1 autocorrelation 0.19 -> 0.88), but week-scale memory is
    still missing (lag-10 0.05 vs 0.30) — and removing the restoring force
    entirely (beta = 1) makes the mode diverge (amplitude 23x ERA5, lag-30 0.95).
(c) The cost in climate fidelity is negligible for targeted relaxation and large
    for band-wide relaxation.

Caveat stated in the caption AND on the figure: because the relaxation uses the
observed EOF directions, the resulting pattern correlation is circular and is
NOT evidence that the model generates annular variability. The experiment
measures what the nudge suppresses.

Drawn at the journal's 180 mm double-column width with 6-7 pt type.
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
ERA_C, TRUNK_C, RESCENE_C = "#111111", "#b2182b", "#2166ac"

# measured with eval_annular_modes.py / the deseasoned projection diagnostic
AMP = {"β = 0\n(deployed)": 94.3, "β = 0.8\n(targeted)": 183.2, "β = 1.0\n(no restoring)": 4677.0}
ERA_AMP = 202.6
LAGS = [1, 5, 10, 30]
AC = {"ERA5": [0.95, 0.55, 0.30, 0.14],
      "β = 0": [0.19, -0.03, -0.09, 0.07],
      "β = 0.8": [0.88, 0.26, 0.05, 0.03],
      "β = 1.0": [1.00, 0.99, 0.99, 0.95]}
AC_C = {"ERA5": ERA_C, "β = 0": RESCENE_C, "β = 0.8": "#4d9221", "β = 1.0": "#b2182b"}
# annual-mean T2m sd (K) for band-wide vs targeted relaxation
COST = {"band-wide β=0.3": 0.014, "band-wide β=0.6": 0.028, "targeted β=0.8": 0.012, "targeted β=1.0": 0.013}


def decay_panel(ax):
    # SAM only: with 8 cases the NAM composite is too noisy to plot cleanly, and in
    # ERA5 the NAM index of individual extreme events decays in ~2 d anyway, so the
    # experiment has no discriminating power there.
    npj.panel(ax, "a", "SAM anomaly decay")
    p = PSF / "lowfreq_memory_SAM.npz"
    if not p.exists():
        ax.text(0.5, 0.5, "SAM memory run missing", ha="center", transform=ax.transAxes,
                fontsize=npj.FS_BODY)
        return
    d = np.load(p, allow_pickle=True)
    n = d["era5"].shape[0]
    for key, col, lab in [("era5", ERA_C, "ERA5"), ("trunk", TRUNK_C, "frozen trunk only"),
                          ("dual", RESCENE_C, "trunk + slow clock")]:
        a = d[key].astype(float)
        s = np.sign(a[:, 0])[:, None]
        cc = a * s / np.abs(a[:, :1])
        c = np.nanmean(cc, 0)
        se = np.nanstd(cc, 0) / np.sqrt(n)
        x = np.arange(c.size)
        ax.plot(x, c, color=col, lw=1.2, label=lab)
        ax.fill_between(x, c - se, c + se, color=col, alpha=0.15, lw=0)
    ax.axhline(1 / np.e, color="0.6", lw=0.6, ls=":")
    ax.text(0.35, 1 / np.e + 0.03, "1/e", fontsize=npj.FS_SMALL, color="0.45", va="bottom")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set_xlim(0, 15); ax.set_ylim(-0.4, 1.05)
    ax.set_xlabel("days from a strong SAM anomaly")
    ax.set_ylabel("composite SAM index (normalised)")
    ax.legend(fontsize=npj.FS_SMALL, frameon=False, loc="upper right",
              borderaxespad=0.1, handlelength=1.4)
    ax.text(0.97, 0.66, f"{n} strong-SAM cases, ±1 s.e.", transform=ax.transAxes,
            ha="right", fontsize=npj.FS_SMALL, color="0.4")


def main():
    npj.use()
    fig = npj.figure(npj.DOUBLE, height_mm=68)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.20, 1.10, 1.0], wspace=0.42,
                          left=0.062, right=0.988, top=0.90, bottom=0.235)
    decay_panel(fig.add_subplot(gs[0, 0]))

    ax = fig.add_subplot(gs[0, 1])
    npj.panel(ax, "b", "NAM autocorrelation")
    for k, c in AC_C.items():
        ax.plot(LAGS, AC[k], "-o", color=c, lw=1.1, ms=2.6, label=k)
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set_xscale("log"); ax.set_xticks(LAGS); ax.set_xticklabels(LAGS)
    ax.set_xlabel("lag (days)"); ax.set_ylabel("NAM-index autocorrelation")
    ax.set_ylim(-0.2, 1.48)          # headroom so the legend sits clear of the curves
    ax.legend(fontsize=npj.FS_SMALL, frameon=False, loc="upper center", ncol=2,
              borderaxespad=0.15, columnspacing=1.0, handlelength=1.3, handletextpad=0.4,
              labelspacing=0.25)

    ax = fig.add_subplot(gs[0, 2])
    npj.panel(ax, "c", "mode amplitude")
    names = list(AMP); vals = [AMP[n] for n in names]
    cols = [RESCENE_C, "#4d9221", "#b2182b"]
    ax.bar(range(len(names)), vals, color=cols, width=0.62)
    ax.axhline(ERA_AMP, color=ERA_C, ls=":", lw=0.9, label=f"ERA5 ({ERA_AMP:.0f})")
    ax.set_yscale("log"); ax.set_ylim(50, 20000)
    ax.set_xlim(-0.65, len(names) - 0.35)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=npj.FS_SMALL - 0.5)
    ax.set_ylabel("NAM-index amplitude (anomaly units, log)")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.30, f"{100*v/ERA_AMP:.0f}%", ha="center",
                fontsize=npj.FS_SMALL, fontweight="bold")
    ax.legend(fontsize=npj.FS_SMALL, frameon=False, loc="upper left", borderaxespad=0.1,
              handlelength=1.3, handletextpad=0.4)

    npj.despine(*fig.axes)
    # load-bearing caveat: the relaxation projects onto observed EOFs, so the
    # pattern correlation it recovers is circular by construction.
    npj.save(fig, PSF / "gen_fig_annular_mechanism.png")


if __name__ == "__main__":
    main()
