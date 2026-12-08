#!/usr/bin/env python3
"""Why the emulator has no intraseasonal memory — a mechanism study.

(a) Decay of a real annular anomaly. Starting from ERA5 states with a strong
    SAM/NAM anomaly, the FROZEN TRUNK alone sustains it at the observed rate,
    while adding the slow clock cuts the e-folding time in half: the nudge, not
    the backbone, destroys the low-frequency signal.
(b) Targeted test, amplitude. Undoing the nudge only along the observed NAM/SAM
    directions restores the anomaly amplitude (46 % -> 90 % of ERA5); removing the
    restoring force entirely (beta = 1) makes the mode diverge (amplitude 23x ERA5).
(c) Targeted test, memory. Day-to-day persistence comes back (lag-1
    autocorrelation 0.19 -> 0.88), but week-scale memory is still missing
    (lag-10 0.05 vs 0.30); with beta = 1 the index never decorrelates (lag-30 0.95).

Caveat stated in the caption AND on the figure: because the relaxation uses the
observed EOF directions, the resulting pattern correlation is circular and is
NOT evidence that the model generates annular variability. The experiment
measures what the nudge suppresses.

House style (npj_style), 183 mm double column: ERA5 black, raw trunk sky blue,
deterministic wrapper (trunk + slow clock) blue, the generative beta runs one
vermilion ramp (light = beta 0, dark = beta 1); dots instead of bars.
"""
from __future__ import annotations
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
from paths import PSF  # noqa
G = 9.80665
ERA_C, TRUNK_C, DUAL_C = npj.ERA, npj.RAW, npj.DET
_RAMP = LinearSegmentedColormap.from_list("gen_ramp", [(0.0, npj.GEN_LIGHT), (0.55, npj.GEN),
                                                      (1.0, "#5E2600")])
BETA_C = {"β = 0": _RAMP(0.0), "β = 0.8": _RAMP(0.62), "β = 1.0": _RAMP(1.0)}

# measured with eval_annular_modes.py / the deseasoned projection diagnostic
AMP = {"β = 0\n(deployed)": 94.3, "β = 0.8\n(targeted)": 183.2, "β = 1.0\n(no restoring)": 4677.0}
ERA_AMP = 202.6
LAGS = [1, 5, 10, 30]
AC = {"ERA5": [0.95, 0.55, 0.30, 0.14],
      "β = 0": [0.19, -0.03, -0.09, 0.07],
      "β = 0.8": [0.88, 0.26, 0.05, 0.03],
      "β = 1.0": [1.00, 0.99, 0.99, 0.95]}
AC_C = {"ERA5": ERA_C, **BETA_C}
# annual-mean T2m sd (K) for band-wide vs targeted relaxation
COST = {"band-wide β=0.3": 0.014, "band-wide β=0.6": 0.028, "targeted β=0.8": 0.012, "targeted β=1.0": 0.013}


def decay_panel(ax):
    # SAM only: with 8 cases the NAM composite is too noisy to plot cleanly, and in
    # ERA5 the NAM index of individual extreme events decays in ~2 d anyway, so the
    # experiment has no discriminating power there.
    npj.panel(ax, "a", "SAM anomaly decay", dx=-0.13)
    p = PSF / "lowfreq_memory_SAM.npz"
    if not p.exists():
        ax.text(0.5, 0.5, "SAM memory run missing", ha="center", transform=ax.transAxes,
                fontsize=npj.FS_BODY)
        return
    d = np.load(p, allow_pickle=True)
    n = d["era5"].shape[0]
    top = 1.0
    for key, col, lab, lw, z in [("era5", ERA_C, "ERA5", 1.0, 4), ("trunk", TRUNK_C, "Frozen trunk only", 1.0, 3),
                                 ("dual", DUAL_C, "Trunk + slow clock", 1.4, 5)]:
        a = d[key].astype(float)
        s = np.sign(a[:, 0])[:, None]
        cc = a * s / np.abs(a[:, :1])
        c = np.nanmean(cc, 0)
        se = np.nanstd(cc, 0) / np.sqrt(n)
        x = np.arange(c.size)
        ax.fill_between(x, c - se, c + se, color=col, alpha=npj.SHADE_ALPHA, lw=0, zorder=z - 3)
        ax.plot(x, c, color=col, lw=lw, label=lab, zorder=z)
        top = max(top, float(np.nanmax((c + se)[:16])))
    ax.axhline(1 / np.e, color="0.6", lw=0.6, ls=":", zorder=0)
    ax.text(0.15, 1 / np.e + 0.02, "1/e", fontsize=npj.FS_SMALL, color="0.4", va="bottom", ha="left")
    ax.axhline(0, color="0.75", lw=0.5, zorder=0)
    ax.set_xlim(0, 15); ax.set_ylim(-0.4, np.ceil(top * 10) / 10)
    ax.set_xticks([0, 3, 6, 9, 12, 15])
    ax.set_xlabel("Days from a strong SAM anomaly")
    ax.set_ylabel("Composite SAM index (normalized)")
    ax.legend(loc="upper right", borderaxespad=0.1, handlelength=1.8)
    ax.text(1.0, 0.70, f"{n} strong-SAM cases, ±1 s.e.", transform=ax.transAxes,
            ha="right", va="top", fontsize=npj.FS_SMALL, color="0.4")


def amplitude_panel(ax):
    npj.panel(ax, "b", "NAM mode amplitude", dx=-0.25)
    names = list(AMP)
    cols = list(BETA_C.values())
    x = np.arange(len(names))
    ax.axhline(ERA_AMP, color=ERA_C, ls=":", lw=0.9, zorder=1)
    ax.text(-0.45, ERA_AMP * 1.08, f"ERA5 ({ERA_AMP:.0f})", ha="left", va="bottom",
            fontsize=npj.FS_SMALL, color=ERA_C)
    for i, (nm, c) in enumerate(zip(names, cols)):
        v = AMP[nm]
        npj.dotci(ax, i, v, color=c, ms=5.0)
        ax.annotate(f"{100 * v / ERA_AMP:.0f} %", (i, v), textcoords="offset points",
                    xytext=(0, -6), ha="center", va="top", fontsize=npj.FS_SMALL, color="0.15")
    ax.set_yscale("log"); ax.set_ylim(50, 20000)
    ax.yaxis.set_major_locator(FixedLocator([100, 1000, 10000]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_xticks(x); ax.set_xticklabels(names, linespacing=1.1)
    ax.set_ylabel("NAM-index amplitude (anomaly units)")


def autocorr_panel(ax):
    npj.panel(ax, "c", "NAM autocorrelation", dx=-0.17)
    for k, c in AC_C.items():
        lw = 1.0 if k == "ERA5" else 1.2
        ax.plot(LAGS, AC[k], "-o", color=c, lw=lw, ms=3.0, mec="white", mew=0.4, label=k,
                zorder=4 if k == "ERA5" else 5)
    ax.axhline(0, color="0.75", lw=0.5, zorder=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(LAGS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.85, 36)
    ax.set_xlabel("Lag (days)"); ax.set_ylabel("NAM-index autocorrelation")
    ax.set_ylim(-0.2, 1.08)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.64), borderaxespad=0.1,
              handlelength=1.8)


def main():
    npj.use()
    fig = npj.figure(npj.DOUBLE, height_mm=66)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.20, 0.95, 1.05], wspace=0.40,
                          left=0.065, right=0.992, top=0.912, bottom=0.215)
    decay_panel(fig.add_subplot(gs[0, 0]))
    amplitude_panel(fig.add_subplot(gs[0, 1]))
    autocorr_panel(fig.add_subplot(gs[0, 2]))
    npj.despine(*fig.axes)
    # load-bearing caveat: the relaxation projects onto observed EOFs, so the
    # pattern correlation it recovers is circular by construction.
    fig.text(0.992, 0.008, "In b and c the nudge is undone along the observed EOF1 directions, so the "
             "recovered pattern correlation is circular by construction.",
             ha="right", va="bottom", fontsize=npj.FS_SMALL, color="0.35")
    npj.save(fig, PSF / "gen_fig_annular_mechanism.png")


if __name__ == "__main__":
    main()
