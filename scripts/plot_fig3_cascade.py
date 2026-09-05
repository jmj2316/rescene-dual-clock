#!/usr/bin/env python3
"""Figure 3 — the cascade: inferred from the spectrum, then measured in the budget.

Two levels of the same claim, read top to bottom.

  INDIRECT (a, b)  the generative perturbation is spectrally cut at k = 20, yet a
                   free 90-day member carries realistic Z500 power at k >= 20.
                   Something downstream of the cut is making small scales.

  DIRECT   (c-f)   the per-step budget says what. Decomposing each 6-hour step
                   into frozen trunk + slow clock + perturbation and measuring the
                   Z500 energy tendency band by band: above k = 40 the frozen
                   trunk supplies 28x more energy than the perturbation, and its
                   FRACTIONAL growth rate T(k)/E(k) is 247x larger at the grid
                   scale than at planetary scales. A uniform amplifier would give
                   a flat T(k)/E(k); this is scale-selective transfer.

Sources merged here (unmodified, still standalone):
    scripts/plot_phase2_figures.py :: fig_spectral   -> panels a, b
    scripts/plot_spectral_flux.py  :: main           -> panels c, d, e, f

Drawn at the Nature Portfolio double-column width (180 mm) as a 3x2 block, so the
type sizes in npj_style are the sizes that reach the page.
"""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj
from paths import PSF, NORM_DIR


FLUX_NPZ = PSF / "spectral_flux.npz"
FINAL = PSF / "ensemble_gen_cal.npz"
ERA_CACHE = PSF / "nam_sam_eof_cache_v2_10y.npz"

G = 9.80665
R = 6.371e6

# same palette as both parents, so the merged figure stays consistent with them
C = {"trunk": "#2166ac", "slow": "#b2182b", "pert": "#f1a340", "total": "0.35"}
GEN_C, ERA_C = "#2166ac", "#111111"
BAND_C = {"lo": "#4d9221", "mid": "#f1a340", "hi": "#2166ac"}

BOX = dict(boxstyle="round,pad=0.22", fc="white", ec="0.6", lw=0.4)
LW, MS = 1.1, 2.6


# ----------------------------------------------------------------- data loading
def zspec(row):
    return np.abs(np.fft.rfft(row - row.mean())) ** 2


def band_masks(n):
    k = np.arange(n)
    return k, (k >= 1) & (k < 8), (k >= 8) & (k < 20), k >= 20


def load_realism():
    """Panels a, b — identical to plot_phase2_figures.load_common + fig_spectral."""
    zmean = float(np.mean(np.load(NORM_DIR / "normalize_mean.npz")["geopotential_500"]))
    zstd = float(np.mean(np.load(NORM_DIR / "normalize_std.npz")["geopotential_500"]))
    era = np.load(ERA_CACHE, allow_pickle=True)
    ez = era["era_z"].astype(np.float64)
    ej = int(np.argmin(np.abs(era["lat"] - 45)))
    Pe = np.mean([zspec(ez[i, ej]) for i in range(0, ez.shape[0], 20)], axis=0)
    d = np.load(FINAL, allow_pickle=True)
    return zmean, zstd, Pe, d


def load_flux():
    d = np.load(FLUX_NPZ, allow_pickle=True)
    k = d["k"].astype(float)
    T = {t: d[f"T_{t}"].astype(float) for t in ("trunk", "slow", "pert", "total")}
    return d, k, T, float(d["pert_kcut"])


# --------------------------------------------------------------------- panels
def panel_a_spectrum(ax, m1, j, zmean, zstd, Pe):
    """45N Z500 zonal spectrum of a day-90 member vs ERA5."""
    to_dam = lambda zn: (zn * zstd + zmean) / (10 * G)
    k = np.arange(Pe.size)
    circ = 2 * np.pi * R * np.cos(np.deg2rad(45.0)) / 1000.0
    wav = np.full_like(k, np.nan, float)
    wav[1:] = circ / k[1:]
    sel = k >= 1
    s90 = min(90 * 4 - 1, m1.shape[0] - 1)
    P90 = np.mean([zspec(to_dam(m1[x, j]))
                   for x in range(max(0, s90 - 20), min(m1.shape[0], s90 + 20), 2)], 0)
    ax.loglog(wav[sel], Pe[sel], color=ERA_C, lw=1.3, label="ERA5")
    ax.loglog(wav[sel], P90[sel], color=GEN_C, lw=1.0,
              label="generative member, day 90")
    ax.invert_xaxis()
    ax.set_xlabel("zonal wavelength (km)", labelpad=2)
    ax.set_ylabel("Z500 zonal power (dam²)", labelpad=2)
    ax.grid(True, which="both", alpha=0.22, lw=0.3)
    ax.legend(loc="lower left", handlelength=1.4, fontsize=npj.FS_SMALL,
              borderpad=0.2, borderaxespad=0.25)
    npj.panel(ax, "a", "45°N Z500 spectrum, day 90")


def panel_b_bands(ax, m1, j, zmean, zstd, Pe):
    """Band-resolved power / ERA5 vs forecast lead."""
    to_dam = lambda zn: (zn * zstd + zmean) / (10 * G)
    _, lo, mid, hi = band_masks(Pe.size)
    leads = [7, 14, 30, 60, 90]
    for name, msk, c in [("large k1–7", lo, BAND_C["lo"]),
                         ("mid k8–19", mid, BAND_C["mid"]),
                         ("small k≥20", hi, BAND_C["hi"])]:
        r = []
        for L in leads:
            s = min(L * 4 - 1, m1.shape[0] - 1)
            P = np.mean([zspec(to_dam(m1[x, j]))
                         for x in range(max(0, s - 20), min(m1.shape[0], s + 20), 2)], 0)
            r.append(P[msk].sum() / Pe[msk].sum())
        ax.plot(leads, r, "-o", color=c, lw=LW, ms=MS, label=name)
    ax.axhline(1.0, color="k", ls=":", lw=0.8, label="ERA5")
    ax.set_ylim(0, 3.05)              # headroom so the legend never sits on a line
    ax.set_xlabel("forecast lead (days)", labelpad=2)
    ax.set_ylabel("power / ERA5", labelpad=2)
    ax.set_xticks(leads)
    ax.set_xticklabels([str(L) for L in leads])
    ax.legend(loc="upper left", handlelength=1.3, ncol=2, columnspacing=0.8,
              fontsize=npj.FS_SMALL, borderpad=0.15, borderaxespad=0.25)
    npj.panel(ax, "b", "power by scale band vs lead")


def panel_c_budget(ax, k, T, kcut):
    """Per-band energy tendency of trunk / slow clock / perturbation."""
    sel = k >= 1
    for t, lab in [("trunk", "frozen trunk (dynamics), +"),
                   ("slow", "slow clock (damping), −"),
                   ("pert", "generative perturbation, +")]:
        ax.plot(k[sel], np.abs(T[t][sel]), color=C[t], lw=1.0, label=lab)
    ax.axvline(kcut, color="0.45", ls="--", lw=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    # floor two decades below the lowest curve, so the lower-left legend clears the
    # high-k tails; ceiling leaves room for the "perturbation cut" label
    ax.set_ylim(6e1, 1.2e10)
    ax.text(kcut * 1.15, 8e9, "perturbation\ncut", fontsize=npj.FS_SMALL,
            color="0.4", va="top", linespacing=1.15)
    ax.set_xlabel("total wavenumber $k$", labelpad=2)
    ax.set_ylabel("|Z500 energy tendency|\n(m² s⁻² per 6 h)", labelpad=2)
    ax.legend(loc="lower left", fontsize=npj.FS_SMALL, borderpad=0.15,
              borderaxespad=0.25, handlelength=1.3)
    npj.panel(ax, "c", "spectral energy budget of one step")


def panel_d_abovecut(ax, k, T):
    """Trunk vs |perturbation| above the cut — the decisive comparison."""
    hi = k >= 25
    kt, tt = k[hi], T["trunk"][hi]
    neg = tt <= 0
    ax.plot(kt, np.where(neg, np.nan, tt), color=C["trunk"], lw=1.1,
            label="frozen trunk (source)")
    if neg.any():       # a couple of bins are weakly negative; show them, don't hide them
        ax.plot(kt[neg], np.abs(tt[neg]), "o", mfc="none", mec=C["trunk"], ms=3.2,
                mew=0.8, label="trunk, sign reversed")
    ax.plot(kt, np.abs(T["pert"][hi]), color=C["pert"], lw=1.1, label="|perturbation|")
    ax.set_yscale("log")
    # floor well below the lowest |perturbation| bin, so the lower-left legend
    # sits in genuinely empty space rather than under the orange tail
    ax.set_ylim(6e1, 1e7)
    ax.set_xlabel("total wavenumber $k$", labelpad=2)
    ax.set_ylabel("energy tendency\n(m² s⁻² per 6 h)", labelpad=2)
    ax.legend(loc="lower left", fontsize=npj.FS_SMALL, borderpad=0.15,
              borderaxespad=0.25, handlelength=1.3)
    npj.panel(ax, "d", "above the perturbation cut")


def panel_e_growth(ax, d, k, T):
    """Trunk fractional growth T(k)/E(k) by band, band-integrated (per-k is noisy)."""
    bands4 = [(1, 7, "k 1–7\nplanetary"), (8, 19, "k 8–19\nsynoptic"),
              (20, 39, "k 20–39\nmeso"), (40, 60, "k 40–60\ngrid")]
    E = d["T_base"].astype(float)
    gr = [T["trunk"][(k >= a_) & (k <= b_)].sum() / E[(k >= a_) & (k <= b_)].sum()
          for a_, b_, _ in bands4]
    ax.bar(range(4), gr, color=C["trunk"], width=0.58)
    # the dashed reference stops short of the right edge so its label sits in clear space
    ax.plot([-0.5, 3.42], [gr[0], gr[0]], color="0.45", ls="--", lw=0.7)
    ax.set_xlim(-0.55, 4.75)
    ax.text(3.55, gr[0], "uniform-\namplifier\nreference", fontsize=npj.FS_SMALL,
            color="0.45", ha="left", va="center", linespacing=1.15)
    ax.set_yscale("log")
    # floor a decade below the planetary bar, so the three-line reference label can
    # sit centred on the dashed line without running into the x tick labels
    ax.set_ylim(2e-4, 8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([n for *_, n in bands4], fontsize=npj.FS_SMALL, linespacing=1.1)
    ax.set_ylabel("trunk fractional growth\n$T(k)/E(k)$ (per 6 h)", labelpad=2)
    for i, v in enumerate(gr):
        ax.text(i, v * 1.30, f"{v:.3f}", ha="center", va="bottom",
                fontsize=npj.FS_SMALL, fontweight="bold")
    ax.text(0.015, 0.975, f"grid scale grows\n{gr[3] / gr[0]:.0f}× faster\nthan planetary",
            transform=ax.transAxes, ha="left", va="top", fontsize=npj.FS_SMALL,
            fontweight="bold", linespacing=1.15, bbox=BOX)
    npj.panel(ax, "e", "scale-selective growth")
    return gr


def panel_f_bandtotals(ax, k, T):
    """Band totals for the three terms, with the k >= 40 trunk/|pert| callout."""
    bands = [(1, 7, "k 1–7"), (8, 19, "k 8–19"), (20, 39, "k 20–39"), (40, 60, "k 40–60")]
    x = np.arange(len(bands))
    wd = 0.24
    for i, (t, lab) in enumerate([("trunk", "trunk"), ("slow", "slow clock"),
                                  ("pert", "perturbation")]):
        vals = [T[t][(k >= a) & (k <= b)].sum() for a, b, _ in bands]
        ax.bar(x + i * wd, vals, width=wd, color=C[t], label=lab)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_yscale("symlog", linthresh=1e5)
    # extra negative headroom: the k 1-7 slow-clock bar (-7.4e9) otherwise runs
    # straight into the axis floor
    ax.set_ylim(-6e10, 2e10)
    ax.set_xticks(x + wd)
    ax.set_xticklabels([n for *_, n in bands], fontsize=npj.FS_SMALL)
    ax.set_ylabel("band total\n(m² s⁻² per 6 h)", labelpad=2)
    # legend sits in the title band, above the data, so no bar is ever covered
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.005), ncol=3,
              fontsize=npj.FS_SMALL, borderpad=0.12, columnspacing=0.8,
              handlelength=0.9, handletextpad=0.35)
    npj.panel(ax, "f", "budget by band")

    r = T["trunk"][k >= 40].sum() / max(abs(T["pert"][k >= 40].sum()), 1e-30)
    # top-RIGHT: the tall bars (both signs) are all in the k 1-7 / k 8-19 groups on
    # the left, and the right half above ~1e9 is empty — directly over the k >= 40
    # group the callout refers to. The bottom strip is not usable: the k 1-7 slow
    # clock bar runs almost to the axis floor.
    ax.text(0.975, 0.945, f"k ≥ 40:  trunk / |pert| = {r:.0f}×", transform=ax.transAxes,
            ha="right", va="top", fontsize=npj.FS_SMALL, fontweight="bold", bbox=BOX)
    return r, bands


# ----------------------------------------------------------------------- main
def main():
    npj.use()
    zmean, zstd, Pe, dgen = load_realism()
    dflux, k, T, kcut = load_flux()

    m1 = dgen["member1_z500"]
    lat = np.linspace(-90, 90, m1.shape[1])
    j = int(np.argmin(np.abs(lat - 45)))

    # 180 x 168 mm: six ~72 x 38 mm panels in a 3 (rows) x 2 (cols) block.
    # 3x2 rather than 2x3: the log-log spectrum in a and the four two-line band
    # labels in e both need horizontal room, which a 2-column grid gives them
    # (~72 mm/panel) and a 3-column grid does not (~46 mm/panel).
    fig = npj.figure(npj.DOUBLE, height_mm=168)
    gs = fig.add_gridspec(3, 2, left=0.085, right=0.985, top=0.955, bottom=0.075,
                          wspace=0.30, hspace=0.45)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])

    # --- indirect evidence: realistic small-scale power despite the k = 20 cut
    panel_a_spectrum(ax_a, m1, j, zmean, zstd, Pe)
    panel_b_bands(ax_b, m1, j, zmean, zstd, Pe)

    # --- direct measurement: where that small-scale energy comes from
    panel_c_budget(ax_c, k, T, kcut)
    panel_d_abovecut(ax_d, k, T)
    gr = panel_e_growth(ax_e, dflux, k, T)
    r, bands = panel_f_bandtotals(ax_f, k, T)

    for ax in fig.axes:
        ax.tick_params(length=1.8, pad=1.5)
    npj.despine(*fig.axes)


    npj.save(fig, PSF / "gen_fig3_cascade.png")

    for a, b, nm in bands:
        m = (k >= a) & (k <= b)
        print(f"  {nm:8s} trunk {T['trunk'][m].sum():+.3e}  slow {T['slow'][m].sum():+.3e}  "
              f"pert {T['pert'][m].sum():+.3e}  net {T['total'][m].sum():+.3e}")
    print(f"  k>=40 trunk/|pert| ratio = {r:.0f}")
    print(f"  T/E by band = " + ", ".join(f"{v:.3f}" for v in gr)
          + f"   grid/planetary = {gr[3] / gr[0]:.0f}x")


if __name__ == "__main__":
    main()
