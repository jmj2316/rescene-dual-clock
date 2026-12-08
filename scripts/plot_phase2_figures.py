#!/usr/bin/env python3
"""Phase-2 (learned generative residual) result figures.

  P1 spectral realism   — 45N Z500 spectrum at day 90 + per-band power vs lead
  P2 calibration        — spread/skill, CRPS, rank histograms (3 fields)
  P3 stability          — ens-mean RMSE & field magnitude vs lead (no blow-up)
  P4 what fixed it      — small-scale power across the attempt sequence

Reads ensemble_gen_cal.npz (final) and the earlier attempts for P4.

Drawn at true final size (Nature Portfolio 180 mm double / 120 mm 1.5 column) —
see scripts/npj_style.py.
"""
from __future__ import annotations
from pathlib import Path
import math
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as nps

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import NORM_DIR, PSF  # noqa
NORM = NORM_DIR
G = 9.80665
R = 6.371e6
FINAL = PSF / "ensemble_gen_cal.npz"
ANALOG = PSF / "ensemble_analog_eval.npz"
VARS = {"geopotential_500": ("Z500", "dam", 1 / (10 * G)),
        "2m_temperature": ("T2m", "K", 1.0),
        "mean_sea_level_pressure": ("MSLP", "hPa", 0.01)}
# one color per system (npj_style): every curve here is the generative system (vermilion);
# where one panel separates fields or scale bands of it, they are shades of vermilion with
# distinct markers. ERA5 is black; neutral reference lines are dark gray.
GEN_C, ERA_C = nps.GEN, nps.ERA
REF_C = "0.35"


def _mix(c, f):
    """Shade of color c: f > 0 mixes toward white, f < 0 toward black."""
    from matplotlib.colors import to_rgb
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * f) if f >= 0 else tuple(r * (1 + f))


GEN_DARK, GEN_PALE = _mix(nps.GEN, -0.45), _mix(nps.GEN, 0.42)
# fields (panel a of the stability figure, calibration figure) and scale bands (spectral figure)
# same shades as main Figs. 3b and 5a: fields Z500 dark, T2m mid, MSLP light; bands light (planetary) to dark (small)
VAR_STYLE = {"geopotential_500": ("#A63A00", "o"), "2m_temperature": ("#D55E00", "s"),
             "mean_sea_level_pressure": ("#F4A582", "^")}
BAND_STYLE = [("$k$ 1–7", "#F4B183", "o"), ("$k$ 8–19", "#E07B39", "s"),
              ("$k\\geq$20", "#A63A00", "^")]
LEADS_LOG = [1, 3, 7, 14, 30, 60, 90]

nps.use()
LW, MS = 1.0, 3.0          # data line width / marker size at final size


def _lead_axis(ax, ticks=LEADS_LOG):
    ax.set_xscale("log")
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Forecast lead (days)")


def _anchor(fig):
    """Pin the saved width to the figure width (183 mm or 120 mm).

    nps.save crops with bbox_inches="tight", pad_inches=0.02; an invisible full-width rule inset
    by exactly that pad keeps the crop at the true column width, so nothing is rescaled in print.
    """
    pad = 0.02 / fig.get_figwidth()
    fig.add_artist(plt.Line2D([pad, 1.0 - pad], [0.5, 0.5], transform=fig.transFigure, color="none", lw=0))


def zspec(row):
    return np.abs(np.fft.rfft(row - row.mean())) ** 2


def load_common():
    zmean = float(np.mean(np.load(NORM / "normalize_mean.npz")["geopotential_500"]))
    zstd = float(np.mean(np.load(NORM / "normalize_std.npz")["geopotential_500"]))
    era = np.load(PSF / "nam_sam_eof_cache_v2_10y.npz", allow_pickle=True)
    ez = era["era_z"].astype(np.float64); ej = int(np.argmin(np.abs(era["lat"] - 45)))
    Pe = np.mean([zspec(ez[i, ej]) for i in range(0, ez.shape[0], 20)], axis=0)
    return zmean, zstd, ez, Pe, float(np.mean(ez.std(0)))


def band_masks(n):
    k = np.arange(n)
    return k, (k >= 1) & (k < 8), (k >= 8) & (k < 20), k >= 20


def fig_spectral(d, zmean, zstd, Pe):
    to_dam = lambda zn: (zn * zstd + zmean) / (10 * G)
    m1 = d["member1_z500"]; lat = np.linspace(-90, 90, m1.shape[1]); j = int(np.argmin(np.abs(lat - 45)))
    k, lo, mid, hi = band_masks(Pe.size)
    circ = 2 * np.pi * R * np.cos(np.deg2rad(45.0)) / 1000.0
    wav = np.full_like(k, np.nan, float); wav[1:] = circ / k[1:]; sel = k >= 1
    leads = [7, 14, 30, 60, 90]
    fig = nps.figure(nps.DOUBLE, height_mm=60)
    a = fig.add_axes([0.075, 0.165, 0.395, 0.735])
    b = fig.add_axes([0.585, 0.165, 0.405, 0.735])
    s90 = min(90 * 4 - 1, m1.shape[0] - 1)
    P90 = np.mean([zspec(to_dam(m1[x, j])) for x in range(max(0, s90 - 20), min(m1.shape[0], s90 + 20), 2)], 0)

    # a: spectrum. ERA5 thin black reference, the generative member on top.
    a.loglog(wav[sel], Pe[sel], color=ERA_C, lw=0.8, label="ERA5 (annual mean)", zorder=2)
    a.loglog(wav[sel], P90[sel], color=GEN_C, lw=1.0, label="Generative member, day 90", zorder=3)
    a.set_xlim(circ * 1.12, circ / k[-1] / 1.12)          # inverted: long waves on the left
    a.set_xticks([20000, 10000, 5000, 2000, 1000, 500])
    a.set_xticklabels(["20,000", "10,000", "5,000", "2,000", "1,000", "500"])
    a.set_ylim(1e-2, 1e7)
    a.set_yticks([10.0 ** e for e in range(-2, 7, 2)])
    for axis in (a.xaxis, a.yaxis):
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    # the scale bands of panel b, marked on the wavelength axis
    tr = matplotlib.transforms.blended_transform_factory(a.transData, a.transAxes)
    for kb in (8, 20):
        a.axvline(circ / kb, color="0.6", lw=0.4, ls=(0, (2, 2)), zorder=1)
    for kc, s in [(np.sqrt(1 * 8), "$k$ 1–7"), (np.sqrt(8 * 20), "$k$ 8–19"), (np.sqrt(20 * k[-1]), r"$k\geq$20")]:
        a.text(circ / kc, 0.965, s, transform=tr, ha="center", va="top", fontsize=nps.FS_SMALL, color="0.35")
    a.set_xlabel("Zonal wavelength (km)")
    a.set_ylabel("Z500 zonal power (dam$^{2}$)")
    # white, frameless legend box so the band rule passes under it
    leg = a.legend(loc="lower left", frameon=True, framealpha=1.0, facecolor="white", edgecolor="none",
                   borderpad=0.2)
    leg.set_zorder(5)
    nps.panel(a, "a", "45° N Z500 spectrum at day 90", dx=-0.135, dy=1.04)

    # b: band power against lead, relative to the annual-mean ERA5 spectrum
    for (name, c, mk), msk in zip(BAND_STYLE, (lo, mid, hi)):
        r = []
        for L in leads:
            s = min(L * 4 - 1, m1.shape[0] - 1)
            P = np.mean([zspec(to_dam(m1[x, j])) for x in range(max(0, s - 20), min(m1.shape[0], s + 20), 2)], 0)
            r.append(P[msk].sum() / Pe[msk].sum())
        b.plot(leads, r, "-", marker=mk, color=c, lw=LW, ms=MS, mec="white", mew=0.4, label=name, zorder=3)
    b.axhline(1.0, color=ERA_C, ls=":", lw=0.7, label="ERA5", zorder=1)
    b.set_xlim(3, 94); b.set_ylim(0, 3.0)
    b.set_xticks(leads); b.set_xticklabels([str(L) for L in leads])
    b.set_xlabel("Forecast lead (days)")
    b.set_ylabel("Power relative to annual-mean ERA5")
    b.legend(loc="upper left", ncol=2)
    nps.panel(b, "b", "Power by scale band", dx=-0.13, dy=1.04)
    _anchor(fig)
    nps.save(fig, PSF / "phase2_spectral_realism.png")


def stats(d):
    std_full = d["norm_std"]; names = list(d["track_names"]); tidx = d["track_idx"]
    nlat = d["members_geopotential_500_7d"].shape[-2]
    w = np.cos(np.deg2rad(np.linspace(-90, 90, nlat))); w /= w.mean(); w = w[:, None]
    leads = [L for L in [1, 3, 7, 14, 30, 60, 90] if f"members_geopotential_500_{L}d" in d]
    out = {}
    for vk, (lab, unit, uf) in VARS.items():
        ch = int(tidx[names.index(vk)]); conv = float(np.mean(std_full[ch])) * uf
        ss, rm, cr, ranks = [], [], [], {}
        for L in leads:
            if f"truth_{vk}_{L}d" not in d: continue
            mem = d[f"members_{vk}_{L}d"].astype(np.float64); tru = d[f"truth_{vk}_{L}d"].astype(np.float64)
            M = mem.shape[0]; em = mem.mean(0)
            sp = math.sqrt((mem.var(0) * w).mean()); sk = math.sqrt((((em - tru) ** 2) * w).mean())
            ss.append(sp / max(sk, 1e-9)); rm.append(sk * conv)
            t1 = np.mean(np.abs(mem - tru[None]), 0); dd = np.abs(mem[:, None] - mem[None]).mean((0, 1))
            cr.append(float(((t1 - 0.5 * dd) * w).mean()) * conv)
            if L in (7, 30, 90):
                ys, xs = np.meshgrid(np.arange(0, tru.shape[0], 3), np.arange(0, tru.shape[1], 3), indexing="ij")
                rr = (mem[:, ys, xs].reshape(M, -1) < tru[ys, xs].reshape(-1)[None]).sum(0)
                ranks[L] = np.bincount(rr, minlength=M + 1) / rr.size
        out[vk] = dict(lab=lab, unit=unit, leads=leads, ss=ss, rmse=rm, crps=cr, ranks=ranks, M=M)
    return out


def _var_lines(ax, S, key, *, rel_last=False):
    """One line per field, all the generative ensemble (shades of vermilion, distinct markers)."""
    for vk, (c, mk) in VAR_STYLE.items():
        s = S[vk]; y = np.array(s[key], float)
        if rel_last:
            y = y / max(y[-1], 1e-9)
        ax.plot(s["leads"], y, "-", marker=mk, color=c, lw=LW, ms=MS, mec="white", mew=0.4,
                label=s["lab"], zorder=3)


def fig_calibration(S):
    """Not in the paper (superseded by Fig. 5); kept in the house style."""
    fig = nps.figure(nps.DOUBLE, height_mm=56)
    axes = [fig.add_axes([0.065 + i * 0.33, 0.17, 0.255, 0.72]) for i in range(3)]
    ax = axes[0]
    _var_lines(ax, S, "ss")
    ax.axhline(1.0, color=REF_C, ls=":", lw=0.7, label="Calibrated", zorder=1)
    ax.set_ylim(0, 2.6); _lead_axis(ax)
    ax.set_ylabel("Spread / ensemble-mean RMSE")
    nps.panel(ax, "a", "Spread–skill ratio", dx=-0.2, dy=1.04)
    ax.legend(ncol=2, loc="upper right")
    ax = axes[1]
    _var_lines(ax, S, "crps", rel_last=True)
    _lead_axis(ax)
    ax.set_ylabel("CRPS (normalized to day 90)")
    nps.panel(ax, "b", "CRPS", dx=-0.2, dy=1.04)
    ax.legend(ncol=3, loc="upper right")
    ax = axes[2]
    s = S["geopotential_500"]; M = s["M"]
    for L, c, mk in zip([7, 30, 90], [GEN_PALE, nps.GEN, GEN_DARK], ["^", "s", "o"]):
        if L in s["ranks"]:
            ax.plot(np.arange(M + 1), s["ranks"][L], "-", marker=mk, color=c, lw=LW, ms=MS,
                    mec="white", mew=0.4, label=f"{L} d")
    ax.axhline(1.0 / (M + 1), color=REF_C, ls=":", lw=0.7)
    ax.set_xticks(np.arange(0, M + 1, 2))
    ax.set_xlabel("Rank of ERA5 among members"); ax.set_ylabel("Frequency")
    ax.set_ylim(0, 0.128)
    nps.panel(ax, "c", "Z500 rank histogram", dx=-0.2, dy=1.04)
    ax.legend(ncol=3, loc="upper right")
    _anchor(fig)
    nps.save(fig, PSF / "phase2_calibration.png")


def fig_stability(S, d, zstd):
    fig = nps.figure(nps.DOUBLE, height_mm=56)
    a = fig.add_axes([0.07, 0.175, 0.40, 0.725])
    b = fig.add_axes([0.585, 0.175, 0.405, 0.725])
    _var_lines(a, S, "rmse", rel_last=True)
    a.axhline(1.0, color=REF_C, ls=":", lw=0.7, zorder=1)
    _lead_axis(a)
    a.set_ylim(0, 1.6)
    a.set_ylabel("RMSE relative to day 90")
    nps.panel(a, "a", "Ensemble-mean RMSE", dx=-0.125, dy=1.04)
    a.legend(ncol=3, loc="lower right")
    m1 = d["member1_z500"]; n = m1.shape[0]
    days = np.arange(1, n + 1) / 4.0
    sd = np.array([m1[i].std() for i in range(0, n, 4)])
    b.plot(days[::4], sd, color=GEN_C, lw=LW, label="Generative member", zorder=3)
    b.axhline(1.0, color=REF_C, ls=":", lw=0.7, label="Initial magnitude", zorder=1)
    b.set_xlim(0, 91); b.set_xticks([0, 15, 30, 45, 60, 75, 90])
    b.set_ylim(0, 2.0); b.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    b.set_xlabel("Forecast lead (days)")
    b.set_ylabel("Z500 field σ (normalized)")
    nps.panel(b, "b", "Z500 field σ", dx=-0.125, dy=1.04)
    b.legend(loc="upper right")
    _anchor(fig)
    nps.save(fig, PSF / "phase2_stability.png")


def fig_ablation(zmean, zstd, Pe):
    to_dam = lambda zn: (zn * zstd + zmean) / (10 * G)
    k, lo, mid, hi = band_masks(Pe.size)
    seq = [("CNN head", "ensemble_generative.npz"),
           ("CNN with fixes", "ensemble_generative_v3.npz"),
           ("spectral head, learned envelope", "ensemble_generative_spec.npz"),
           ("+ envelope fixed to ERA5", "ensemble_generative_spec2.npz"),
           ("+ AR(1)", "ensemble_gen_ar09.npz"),
           ("+ large-scale-only injection", "ensemble_gen_k20.npz"),
           ("+ amplitude calibration (final)", "ensemble_gen_cal.npz")]
    labs, vals = [], []
    for lab, f in seq:
        p = PSF / f
        if not p.exists(): continue
        d = np.load(p, allow_pickle=True); m1 = d["member1_z500"]
        lat = np.linspace(-90, 90, m1.shape[1]); j = int(np.argmin(np.abs(lat - 45)))
        s = min(30 * 4 - 1, m1.shape[0] - 1)
        P = np.mean([zspec(to_dam(m1[x, j])) for x in range(max(0, s - 20), min(m1.shape[0], s + 20), 2)], 0)
        labs.append(lab); vals.append(P[hi].sum() / Pe[hi].sum())

    # A ladder read top to bottom: each attempt is a dot on a log axis, joined to the
    # ERA5 = 1 line by a thin stem; the final configuration is the filled, larger dot.
    fig = nps.figure(nps.ONE_HALF, height_mm=52)
    ax = fig.add_axes([0.285, 0.20, 0.685, 0.745])
    y = np.arange(len(vals))[::-1].astype(float)
    if len(vals) == len(seq):
        y[2:] -= 0.35                    # small gap between the CNN and the spectral-head families
    for i, (v, yy) in enumerate(zip(vals, y)):
        final = i == len(vals) - 1
        ax.plot([1.0, v], [yy, yy], color=nps.GEN_LIGHT if not final else nps.GEN, lw=0.8 if not final else 1.0,
                solid_capstyle="butt", zorder=2)
        ax.plot([v], [yy], "o", ms=4.6 if final else 3.6, mfc=nps.GEN if final else "white",
                mec=nps.GEN, mew=0.8, zorder=4)
        ax.text(v * 1.22, yy, f"{v:.0f}×" if v >= 30 else f"{v:.1f}×", va="center", ha="left",
                fontsize=nps.FS_SMALL, color=nps.GEN if final else "0.2")
    ax.axvline(1.0, color=ERA_C, lw=0.7, zorder=1)
    ax.text(1.0, y[0] + 0.92, "ERA5", ha="center", va="bottom", fontsize=nps.FS_SMALL, color=ERA_C)
    ax.set_xscale("log"); ax.set_xlim(0.7, 400)
    ax.set_xticks([1, 3, 10, 30, 100, 300]); ax.set_xticklabels(["1", "3", "10", "30", "100", "300"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(y[-1] - 0.6, y[0] + 0.9)
    ax.set_yticks(y); ax.set_yticklabels(labs)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Z500 power at $k\\geq$20, day 30, relative to ERA5")
    _anchor(fig)
    nps.save(fig, PSF / "phase2_ablation.png")


def main():
    zmean, zstd, ez, Pe, era_spread = load_common()
    d = np.load(FINAL, allow_pickle=True)
    fig_spectral(d, zmean, zstd, Pe)
    S = stats(d)
    fig_calibration(S)
    fig_stability(S, d, zstd)
    fig_ablation(zmean, zstd, Pe)


if __name__ == "__main__":
    main()
