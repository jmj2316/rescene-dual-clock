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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as nps
from paths import PSF, NORM_DIR

G = 9.80665
R = 6.371e6
FINAL = PSF / "ensemble_gen_cal.npz"
ANALOG = PSF / "ensemble_analog_eval.npz"
VARS = {"geopotential_500": ("Z500", "dam", 1 / (10 * G)),
        "2m_temperature": ("T2m", "K", 1.0),
        "mean_sea_level_pressure": ("MSLP", "hPa", 0.01)}
GEN_C, ANA_C, ERA_C = "#2166ac", "#f1a340", "#111111"

nps.use()
LW, MS = 1.1, 2.6          # data line width / marker size at final size


def plabel(ax, letter, title, *, dx=-0.075, dy=1.03, gap=0.05):
    """nps.panel with the letter/title gap widened for narrow panels."""
    nps.panel(ax, letter, dx=dx, dy=dy)
    ax.text(dx + gap, dy, title, transform=ax.transAxes, fontsize=nps.FS_TITLE,
            va="bottom", ha="left", color="0.15")


def zspec(row):
    return np.abs(np.fft.rfft(row - row.mean())) ** 2


def load_common():
    zmean = float(np.mean(np.load(NORM_DIR / "normalize_mean.npz")["geopotential_500"]))
    zstd = float(np.mean(np.load(NORM_DIR / "normalize_std.npz")["geopotential_500"]))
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(nps.DOUBLE, 62 * nps.MM))
    s90 = min(90 * 4 - 1, m1.shape[0] - 1)
    P90 = np.mean([zspec(to_dam(m1[x, j])) for x in range(max(0, s90 - 20), min(m1.shape[0], s90 + 20), 2)], 0)
    a.loglog(wav[sel], Pe[sel], color=ERA_C, lw=1.4, label="ERA5")
    a.loglog(wav[sel], P90[sel], color=GEN_C, lw=1.1, label="generative member, day 90")
    a.invert_xaxis(); a.set_xlabel("zonal wavelength (km)", labelpad=2)
    a.set_ylabel("Z500 zonal power (dam²)", labelpad=2)
    nps.panel(a, "a", "45°N Z500 spectrum, day 90")
    a.legend(loc="lower left", handlelength=1.4); a.grid(True, which="both", alpha=0.22, lw=0.3)
    for name, msk, c in [("large k1–7", lo, "#4d9221"), ("mid k8–19", mid, "#f1a340"), ("small k≥20", hi, "#2166ac")]:
        r = []
        for L in leads:
            s = min(L * 4 - 1, m1.shape[0] - 1)
            P = np.mean([zspec(to_dam(m1[x, j])) for x in range(max(0, s - 20), min(m1.shape[0], s + 20), 2)], 0)
            r.append(P[msk].sum() / Pe[msk].sum())
        b.plot(leads, r, "-o", color=c, lw=LW, ms=MS, label=name)
    b.axhline(1.0, color="k", ls=":", lw=0.8, label="ERA5")
    b.set_ylim(0, 2.6); b.set_xlabel("forecast lead (days)", labelpad=2)
    b.set_ylabel("power / ERA5", labelpad=2)
    nps.panel(b, "b", "power by scale band vs lead")
    b.set_xticks(leads); b.set_xticklabels([str(L) for L in leads])
    b.legend(loc="lower left", handlelength=1.4, ncol=2, columnspacing=0.9)
    for ax in (a, b):
        ax.tick_params(length=1.8, pad=1.5)
    nps.despine(a, b)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.0)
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


def fig_calibration(S):
    fig, axes = plt.subplots(1, 3, figsize=(nps.DOUBLE, 56 * nps.MM))
    ax = axes[0]
    for vk, c in zip(VARS, ["#2166ac", "#4d9221", "#762a83"]):
        s = S[vk]; ax.plot(s["leads"], s["ss"], "-o", color=c, lw=LW, ms=MS, label=s["lab"])
    ax.axhline(1.0, color="k", ls=":", lw=0.8, label="calibrated")
    ax.set_ylim(0, 2.6); ax.set_xscale("log"); ax.set_xticks([1, 3, 7, 14, 30, 60, 90]); ax.set_xticklabels([1, 3, 7, 14, 30, 60, 90])
    ax.set_xlabel("forecast lead (days)", labelpad=2); ax.set_ylabel("spread / ens-mean RMSE", labelpad=2)
    plabel(ax, "a", "spread–skill ratio", gap=0.085)
    ax.legend(ncol=2, columnspacing=0.9, handlelength=1.4, loc="upper right")
    ax = axes[1]
    for vk, c in zip(VARS, ["#2166ac", "#4d9221", "#762a83"]):
        s = S[vk]; ax.plot(s["leads"], np.array(s["crps"]) / max(s["crps"][-1], 1e-9), "-o", color=c, lw=LW, ms=MS, label=s["lab"])
    ax.set_xscale("log"); ax.set_xticks([1, 3, 7, 14, 30, 60, 90]); ax.set_xticklabels([1, 3, 7, 14, 30, 60, 90])
    ax.set_xlabel("forecast lead (days)", labelpad=2); ax.set_ylabel("CRPS (normalised to day 90)", labelpad=2)
    plabel(ax, "b", "CRPS saturates (no drift)", gap=0.085)
    ax.legend(ncol=3, columnspacing=0.8, handlelength=1.2, loc="upper right")
    ax = axes[2]
    s = S["geopotential_500"]; M = s["M"]; wdt = 0.28
    for i, (L, c) in enumerate(zip([7, 30, 90], ["#c6dbef", "#6baed6", "#2166ac"])):
        if L in s["ranks"]:
            ax.bar(np.arange(M + 1) + i * wdt, s["ranks"][L], width=wdt, color=c, label=f"{L} d")
    ax.axhline(1.0 / (M + 1), color="k", ls=":", lw=0.8)
    rt = np.arange(0, M + 1, 2)
    ax.set_xticks(rt + wdt); ax.set_xticklabels([str(int(r)) for r in rt])
    ax.set_xlabel("rank of truth among members", labelpad=2); ax.set_ylabel("frequency", labelpad=2)
    ax.set_ylim(0, 0.128)
    plabel(ax, "c", "Z500 rank histogram", gap=0.085)
    ax.legend(ncol=3, columnspacing=0.8, handlelength=1.0, loc="upper right")
    for a in axes:
        a.tick_params(length=1.8, pad=1.5)
    nps.despine(*axes)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.8)
    nps.save(fig, PSF / "phase2_calibration.png")


def fig_stability(S, d, zstd):
    fig, (a, b) = plt.subplots(1, 2, figsize=(nps.DOUBLE, 58 * nps.MM))
    for vk, c in zip(VARS, ["#2166ac", "#4d9221", "#762a83"]):
        s = S[vk]; r = np.array(s["rmse"]); a.plot(s["leads"], r / r[-1], "-o", color=c, lw=LW, ms=MS, label=f'{s["lab"]}')
    a.axhline(1.0, color="k", ls=":", lw=0.8)
    a.set_xscale("log"); a.set_xticks([1, 3, 7, 14, 30, 60, 90]); a.set_xticklabels([1, 3, 7, 14, 30, 60, 90])
    a.set_ylim(0, 1.6); a.set_xlabel("forecast lead (days)", labelpad=2)
    a.set_ylabel("ens-mean RMSE (rel. day 90)", labelpad=2)
    plabel(a, "a", "error saturates — no divergence")
    a.legend(ncol=3, columnspacing=0.9, handlelength=1.4, loc="lower right")
    m1 = d["member1_z500"]; n = m1.shape[0]
    days = np.arange(1, n + 1) / 4.0
    sd = np.array([m1[i].std() for i in range(0, n, 4)])
    b.plot(days[::4], sd, color=GEN_C, lw=LW, label="generative member")
    b.axhline(1.0, color="k", ls=":", lw=0.8, label="initial magnitude")
    b.set_ylim(0, 2.0); b.set_xlabel("lead (days)", labelpad=2)
    b.set_ylabel("Z500 field σ (normalised units)", labelpad=2)
    plabel(b, "b", "field magnitude stays bounded")
    b.legend(loc="upper right", handlelength=1.4)
    for ax in (a, b):
        ax.tick_params(length=1.8, pad=1.5)
    nps.despine(a, b)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.0)
    nps.save(fig, PSF / "phase2_stability.png")


def fig_ablation(zmean, zstd, Pe):
    to_dam = lambda zn: (zn * zstd + zmean) / (10 * G)
    k, lo, mid, hi = band_masks(Pe.size)
    seq = [("CNN head", "ensemble_generative.npz"),
           ("CNN + fixes", "ensemble_generative_v3.npz"),
           ("spectral, learned env.", "ensemble_generative_spec.npz"),
           ("+ ERA5-fixed env.", "ensemble_generative_spec2.npz"),
           ("+ AR(1)", "ensemble_gen_ar09.npz"),
           ("+ large-scale only", "ensemble_gen_k20.npz"),
           ("+ calibration (final)", "ensemble_gen_cal.npz")]
    labs, vals = [], []
    for lab, f in seq:
        p = PSF / f
        if not p.exists(): continue
        d = np.load(p, allow_pickle=True); m1 = d["member1_z500"]
        lat = np.linspace(-90, 90, m1.shape[1]); j = int(np.argmin(np.abs(lat - 45)))
        s = min(30 * 4 - 1, m1.shape[0] - 1)
        P = np.mean([zspec(to_dam(m1[x, j])) for x in range(max(0, s - 20), min(m1.shape[0], s + 20), 2)], 0)
        labs.append(lab); vals.append(P[hi].sum() / Pe[hi].sum())
    fig, ax = plt.subplots(figsize=(nps.ONE_HALF, 74 * nps.MM))
    cols = ["#b2182b" if v > 5 else ("#f1a340" if v > 2 else "#2166ac") for v in vals]
    ax.bar(range(len(vals)), vals, color=cols, width=0.7)
    ax.axhline(1.0, color="k", ls=":", lw=0.8, label="ERA5 (target)")
    ax.set_yscale("log"); ax.set_ylim(0.3, 400)
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=25, ha="right")
    ax.set_xlim(-0.7, len(labs) - 0.3)
    ax.set_ylabel("k ≥ 20 Z500 power / ERA5", labelpad=2)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.18, f"{v:.1f}×", ha="center", fontsize=nps.FS_SMALL, fontweight="bold")
    plabel(ax, "a", "small-scale power at day 30, across attempts", dx=-0.10, gap=0.05)
    ax.legend(loc="upper right", handlelength=1.4)
    ax.tick_params(length=1.8, pad=1.5)
    nps.despine(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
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
