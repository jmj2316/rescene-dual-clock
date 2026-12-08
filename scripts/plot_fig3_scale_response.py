#!/usr/bin/env python3
"""Main Fig. 3: what the frozen operator does across scales (Ham-style Nature figure).

  a  45 N-region Z500 zonal spectrum, day 90, member vs ERA5 *of the same dates*
  b  band power relative to ERA5 of the same dates, versus lead
  c  energy-tendency budget by band (full-field energy; a description, not a flux)
  d-f  trunk-only transfer matrix M[target <- source] = response energy / injected energy
       (Z500 6 h, Z500 24 h, wind energy 24 h; cascade_intervention.py)
  g  upscale / downscale ratio of adjacent bands
  h  amplitude dependence of selected transfers (linearity check)
  i  adjacent-band transfers versus lead

Spectra use ERA5 of the dates being verified (the annual-mean reference of an earlier version mixes seasons),
two members, and the mean over the 35, 45 and 55 N rows.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import npj_style as npj
import plot_fig3_cascade as old                     # load_flux, color dict, NORM
from stormer.data.iterative_dataset import get_data_given_path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import DATA_DIR, NORM_DIR, PSF, RESULTS_DIR  # noqa
INT = RESULTS_DIR / "rescene_longterm" / "cascade_intervention"
DATA = DATA_DIR
G = 9.80665
LEADS = [7, 14, 30, 60, 90]
# band colors: one hue (this work), light to dark from planetary to small scales
CB = {"lo": "#F4B183", "mid": "#E07B39", "hi": "#A63A00"}
# transfer direction colors for the trunk-only intervention panels
DOWN, UP, STAY = npj.RAW, npj.WARM, "0.45"
TERM = {"trunk": (npj.RAW, "Frozen trunk"), "slow": (npj.DET, "Slow clock"), "pert": (npj.GEN, "Perturbation")}


def zspec(row):
    return np.abs(np.fft.rfft(row - row.mean())) ** 2


def spectra(dg):
    nm = NORM_DIR
    zmean = float(np.mean(np.load(nm / "normalize_mean.npz")["geopotential_500"]))
    zstd = float(np.mean(np.load(nm / "normalize_std.npz")["geopotential_500"]))
    to_dam = lambda zn: (zn * zstd + zmean) / (10 * G)
    lat = np.linspace(-90, 90, 120)
    rows = [int(np.argmin(np.abs(lat - l))) for l in (35, 45, 55)]
    out = {}
    for L in LEADS:
        s = min(L * 4 - 1, 359)
        Pm, Pe = [], []
        for x in range(max(0, s - 20), min(360, s + 20), 2):
            for key in ("member0_z500", "member1_z500"):
                z = to_dam(dg[key][x].astype(np.float64))
                Pm.append(np.mean([zspec(z[r]) for r in rows], 0))
            t = get_data_given_path(str(DATA / "test" / f"2022_{x + 1:04d}.h5"), ["geopotential_500"])[0].astype(np.float64) / (10 * G)
            Pe.append(np.mean([zspec(t[r]) for r in rows], 0))
        out[L] = (np.mean(Pm, 0), np.mean(Pe, 0))
    return out


def panel_spectrum(ax, sp):
    Pm, Pe = sp[90]
    m = np.arange(Pm.size)[1:]
    ax.loglog(m, Pe[1:], color=npj.ERA, lw=0.9, label="ERA5 (same dates)")
    ax.loglog(m, Pm[1:], color=npj.GEN, lw=1.2, label="Generative, day 90")
    ax.axvline(20, color="0.5", lw=0.5, ls="--")
    ax.text(22, 2e5, "Perturbation\ncut-off", fontsize=npj.FS_SMALL, color="0.35", ha="left", va="center")
    ax.set_xlabel("Zonal wavenumber"); ax.set_ylabel("Z500 power (dam$^2$)")
    ax.legend(loc="lower left", handlelength=1.2)
    npj.panel(ax, "a", "Z500 spectrum, 35–55° N", dx=-0.20)


def panel_bands(ax, sp):
    for key, (lo, hi), lab, mk in (("lo", (1, 8), "k 1–7", "o"), ("mid", (8, 20), "k 8–19", "s"), ("hi", (20, 61), "k ≥ 20", "^")):
        r = [sp[L][0][lo:hi].sum() / sp[L][1][lo:hi].sum() for L in LEADS]
        ax.plot(LEADS, r, "-", marker=mk, color=CB[key], lw=1.0, ms=3.0, label=lab)
    ax.axhline(1, color=npj.ERA, lw=0.6, ls="--")
    ax.set_xticks(LEADS); ax.set_xlabel("Lead (days)"); ax.set_ylabel("Band power relative to ERA5")
    ax.set_ylim(0, 2.0); ax.legend(loc="upper right", ncol=3, columnspacing=0.7, handlelength=1.2)
    npj.panel(ax, "b", "Band power against lead", dx=-0.20)


def panel_budget(ax, k, T):
    """Band totals of each term as |value| on a log axis; open markers are negative (energy removed)."""
    bands = [(1, 7, "1–7"), (8, 19, "8–19"), (20, 39, "20–39"), (40, 60, "40–60")]
    x = np.arange(4)
    for i, t_ in enumerate(("trunk", "slow", "pert")):
        c, lab = TERM[t_]
        v = np.array([T[t_][(k >= a) & (k <= b)].sum() for a, b, _ in bands])
        xx = x + (i - 1) * 0.2
        ax.plot(xx, np.abs(v), "-", color=c, lw=0.6, alpha=0.6, zorder=2)
        pos = v > 0
        ax.plot(xx[pos], v[pos], "o", color=c, ms=3.4, mec="white", mew=0.4, zorder=3, label=lab)
        ax.plot(xx[~pos], -v[~pos], "o", mfc="white", mec=c, mew=0.8, ms=3.2, zorder=3)
    ax.set_yscale("log"); ax.set_ylim(5e4, 5e10)
    ax.set_xticks(x); ax.set_xticklabels([n for *_, n in bands])
    ax.set_xlabel("Total wavenumber band"); ax.set_ylabel("|Tendency| (m$^2$ s$^{-2}$ per 6 h)"); ax.minorticks_off()
    ax.legend(loc="upper right", handlelength=0.8)
    ax.text(0.02, 0.03, "Open: negative", transform=ax.transAxes, fontsize=npj.FS_SMALL, color="0.35", ha="left")
    r = T["trunk"][k >= 40].sum() / max(abs(T["pert"][k >= 40].sum()), 1e-30)
    ax.text(1.5, 2.5e5, f"Trunk / perturbation = {r:.0f}\nat k ≥ 40", fontsize=npj.FS_SMALL, color="0.25", ha="center", va="bottom")
    npj.panel(ax, "c", "Energy budget of one step", dx=-0.22)


def main():
    npj.use()
    J = json.loads((INT / "summary_clean.json").read_text())
    A, LIN = J["A"], J["lin"]; B = J["meta"]["bands"]; S = J["meta"]["s_A"]; taus = J["meta"]["taus"]
    dg = np.load(PSF / "ensemble_gen_cal.npz", allow_pickle=True)
    sp = spectra(dg)
    _, k, T, _ = old.load_flux()

    fig = npj.figure(npj.DOUBLE, height_mm=170)
    rows = [(0.965, 0.775), (0.700, 0.425), (0.285, 0.075)]
    ax = {}
    for r, (top, bot) in enumerate(rows):
        g_ = fig.add_gridspec(1, 3, left=0.075, right=0.985, top=top, bottom=bot, wspace=0.50)
        for i in range(3):
            ax["abcdefghi"[3 * r + i]] = fig.add_subplot(g_[0, i])

    panel_spectrum(ax["a"], sp); panel_bands(ax["b"], sp); panel_budget(ax["c"], k, T)
    for key, (lo, hi) in (("k 1-7", (1, 8)), ("k 8-19", (8, 20)), ("k >= 20", (20, 61)), ("k 20-39", (20, 40)), ("k 40-60", (40, 61))):
        print(f"band power / ERA5 (same dates) {key:8s} " + " ".join(f"d{L}: {sp[L][0][lo:hi].sum() / sp[L][1][lo:hi].sum():.2f}" for L in LEADS))

    def mat(g, tau):
        return np.array([[A[f"{g}|tau{tau}|{s}->{t}"][0] for t in B] for s in B])

    def heat(a, g, tau, letter, title):
        M = mat(g, tau)
        im = a.imshow(M, norm=LogNorm(vmin=1e-3, vmax=10), cmap=npj.CMAP_MAT, origin="upper")
        a.set_xticks(np.arange(-0.5, 4, 1), minor=True); a.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        a.grid(which="minor", color="white", lw=0.6); a.tick_params(which="minor", length=0)
        a.set_xticks(range(4)); a.set_xticklabels([b.replace("k", "").strip() for b in B])
        a.set_yticks(range(4)); a.set_yticklabels([b.replace("k", "").strip() for b in B])
        a.set_xlabel("Target band"); a.set_ylabel("Source band")
        for sp_ in a.spines.values():
            sp_.set_visible(False)
        npj.panel(a, letter, title, dx=-0.30)
        return im

    im = heat(ax["d"], "Z500", 1, "d", "Z500, 6 h")
    heat(ax["e"], "Z500", 4, "e", "Z500, 24 h")
    heat(ax["f"], "KE500", 4, "f", "Wind energy, 24 h")

    a = ax["g"]; pairs = [(0, 1), (1, 2), (2, 3)]; lab = ["1–7 /\n8–19", "8–19 /\n20–39", "20–39 /\n40–60"]
    for gi, (g, c, nm) in enumerate((("Z500", "0.15", "Z500"), ("KE500", npj.WARM, "Wind"))):
        for ti, tau in enumerate((1, 4)):
            r = [A[f"{g}|tau{tau}|{B[j]}->{B[i]}"][0] / A[f"{g}|tau{tau}|{B[i]}->{B[j]}"][0] for i, j in pairs]
            xx = np.arange(3) + (gi * 2 + ti - 1.5) * 0.15
            if ti == 0:
                a.plot(xx, r, "o", color=c, ms=3.4, mec="white", mew=0.4, label=f"{nm}, 6 h")
            else:
                a.plot(xx, r, "o", mfc="white", mec=c, mew=0.8, ms=3.2, label=f"{nm}, 24 h")
    a.axhline(1, color="0.5", lw=0.5, ls="--"); a.set_yscale("log"); a.set_ylim(0.3, 150)
    a.set_xticks(range(3)); a.set_xticklabels(lab); a.set_ylabel("Upscale / downscale transfer")
    a.set_xlabel("Adjacent bands"); a.set_xlim(-0.5, 2.5)
    a.legend(loc="upper left", ncol=2, columnspacing=0.7, handlelength=0.8)
    npj.panel(a, "g", "Up/down asymmetry", dx=-0.24)

    a = ax["h"]
    for key, lab_, c, mk in (("k20-39->k40-60", "20–39 → 40–60 (down)", DOWN, "o"), ("k20-39->k20-39", "20–39 → 20–39 (same)", STAY, "s"),
                             ("k20-39->k8-19", "20–39 → 8–19 (up)", "#E3A8CB", "^"), ("k40-60->k1-7", "40–60 → 1–7 (up)", UP, "D")):
        v = np.array(LIN[f"Z500|tau1|{key}"]); a.plot(S, v / v[0], "-", marker=mk, color=c, lw=1.0, ms=3.0, label=lab_)
    a.axhline(1, color="0.5", lw=0.5, ls="--"); a.set_xlabel("Amplitude factor s"); a.set_ylabel("M(s) / M(0.5)")
    a.legend(loc="upper left", handlelength=1.4)
    npj.panel(a, "h", "Amplitude dependence, Z500, 6 h", dx=-0.24)

    a = ax["i"]
    for key, lab_, c, ls in (("k1-7->k8-19", "Down, 1–7 → 8–19", DOWN, "-"), ("k20-39->k40-60", "Down, 20–39 → 40–60", DOWN, "--"),
                             ("k8-19->k1-7", "Up, 8–19 → 1–7", UP, "-"), ("k40-60->k20-39", "Up, 40–60 → 20–39", UP, "--")):
        s_, t_ = key.split("->")
        a.plot([6 * t for t in taus], [A[f"Z500|tau{t}|{s_}->{t_}"][0] for t in taus], ls, color=c, marker="o", ms=2.8, lw=1.0, label=lab_)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks([6, 12, 24, 48, 120]); a.set_xticklabels(["6", "12", "24", "48", "120"])
    a.minorticks_off()
    a.set_xlabel("Lead (h)"); a.set_ylabel("Response / injected energy")
    a.legend(loc="upper left", handlelength=1.8)
    npj.panel(a, "i", "Adjacent-band transfer, Z500", dx=-0.24)

    npj.hbar(fig, im, [ax["d"], ax["e"], ax["f"]], "Response energy / injected energy", pad=0.050, height=0.008, shrink=0.45)
    npj.despine(*[ax[c] for c in "abcghi"])
    npj.save(fig, PSF / "gen_fig3_scale_response.png")


if __name__ == "__main__":
    main()
