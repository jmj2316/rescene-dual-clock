#!/usr/bin/env python3
"""Main figure 4 -- does the free-running emulator produce a realistic CLIMATE?

Three strands, merged from three previously separate figures:

  variability   daily sigma of Z500 and MSLP, generative vs ERA5 (maps + scatter).
                Variability sits in the right places (pattern r 0.89 / 0.92) with
                close to the right amplitude (126% / 130%).
                [source: plot_generative_climate_figures.py :: gen_fig_variability]
  blocking      Tibaldi-Molteni blocking frequency by longitude and by sector.
                A demanding target -- persistent, large-amplitude quasi-stationary
                ridges -- recovered at 82% of observed with the maxima in the right
                places (r 0.82), while the deterministic run makes essentially none.
                [source: plot_blocking_figure.py :: gen_fig_blocking]
  stability     global-mean T2m over the 10-year free run and its annual means,
                drift -0.70 K/100y: the climate above is not a transient.
                [source: plot_generative_climate_figures.py :: gen_fig_stability_10y]

Reads gen_climate_cache_10y.npz, nam_sam_eof_cache_v2_10y.npz and
mslp_variability_cache_10y.npz; the derived fields are memoised in
fig4_climate_cache.npz next to them so that re-drawing is instantaneous.

Drawn at true final journal size (npj_style): 180 mm double column, <= 170 mm
tall, 6-7 pt type, bold lower-case panel letters; 600 dpi PNG plus a vector PDF.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj
from paths import PSF

GEN = PSF / "gen_climate_cache_10y.npz"
ERA_Z = PSF / "nam_sam_eof_cache_v2_10y.npz"
ERA_M = PSF / "mslp_variability_cache_10y.npz"
CACHE = PSF / "fig4_climate_cache.npz"
OUT = PSF / "gen_fig4_climate.png"

G = 9.80665
GEN_C, ERA_C, DET_C = "#2166ac", "#111111", "#4d9221"
SECTORS = {"Atlantic\n60°W–30°E": (-60, 30), "Europe\n0–60°E": (0, 60),
           "Pacific\n150°E–120°W": (150, 240)}

npj.use()


# --------------------------------------------------------------------------
# shared helpers (lifted from the source scripts, unchanged in behaviour)
# --------------------------------------------------------------------------
def areaw(nlat):
    w = np.cos(np.deg2rad(np.linspace(-90, 90, nlat)))
    return (w / w.mean())[:, None]


def cyclic(arr, lon):
    """Append the first longitude column so pcolormesh has no seam at 0/360."""
    return (np.concatenate([arr, arr[:, :1]], axis=1),
            np.concatenate([lon, [lon[0] + 360.0]]))


def harmonic_residual(x, doy, n_harm=3):
    t = 2 * np.pi * doy / 365.25
    A = [np.ones_like(t)]
    for h in range(1, n_harm + 1):
        A += [np.cos(h * t), np.sin(h * t)]
    A = np.stack(A, 1)
    flat = x.reshape(x.shape[0], -1)
    coef, *_ = np.linalg.lstsq(A, flat, rcond=None)
    return (flat - A @ coef).reshape(x.shape)


def blocking(z, lat, lon, thresh=-1.0):
    """Fraction of days blocked at each longitude (Tibaldi-Molteni 2-D index)."""
    out = np.zeros(lon.size)
    for d0 in (-5.0, 0.0, 5.0):
        js = np.argmin(np.abs(lat - (40.0 + d0)))
        j0 = np.argmin(np.abs(lat - (60.0 + d0)))
        jn = np.argmin(np.abs(lat - (80.0 + d0)))
        ghgs = (z[:, j0, :] - z[:, js, :]) / (lat[j0] - lat[js])
        ghgn = (z[:, jn, :] - z[:, j0, :]) / (lat[jn] - lat[j0])
        out += ((ghgs > 0) & (ghgn < thresh)).mean(0)
    return out / 3.0


def sector_mean(freq, lon, lo, hi):
    l = lon % 360
    lo %= 360
    hi %= 360
    m = (l >= lo) & (l <= hi) if lo <= hi else ((l >= lo) | (l <= hi))
    return float(freq[m].mean())


def wpearson(gg, ee, w):
    """Area-weighted pattern correlation and amplitude ratio, as in the source."""
    ga, ea = gg - (gg * w).mean(), ee - (ee * w).mean()
    num = float((w * ga * ea).mean())
    den = float(np.sqrt((w * ga ** 2).mean() * (w * ea ** 2).mean()))
    return num / den, float((gg * w).mean() / max((ee * w).mean(), 1e-9))


# --------------------------------------------------------------------------
# compute (memoised)
# --------------------------------------------------------------------------
def compute(force=False):
    if CACHE.exists() and not force:
        d = np.load(CACHE, allow_pickle=True)
        return {k: d[k] for k in d.files}

    g = np.load(GEN, allow_pickle=True)
    lat, lon = g["lat"], g["lon"]
    gz = g["gen_z"].astype(np.float64) / (10 * G)
    gm = g["gen_mslp"].astype(np.float64) / 100.0
    gt = g["gen_t2m"].astype(np.float64)
    gdoy = g["gen_doy"].astype(np.float64)

    e = np.load(ERA_Z, allow_pickle=True)
    ez = e["era_z"].astype(np.float64)
    edoy = e["era_doy"].astype(np.float64)
    dz = e["dual_z"].astype(np.float64) if "dual_z" in e.files else None

    m = np.load(ERA_M, allow_pickle=True)
    em = m["era_mslp"].astype(np.float64) / 100.0
    emdoy = m["era_doy"].astype(np.float64)

    print(f"generative frames={gz.shape[0]} ({gz.shape[0]/365.25:.1f} y)", flush=True)

    out = dict(lat=lat, lon=lon)
    print("  variability ...", flush=True)
    out["gzs"] = harmonic_residual(gz, gdoy).std(0)
    out["ezs"] = harmonic_residual(ez, edoy).std(0)
    out["gms"] = harmonic_residual(gm, gdoy).std(0)
    out["ems"] = harmonic_residual(em, emdoy).std(0)

    print("  stability ...", flush=True)
    w = areaw(lat.size)
    gts = np.array([(f * w).mean() for f in gt])
    out["gts"] = gts
    out["ann"] = np.array([gts[i * 365:(i + 1) * 365].mean()
                           for i in range(gts.size // 365)])

    print("  blocking ...", flush=True)
    out["gb"] = blocking(gz, lat, lon)
    out["eb"] = blocking(ez, lat, lon)
    if dz is not None:
        out["db"] = blocking(dz, lat, lon)

    np.savez_compressed(CACHE, **out)
    print(f"cached -> {CACHE}", flush=True)
    return out


# --------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------
H_MM = 164.0


def _y(mm):
    """Figure fraction from a distance in mm below the top edge."""
    return 1.0 - mm / H_MM


def draw(c):
    lat, lon = c["lat"], c["lon"]
    w = areaw(lat.size)
    fig = npj.figure(npj.DOUBLE, height_mm=H_MM)

    LEFT, RIGHT = 0.075, 0.985

    # ---- block A: variability maps + scatter -----------------------------
    gsA = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 0.78],
                           left=LEFT, right=RIGHT, top=_y(5), bottom=_y(69),
                           hspace=0.50, wspace=0.42)
    proj = ccrs.PlateCarree()
    rows = [(c["gzs"], c["ezs"], "Z500", "dam", 16, "ab", "c"),
            (c["gms"], c["ems"], "MSLP", "hPa", 14, "de", "f")]
    for r, (gg, ee, name, unit, vmx, maplets, sclet) in enumerate(rows):
        cax = None
        for col, (arr, tag) in enumerate([(gg, "generative"), (ee, "ERA5")]):
            ax = fig.add_subplot(gsA[r, col], projection=proj)
            ax.set_global()
            ax.coastlines(linewidth=0.2, color="0.9")
            ax.set_aspect("auto")
            ac, lonc = cyclic(arr, lon)
            lon2, lat2 = np.meshgrid(lonc, lat)
            im = ax.pcolormesh(lon2, lat2, ac, transform=proj, cmap="viridis",
                               vmin=0, vmax=vmx, shading="auto")
            npj.panel(ax, maplets[col], tag, dx=-0.02, dy=1.05)
            if col == 0:
                ax.text(-0.105, 0.5, f"{name} daily $\\sigma$", transform=ax.transAxes,
                        rotation=90, va="center", ha="center",
                        fontsize=npj.FS_BODY, fontweight="bold")
            else:
                p = ax.get_position()   # colorbar hung in the gap, clear of the map
                cax = fig.add_axes([p.x1 + 0.016, p.y0, 0.0085, p.height])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.set_title(unit, fontsize=npj.FS_SMALL, pad=2.0)
        cb.ax.tick_params(labelsize=npj.FS_SMALL - 0.5, length=1.6, pad=1.2)
        cb.outline.set_linewidth(0.4)

        ax = fig.add_subplot(gsA[r, 2])
        sl = slice(None, None, 3)
        ax.scatter(ee[sl, sl].ravel(), gg[sl, sl].ravel(), s=0.9, alpha=0.22,
                   color=GEN_C, linewidths=0)
        hi = max(ee.max(), gg.max()) * 1.05
        ax.plot([0, hi], [0, hi], "k--", lw=0.6)
        rr, slope = wpearson(gg, ee, w)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(f"ERA5 $\\sigma$ ({unit})", labelpad=1.2)
        ax.set_ylabel(f"generative $\\sigma$ ({unit})", labelpad=1.2)
        ax.tick_params(pad=1.2)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        npj.panel(ax, sclet, dx=-0.34, dy=1.05)
        # all points sit below the 1:1 line -> the upper-left corner is empty
        ax.text(0.045, 0.955, f"pattern r = {rr:.2f}\namplitude = {slope*100:.0f}%",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=npj.FS_SMALL - 0.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.6", lw=0.4))
        npj.despine(ax)

    # ---- block B: blocking ----------------------------------------------
    eb, gb = c["eb"], c["gb"]
    db = c["db"] if "db" in c else None
    gsB = fig.add_gridspec(1, 3, width_ratios=[1.75, 1.15, 1.00],
                           left=LEFT, right=RIGHT, top=_y(84), bottom=_y(113),
                           wspace=0.42)

    axg = fig.add_subplot(gsB[0, 0])
    axg.plot(lon, 100 * eb, color=ERA_C, lw=0.9, label="ERA5")
    axg.plot(lon, 100 * gb, color=GEN_C, lw=0.9, label="generative")
    if db is not None:
        axg.plot(lon, 100 * db, color=DET_C, lw=0.8, ls="--", label="deterministic")
    axg.set_xlabel("longitude (°E)", labelpad=1.2)
    axg.set_ylabel("blocked days (%)", labelpad=2)
    axg.set_xlim(0, 360)
    axg.set_xticks(np.arange(0, 361, 60))
    ymax = 100 * max(eb.max(), gb.max())
    axg.set_ylim(-0.3, ymax * 1.34)     # a clear band above the data for the key
    npj.panel(axg, "g", "blocking frequency", dx=-0.055, dy=1.06)
    # single row above every curve; the title line is left free for the letter
    axg.legend(loc="upper center", bbox_to_anchor=(0.52, 1.03), ncol=3,
               borderaxespad=0.0, handlelength=1.2, handletextpad=0.35,
               columnspacing=0.8, fontsize=npj.FS_SMALL - 0.5)
    # sector names go at the foot of each band: the only curve down there is the
    # deterministic one, which is flat at ~0
    for lo, hi, nm, xt, ha in [(0, 60, "Euro-Atlantic", 3, "left"),
                               (150, 240, "Pacific", 195, "center")]:
        axg.axvspan(lo, hi, color="0.9", lw=0, zorder=0)
        axg.text(xt, ymax * 0.10, nm, ha=ha, va="bottom",
                 fontsize=npj.FS_SMALL - 0.5, color="0.45")

    axh = fig.add_subplot(gsB[0, 1])
    names = list(SECTORS)
    x = np.arange(len(names))
    wd = 0.26
    series = [(eb, ERA_C), (gb, GEN_C)] + ([(db, DET_C)] if db is not None else [])
    for i, (arr, col) in enumerate(series):
        vals = [100 * sector_mean(arr, lon, *SECTORS[n]) for n in names]
        axh.bar(x + i * wd, vals, width=wd, color=col, lw=0)
        for xx, v in zip(x + i * wd, vals):
            if v > 0.15:
                axh.text(xx, v + 0.12, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=npj.FS_SMALL - 1.5, color=col, rotation=90)
    axh.set_xticks(x + wd)
    axh.set_xticklabels(names, fontsize=npj.FS_SMALL - 1.0, linespacing=1.15)
    axh.set_xlim(-0.42, len(names) - 1 + 2 * wd + 0.42)
    axh.set_ylabel("blocked days (%)", labelpad=2)
    axh.set_ylim(0, max(100 * sector_mean(eb, lon, *SECTORS[n])
                        for n in names) * 1.30)
    npj.panel(axh, "h", "sector means", dx=-0.20, dy=1.06)

    axi = fig.add_subplot(gsB[0, 2])
    rb = np.corrcoef(gb, eb)[0, 1]
    ampb = gb.mean() / eb.mean()
    axi.scatter(100 * eb, 100 * gb, s=1.4, color=GEN_C, alpha=0.65, linewidths=0)
    hi = max(100 * eb.max(), 100 * gb.max()) * 1.08
    axi.plot([0, hi], [0, hi], "k--", lw=0.6)
    axi.set_xlim(0, hi)
    axi.set_ylim(0, hi)
    axi.set_aspect("equal")
    axi.set_xlabel("ERA5 (%)", labelpad=1.2)
    axi.set_ylabel("generative (%)", labelpad=1.2)
    npj.panel(axi, "i", "per longitude", dx=-0.34, dy=1.06)
    axi.text(0.045, 0.955, f"pattern r = {rb:.2f}\nfrequency = {ampb*100:.0f}%",
             transform=axi.transAxes, ha="left", va="top",
             fontsize=npj.FS_SMALL - 0.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.6", lw=0.4))

    # ---- block C: 10-year stability --------------------------------------
    gts, ann = c["gts"], c["ann"]
    gsC = fig.add_gridspec(1, 3, width_ratios=[1.75, 1.15, 1.00],
                           left=LEFT, right=RIGHT, top=_y(129), bottom=_y(157),
                           wspace=0.42)
    axj = fig.add_subplot(gsC[0, :2])
    yrs = np.arange(gts.size) / 365.25
    axj.plot(yrs, gts, color=GEN_C, lw=0.3)
    axj.set_ylabel("global-mean T2m (K)", labelpad=2)
    axj.set_xlabel("simulation year", labelpad=1.2)
    axj.set_xlim(0, yrs.max())
    axj.margins(y=0.07)
    npj.panel(axj, "j", "10-year generative free run", dx=-0.055, dy=1.06)

    axk = fig.add_subplot(gsC[0, 2])
    xa = np.arange(1, len(ann) + 1)
    axk.plot(xa, ann, "-o", color=GEN_C, lw=0.9, ms=2.2, label="annual mean")
    if len(ann) > 2:
        z = np.polyfit(np.arange(len(ann)), ann, 1)
        axk.plot(xa, np.polyval(z, np.arange(len(ann))), "r-", lw=0.8,
                 label=f"trend {z[0]*100:+.2f} K/100y")
    axk.set_xlabel("simulation year", labelpad=1.2)
    axk.set_ylabel("annual-mean T2m (K)", labelpad=2)
    lo, hi = float(np.min(ann)), float(np.max(ann))
    rng = hi - lo
    axk.set_ylim(lo - 0.15 * rng, hi + 0.60 * rng)   # headroom for the key
    axk.set_xticks([2, 4, 6, 8, 10])
    axk.legend(loc="upper right", bbox_to_anchor=(1.0, 1.05), handlelength=1.2,
               handletextpad=0.4, borderaxespad=0.0, labelspacing=0.2,
               fontsize=npj.FS_SMALL - 0.5)
    npj.panel(axk, "k", "annual means", dx=-0.34, dy=1.06)

    for a in (axg, axh, axi, axj, axk):
        a.tick_params(pad=1.2)
    npj.despine(axg, axh, axi, axj, axk)

    npj.save(fig, OUT)

    # ---- numbers for the caption ----------------------------------------
    print(f"  blocking: ERA5 {100*eb.mean():.2f}% | generative {100*gb.mean():.2f}% "
          f"({ampb*100:.0f}%) | pattern r={rb:.2f}")
    if db is not None:
        print(f"  deterministic {100*db.mean():.2f}% "
              f"({db.mean()/eb.mean()*100:.0f}%), r={np.corrcoef(db, eb)[0,1]:.2f}")
    for n in names:
        line = f"  {n.splitlines()[0]:10s}: ERA5 {100*sector_mean(eb,lon,*SECTORS[n]):5.2f}%  " \
               f"gen {100*sector_mean(gb,lon,*SECTORS[n]):5.2f}%"
        if db is not None:
            line += f"  det {100*sector_mean(db,lon,*SECTORS[n]):5.2f}%"
        print(line)
    for gg, ee, name in [(c["gzs"], c["ezs"], "Z500"), (c["gms"], c["ems"], "MSLP")]:
        rr, sl_ = wpearson(gg, ee, w)
        print(f"  {name} sigma: pattern r={rr:.2f}, amplitude={sl_*100:.0f}%")
    print(f"  drift {np.polyfit(np.arange(len(ann)), ann, 1)[0]*100:+.2f} K/100y")


def main():
    draw(compute(force="--recompute" in sys.argv))


if __name__ == "__main__":
    main()
