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
  stability     global-mean T2m over a 100-year, 8-member free run and its annual
                means. The trend is statistically indistinguishable from zero, so
                the climate above is not a transient.
                [source: gen_climate_100y.npz]

Panels a-i read gen_climate_cache_10y.npz, nam_sam_eof_cache_v2_10y.npz and
mslp_variability_cache_10y.npz; the derived fields are memoized in
fig4_climate_cache.npz next to them so that re-drawing is instantaneous.
Panels j-k read gen_climate_100y.npz directly -- only the (8, 7305) global-mean
T2m array is touched, which npz serves lazily, so there is nothing to memoize.

The 100-year run supersedes the 10-year one for the stability panels ONLY: the
old -0.70 K/100y "drift" was sampling noise from regressing ten annual means.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import PSF  # noqa
GEN = PSF / "gen_climate_cache_10y.npz"
GEN100 = PSF / "gen_climate_100y.npz"
ERA_Z = PSF / "nam_sam_eof_cache_v2_10y.npz"
ERA_M = PSF / "mslp_variability_cache_10y.npz"
CACHE = PSF / "fig4_climate_cache.npz"
OUT = PSF / "gen_fig4_climate.png"

G = 9.80665
GEN_C, ERA_C, DET_C = npj.GEN, npj.ERA, npj.DET
GEN_DARK = "#8C2D04"      # annual means / trend of the generative run
SECTORS = {"Atlantic": (-60, 30), "Europe": (0, 60), "Pacific": (150, 240)}

npj.use()


# --------------------------------------------------------------------------
# shared helpers (lifted from the source scripts, unchanged in behavior)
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


def ols(x, y, alpha=0.05):
    """Least-squares slope with a two-sided (1-alpha) Student-t CI.

    Returns (slope, intercept, half-width of the slope CI, standard error of the
    fitted mean at each x).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    xb, yb = x.mean(), y.mean()
    sxx = ((x - xb) ** 2).sum()
    slope = ((x - xb) * (y - yb)).sum() / sxx
    icpt = yb - slope * xb
    resid = y - (icpt + slope * x)
    s2 = (resid ** 2).sum() / (n - 2)                 # residual variance
    se_slope = np.sqrt(s2 / sxx)
    from scipy.stats import t as _t
    tc = _t.ppf(1 - alpha / 2, n - 2)
    se_fit = np.sqrt(s2 * (1.0 / n + (x - xb) ** 2 / sxx))
    return slope, icpt, tc * se_slope, tc * se_fit


def stability_100y():
    """Global-mean T2m from the 100-year, 8-member free run (panels j, k).

    Only `gm_t2m` is read; npz decompresses per key, so the 3 GB of stored
    fields never leaves disk and this costs milliseconds.
    """
    d = np.load(GEN100, allow_pickle=True)
    gm = d["gm_t2m"].astype(np.float64)               # (member, frame)
    dt = float(d["save_every"]) * 6.0 / 24.0          # 20 x 6 h = 5 days
    n_mem, n_frm = gm.shape
    t = np.arange(n_frm) * dt / 365.25                # simulation year, 0-100
    n_yr = int(round(float(d["n_years"])))
    yr = np.minimum((t).astype(int), n_yr - 1)
    ann_m = np.stack([np.array([g[yr == y].mean() for y in range(n_yr)])
                      for g in gm])                   # (member, year)
    return dict(gm=gm, t=t, ann_m=ann_m, n_yr=n_yr, n_mem=n_mem, dt=dt)


# --------------------------------------------------------------------------
# compute (memoized)
# --------------------------------------------------------------------------
def compute(force=False):
    if CACHE.exists() and not force:
        d = np.load(CACHE, allow_pickle=True)
        return {k: d[k] for k in d.files}

    g = np.load(GEN, allow_pickle=True)
    lat, lon = g["lat"], g["lon"]
    gz = g["gen_z"].astype(np.float64) / (10 * G)
    gm = g["gen_mslp"].astype(np.float64) / 100.0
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

    # stability now comes from the 100-year run (see stability_100y), not here.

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
H_MM = 170.0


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
                           left=LEFT, right=RIGHT, top=_y(5), bottom=_y(71),
                           hspace=0.78, wspace=0.42)
    proj = ccrs.PlateCarree()
    rows = [(c["gzs"], c["ezs"], "Z500", "dam", 16, "ab", "c"),
            (c["gms"], c["ems"], "MSLP", "hPa", 14, "de", "f")]
    for r, (gg, ee, name, unit, vmx, maplets, sclet) in enumerate(rows):
        maps_row = []
        for col, (arr, tag) in enumerate([(gg, "Generative"), (ee, "ERA5")]):
            ax = fig.add_subplot(gsA[r, col], projection=ccrs.Robinson(central_longitude=180))
            im = npj.mapf(ax, lon, lat, arr, npj.levels(0, vmx, vmx // 2), cmap=npj.CMAP_SEQ, extend="max")
            maps_row.append(ax)
            npj.panel(ax, maplets[col], f"{tag}, {name} daily $\\sigma$", dx=0.0, dy=1.04)
        npj.hbar(fig, im, maps_row, f"{name} daily $\\sigma$ ({unit})", pad=0.012, height=0.008, shrink=0.55, extend="max")

        ax = fig.add_subplot(gsA[r, 2])
        sl = slice(None, None, 3)
        ax.scatter(ee[sl, sl].ravel(), gg[sl, sl].ravel(), s=0.8, alpha=0.25,
                   color=GEN_C, linewidths=0, rasterized=True)
        hi = max(ee.max(), gg.max()) * 1.05
        ax.plot([0, hi], [0, hi], "--", color="0.4", lw=0.5)
        rr, slope = wpearson(gg, ee, w)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(f"ERA5 $\\sigma$ ({unit})")
        ax.set_ylabel(f"Generative $\\sigma$ ({unit})")
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        npj.panel(ax, sclet, dx=-0.34, dy=1.05)
        # all points sit below the 1:1 line -> the upper-left corner is empty
        ax.text(0.045, 0.955, f"r = {rr:.2f}\nAmplitude {slope*100:.0f}%",
                transform=ax.transAxes, ha="left", va="top", fontsize=npj.FS_SMALL, color="0.2")
        npj.despine(ax)

    # ---- block B: blocking ----------------------------------------------
    eb, gb = c["eb"], c["gb"]
    db = c["db"] if "db" in c else None
    gsB = fig.add_gridspec(1, 3, width_ratios=[1.75, 1.15, 1.00],
                           left=LEFT, right=RIGHT, top=_y(94), bottom=_y(122),
                           wspace=0.42)

    axg = fig.add_subplot(gsB[0, 0])
    axg.plot(lon, 100 * eb, color=ERA_C, lw=0.9, label="ERA5")
    if db is not None:
        axg.plot(lon, 100 * db, color=DET_C, lw=0.9, ls="--", label="Deterministic")
    axg.plot(lon, 100 * gb, color=GEN_C, lw=1.2, label="Generative")
    axg.set_xlabel("Longitude (°E)")
    axg.set_ylabel("Blocked days (%)")
    axg.set_xlim(0, 360)
    axg.set_xticks(np.arange(0, 361, 60))
    ymax = 100 * max(eb.max(), gb.max())
    axg.set_ylim(-0.3, ymax * 1.34)     # a clear band above the data for the key
    npj.panel(axg, "g", "Blocking frequency", dx=-0.055, dy=1.06)
    # single row above every curve; the title line is left free for the letter
    axg.legend(loc="upper center", bbox_to_anchor=(0.52, 1.03), ncol=3,
               borderaxespad=0.0, handlelength=1.2, handletextpad=0.35,
               columnspacing=0.8)
    # sector names go at the foot of each band: the only curve down there is the
    # deterministic one, which is flat at ~0
    for lo, hi, nm, xt, ha in [(0, 60, "Euro-Atlantic", 3, "left"),
                               (150, 240, "Pacific", 195, "center")]:
        axg.axvspan(lo, hi, color="0.93", lw=0, zorder=0)
        axg.text(xt, ymax * 0.10, nm, ha=ha, va="bottom", fontsize=npj.FS_SMALL, color="0.4")

    axh = fig.add_subplot(gsB[0, 1])
    names = list(SECTORS)
    x = np.arange(len(names))
    series = [(eb, ERA_C, "ERA5")] + ([(db, DET_C, "Deterministic")] if db is not None else []) + [(gb, GEN_C, "Generative")]
    offs = np.linspace(-0.18, 0.18, len(series))
    for i, (arr, col, lab) in enumerate(series):
        vals = [100 * sector_mean(arr, lon, *SECTORS[n]) for n in names]
        axh.plot(x + offs[i], vals, "o", color=col, ms=3.6, mec="white", mew=0.4, label=lab, zorder=3)
    axh.set_xticks(x)
    axh.set_xticklabels(names)
    axh.set_xlim(-0.5, len(names) - 0.5)
    axh.set_ylabel("Blocked days (%)")
    axh.set_ylim(-0.3, max(100 * sector_mean(eb, lon, *SECTORS[n]) for n in names) * 1.25)
    npj.panel(axh, "h", "Sector means", dx=-0.20, dy=1.06)

    axi = fig.add_subplot(gsB[0, 2])
    rb = np.corrcoef(gb, eb)[0, 1]
    ampb = gb.mean() / eb.mean()
    axi.scatter(100 * eb, 100 * gb, s=1.4, color=GEN_C, alpha=0.7, linewidths=0)
    hi = max(100 * eb.max(), 100 * gb.max()) * 1.08
    axi.plot([0, hi], [0, hi], "--", color="0.4", lw=0.5)
    axi.set_xlim(0, hi)
    axi.set_ylim(0, hi)
    axi.set_aspect("equal")
    axi.set_xlabel("ERA5 (%)")
    axi.set_ylabel("Generative (%)")
    npj.panel(axi, "i", "Per longitude", dx=-0.34, dy=1.06)
    axi.text(0.045, 0.955, f"r = {rb:.2f}\nFrequency {ampb*100:.0f}%",
             transform=axi.transAxes, ha="left", va="top", fontsize=npj.FS_SMALL, color="0.2")

    # ---- block C: 100-year stability -------------------------------------
    s = stability_100y()
    gm, tt, ann_m, n_yr = s["gm"], s["t"], s["ann_m"], s["n_yr"]
    ann = ann_m.mean(0)                      # ensemble-mean annual means
    xa = np.arange(1, n_yr + 1)
    slope, icpt, ci, se_fit = ols(np.arange(n_yr), ann)

    gsC = fig.add_gridspec(1, 3, width_ratios=[1.75, 1.15, 1.00],
                           left=LEFT, right=RIGHT, top=_y(137), bottom=_y(164),
                           wspace=0.42)

    # panel j -- 100 seasonal cycles across ~110 mm is barely 1 mm per cycle, so
    # the raw 5-daily trace prints as a solid block and drawing the 5-daily
    # across-member fill on top of it just adds a picket-fence moire. It is
    # summarized instead as an envelope: for each year, the min and max over all
    # 8 members and all frames in that year, filled between. That single band
    # carries both the seasonal amplitude and the ensemble spread, and a
    # stationary climate is then a band of constant width about a flat center.
    axj = fig.add_subplot(gsC[0, :2])
    yr_idx = np.minimum(tt.astype(int), n_yr - 1)
    ymin = np.array([gm[:, yr_idx == y].min() for y in range(n_yr)])
    ymax = np.array([gm[:, yr_idx == y].max() for y in range(n_yr)])
    xc = xa - 0.5                                   # year centers
    axj.fill_between(xc, ymin, ymax, color=GEN_C, alpha=npj.SHADE_ALPHA, lw=0,
                     label="Annual range, 8 members")
    axj.plot(tt, gm.mean(0), color=GEN_C, lw=0.15, alpha=0.6,
             label="Ensemble mean, 5-daily")
    axj.plot(xc, ann, color=GEN_DARK, lw=1.0, label="Annual mean")
    axj.set_ylabel("Global-mean T2m (K)")
    axj.set_xlabel("Simulation year")
    axj.set_xlim(0, n_yr)
    axj.set_xticks(np.arange(0, n_yr + 1, 20))
    lo, hi = float(ymin.min()), float(ymax.max())
    axj.set_ylim(lo - 0.07 * (hi - lo), hi + 0.26 * (hi - lo))  # room for the key
    npj.panel(axj, "j", "100-year free run, 8 members",
              dx=-0.055, dy=1.06)
    leg = axj.legend(loc="upper center", bbox_to_anchor=(0.52, 1.035), ncol=3,
                     borderaxespad=0.0, handlelength=1.2, handletextpad=0.35,
                     columnspacing=0.9)
    # the 5-daily trace is drawn at 0.15 pt so 100 cycles stay separable; that
    # is invisible in a key, so the swatch is thickened on its own
    leg.legend_handles[1].set(linewidth=0.9, alpha=1.0)

    # panel k -- the same annual means, zoomed, with the least-squares trend and
    # its 95% confidence band. The claim is "no detectable drift", so the band
    # is the point; plotted as an anomaly in mK because the whole 100-year
    # spread is 0.11 K and six-digit tick labels would eat the panel.
    axk = fig.add_subplot(gsC[0, 2])
    ref = ann.mean()
    a_mk = (ann - ref) * 1e3
    fit = (icpt + slope * np.arange(n_yr) - ref) * 1e3
    axk.axhline(0, color="0.6", lw=0.4, zorder=0)
    axk.plot(xa, a_mk, color=GEN_C, lw=0.6)
    axk.fill_between(xa, fit - se_fit * 1e3, fit + se_fit * 1e3,
                     color=GEN_DARK, alpha=0.25, lw=0)
    axk.plot(xa, fit, color=GEN_DARK, lw=1.0)
    axk.set_xlabel("Simulation year")
    axk.set_ylabel("T2m anomaly (mK)")
    rng = float(a_mk.max() - a_mk.min())
    axk.set_ylim(a_mk.min() - 0.10 * rng, a_mk.max() + 0.52 * rng)  # key headroom
    axk.set_xlim(0, n_yr)
    axk.set_xticks(np.arange(0, n_yr + 1, 25))
    axk.yaxis.set_major_locator(plt.MaxNLocator(5))
    axk.text(0.03, 0.985,
             f"Trend {slope*1e5:+.0f} $\\pm$ {ci*1e5:.0f} mK per 100 yr".replace("-", "\u2212"),
             transform=axk.transAxes, ha="left", va="top", fontsize=npj.FS_SMALL, color="0.2")
    npj.panel(axk, "k", "Annual means", dx=-0.34, dy=1.06)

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
    # ---- stability statistics, recomputed from the 100-year run -----------
    x = np.arange(n_yr)
    h = n_yr // 2
    s1, _, c1, _ = ols(x[:h], ann[:h])
    s2, _, c2, _ = ols(x[h:], ann[h:])
    print(f"\n  100-year stability ({s['n_mem']} members, "
          f"{gm.shape[1]} frames every {s['dt']:.0f} d)")
    print(f"    trend (ens-mean annual means) {slope*100:+.4f} "
          f"+/- {ci*100:.4f} K/100y  (95% CI "
          f"[{(slope-ci)*100:+.4f}, {(slope+ci)*100:+.4f}])")
    print(f"    first decade mean  {ann[:10].mean():.4f} K")
    print(f"    last  decade mean  {ann[-10:].mean():.4f} K   "
          f"difference {ann[-10:].mean()-ann[:10].mean():+.4f} K")
    print(f"    first half (y1-{h})  slope {s1*100:+.4f} +/- {c1*100:.4f} K/100y")
    print(f"    second half (y{h+1}-{n_yr}) slope {s2*100:+.4f} "
          f"+/- {c2*100:.4f} K/100y")
    print(f"    annual-mean sigma  {ann.std(ddof=1):.4f} K   "
          f"range {ann.min():.3f}-{ann.max():.3f} K")
    per = [ols(x, a)[0] * 100 for a in ann_m]
    print("    per-member trends K/100y: "
          + " ".join(f"{v:+.3f}" for v in per))


def main():
    draw(compute(force="--recompute" in sys.argv))


if __name__ == "__main__":
    main()
