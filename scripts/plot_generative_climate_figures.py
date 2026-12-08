#!/usr/bin/env python3
"""Regenerate the climate figures from the GENERATIVE 10-year free run.

Reads gen_climate_cache_10y.npz (gen_z / gen_mslp / gen_t2m daily, member 0 of a
generative ensemble) and the ERA5 caches, and produces:

  seasonal globes  seasonal-mean Z500 (DJF/MAM/JJA/SON), generative vs ERA5
  variability      daily sigma of Z500 and MSLP, generative vs ERA5
  stability        global-mean T2m over 10 years + annual means (drift)
  NAM/SAM          leading EOFs, generative vs ERA5

Everything is drawn at true final journal size (npj_style): 183 mm double column
or 120 mm 1.5 column, <= 170 mm tall, 6-7 pt type, bold lower-case panel letters.
Hemispheric maps are polar stereographic views cut at 20 degrees latitude, filled
contours on discrete levels with a horizontal color bar under the map rows.
Each figure is written as a 400 dpi PNG plus a vector PDF.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import PSF  # noqa
GEN = PSF / "gen_climate_cache_10y.npz"
ERA_Z = PSF / "nam_sam_eof_cache_v2_10y.npz"
ERA_M = PSF / "mslp_variability_cache_10y.npz"
G = 9.80665
GEN_C, ERA_C = npj.GEN, npj.ERA

npj.use()
SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}
_MS = np.array([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])


def label(ax, letter, title="", *, dx=-0.05, dy=1.02, gap_mm=2.8):
    """Bold panel letter with an optional short title a fixed gap to its right.

    npj_style.panel offsets the title by a fixed axes fraction, which collides with
    the letter on narrow panels; this keeps the gap constant in millimetres.
    """
    npj.panel(ax, letter, dx=dx, dy=dy)
    if title:
        w_in = ax.get_position().width * ax.figure.get_size_inches()[0]
        ax.text(dx + (gap_mm * npj.MM) / w_in, dy, title, transform=ax.transAxes,
                fontsize=npj.FS_TITLE, va="bottom", ha="left", color="0.15")


def month_of_doy(doy):
    return np.searchsorted(_MS, np.asarray(doy), side="right")


def areaw(nlat):
    w = np.cos(np.deg2rad(np.linspace(-90, 90, nlat))); return (w / w.mean())[:, None]


def cyclic(arr, lon):
    """Append the first longitude column so contour/pcolormesh has no seam at 0."""
    return np.concatenate([arr, arr[:, :1]], axis=1), np.concatenate([lon, [lon[0] + 360.0]])


def seasonal_means(field, doy):
    m = month_of_doy(doy); out = {}
    for s, mm in SEASONS.items():
        sel = np.isin(m, mm)
        out[s] = field[sel].mean(0) if sel.any() else None
    return out


# --------------------------------------------------------------------------
# seasonal globes
# --------------------------------------------------------------------------
def compute_seasonal(gz, gdoy, ez, edoy):
    return seasonal_means(gz / (10 * G), gdoy), seasonal_means(ez, edoy)


_CIRCLE = mpath.Path(np.column_stack([np.sin(np.linspace(0, 2 * np.pi, 361)),
                                      np.cos(np.linspace(0, 2 * np.pi, 361))]) * 0.5 + 0.5)


def polar_axes(fig, spec, north=True, edge=20.0):
    """A round polar-stereographic map cut at `edge` degrees latitude."""
    proj = ccrs.NorthPolarStereo(central_longitude=0) if north else ccrs.SouthPolarStereo(central_longitude=0)
    ax = fig.add_subplot(spec, projection=proj)
    ax.set_extent([-180, 180, edge, 90] if north else [-180, 180, -90, -edge], ccrs.PlateCarree())
    ax.set_boundary(_CIRCLE, transform=ax.transAxes)
    ax.spines["geo"].set_linewidth(0.4)
    return ax


def polar_contourf(ax, lon, lat, field, lev, cmap, extend="both"):
    """Filled contours on discrete levels (cyclic in longitude) plus thin coastlines."""
    f, lon_c = add_cyclic_point(np.asarray(field), coord=np.asarray(lon))
    lon2, lat2 = np.meshgrid(lon_c, np.asarray(lat))
    # contour in map coordinates: the generative pole row is not constant in longitude, and
    # reprojecting lat-lon contour polygons through the pole leaves unfilled holes
    xy = ax.projection.transform_points(ccrs.PlateCarree(), lon2, lat2)
    cs = ax.contourf(xy[..., 0], xy[..., 1], np.asarray(f), levels=lev, cmap=cmap, extend=extend,
                     transform=ax.projection)
    npj.coast(ax)
    return cs


def row_label(ax, text, color):
    ax.text(-0.07, 0.5, text, transform=ax.transAxes, rotation=90, va="center", ha="center",
            fontsize=npj.FS_BODY, fontweight="bold", color=color)


def draw_seasonal(gs_, es_, lat, lon):
    fig = npj.figure(npj.DOUBLE, height_mm=104)
    gs = fig.add_gridspec(2, 4, left=0.032, right=0.995, top=0.955, bottom=0.115,
                          hspace=0.13, wspace=0.06)
    lev = npj.levels(500, 590, 18)          # 5 dam steps; the 20 N edge stays unsaturated
    m = lat >= 15.0
    letters = "abcdefgh"
    axes = []
    for i, s in enumerate(SEASONS):
        for r, (arr, tag, col) in enumerate([(es_[s], "ERA5", npj.ERA),
                                             (gs_[s], "Generative run", npj.GEN)]):
            ax = polar_axes(fig, gs[r, i], north=True)
            im = polar_contourf(ax, lon, lat[m], arr[m], lev, npj.CMAP_SEQ)
            npj.panel(ax, letters[r * 4 + i], s, dx=0.0, dy=0.94)
            if i == 0:
                row_label(ax, tag, col)
            axes.append(ax)
    npj.hbar(fig, im, axes, "Z500 (dam)", pad=0.035, height=0.016, shrink=0.42,
             ticks=np.arange(500, 591, 10), extend="both")
    npj.save(fig, PSF / "gen_fig_seasonal_globes.png")


# --------------------------------------------------------------------------
# storm-track / variability
# --------------------------------------------------------------------------
def harmonic_residual(x, doy, n_harm=3):
    t = 2 * np.pi * doy / 365.25
    A = [np.ones_like(t)]
    for h in range(1, n_harm + 1):
        A += [np.cos(h * t), np.sin(h * t)]
    A = np.stack(A, 1)
    flat = x.reshape(x.shape[0], -1)
    coef, *_ = np.linalg.lstsq(A, flat, rcond=None)
    return (flat - A @ coef).reshape(x.shape)


def compute_variability(gz, gdoy, ez, edoy, gm, gmdoy, em, emdoy):
    return (harmonic_residual(gz / (10 * G), gdoy).std(0),
            harmonic_residual(ez, edoy).std(0),
            harmonic_residual(gm / 100.0, gmdoy).std(0),
            harmonic_residual(em / 100.0, emdoy).std(0))


def draw_variability(gzs, ezs, gms, ems, lat, lon):
    w = areaw(lat.size)
    proj = ccrs.PlateCarree()
    fig = npj.figure(npj.DOUBLE, height_mm=92)
    # columns: generative map | ERA5 map | scatter; the colorbar is hung in the gap
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 0.78],
                          hspace=0.34, wspace=0.40, left=0.055, right=0.985,
                          top=0.925, bottom=0.095)
    rows = [(gzs, ezs, "Z500", "dam", 16, "ab", "c"),
            (gms, ems, "MSLP", "hPa", 14, "de", "f")]
    for r, (gg, ee, lab, unit, vmx, maplets, sclet) in enumerate(rows):
        for c, (arr, tag) in enumerate([(gg, "generative"), (ee, "ERA5")]):
            ax = fig.add_subplot(gs[r, c], projection=proj)
            ax.set_global(); ax.coastlines(linewidth=0.25, color="0.9"); ax.set_aspect("auto")
            ac, lonc = cyclic(arr, lon)
            lon2, lat2 = np.meshgrid(lonc, lat)
            im = ax.pcolormesh(lon2, lat2, ac, transform=proj, cmap="viridis",
                               vmin=0, vmax=vmx, shading="auto")
            label(ax, maplets[c], tag, dx=-0.02, dy=1.04)
            if c == 0:
                ax.text(-0.10, 0.5, f"{lab} daily $\\sigma$", transform=ax.transAxes,
                        rotation=90, va="center", ha="center", fontsize=npj.FS_BODY,
                        fontweight="bold")
            else:
                p = ax.get_position()      # colorbar hung just right of the ERA5 map
                cax = fig.add_axes([p.x1 + 0.012, p.y0, 0.009, p.height])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.set_title(unit, fontsize=npj.FS_SMALL, pad=2.0)
        cb.ax.tick_params(labelsize=npj.FS_SMALL, length=1.8, pad=1.5)
        cb.outline.set_linewidth(0.4)

        ax = fig.add_subplot(gs[r, 2])
        sl = slice(None, None, 3)
        ax.scatter(ee[sl, sl].ravel(), gg[sl, sl].ravel(), s=1.2, alpha=0.25,
                   color=GEN_C, linewidths=0)
        hi = max(ee.max(), gg.max()) * 1.05
        ax.plot([0, hi], [0, hi], "k--", lw=0.7)
        num = float((w * (gg - (gg * w).mean()) * (ee - (ee * w).mean())).mean())
        den = float(np.sqrt(((w * (gg - (gg * w).mean()) ** 2).mean()) * ((w * (ee - (ee * w).mean()) ** 2).mean())))
        slope = float((gg * w).mean() / max((ee * w).mean(), 1e-9))
        ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
        ax.set_xlabel(f"ERA5 $\\sigma$ ({unit})", labelpad=1.5)
        ax.set_ylabel(f"generative $\\sigma$ ({unit})", labelpad=1.5)
        ax.tick_params(pad=1.5)
        label(ax, sclet, dx=-0.30, dy=1.04)
        ax.text(0.045, 0.955, f"pattern r = {num/den:.2f}\namplitude = {slope*100:.0f}%",
                transform=ax.transAxes, ha="left", va="top", fontsize=npj.FS_SMALL,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", lw=0.4))
        npj.despine(ax)
    npj.save(fig, PSF / "gen_fig_variability.png")


# --------------------------------------------------------------------------
# 10-year stability / drift
# --------------------------------------------------------------------------
def compute_stability(gt, lat):
    w = areaw(lat.size)
    gts = np.array([(f * w).mean() for f in gt])
    n = gts.size
    ann = np.array([gts[i * 365:(i + 1) * 365].mean() for i in range(n // 365)])
    return gts, ann


def draw_stability(gts, ann):
    yrs = np.arange(gts.size) / 365.25
    fig = npj.figure(npj.ONE_HALF, height_mm=90)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.50,
                          left=0.135, right=0.985, top=0.94, bottom=0.085)
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[1, 0])
    a.plot(yrs, gts, color=GEN_C, lw=0.4)
    a.set_ylabel("global-mean\nT2m (K)", labelpad=2)
    a.set_xlabel("simulation year", labelpad=1.5)
    a.set_xlim(0, yrs.max())
    label(a, "a", "10-year generative free run", dx=-0.125, dy=1.03)

    x = np.arange(1, len(ann) + 1)
    b.plot(x, ann, "-o", color=GEN_C, lw=1.0, ms=2.6, label="annual mean")
    if len(ann) > 2:
        z = np.polyfit(np.arange(len(ann)), ann, 1)
        b.plot(x, np.polyval(z, np.arange(len(ann))), "r-", lw=0.8,
               label=f"trend {z[0]*100:+.2f} K/100y")
    b.set_xlabel("simulation year", labelpad=1.5)
    b.set_ylabel("annual-mean\nT2m (K)", labelpad=2)
    lo, hi = float(np.min(ann)), float(np.max(ann))
    rng = hi - lo
    b.set_ylim(lo - 0.12 * rng, hi + 0.55 * rng)   # headroom for the legend
    b.legend(loc="upper right", handlelength=1.4, borderaxespad=0.2)
    label(b, "b", "annual means and drift", dx=-0.125, dy=1.03)
    for ax in (a, b):
        ax.tick_params(pad=1.5)
    npj.despine(a, b)
    npj.save(fig, PSF / "gen_fig_stability_10y.png")


# --------------------------------------------------------------------------
# NAM / SAM leading EOFs
# --------------------------------------------------------------------------
def eof1(field, doy, lat, lon, lo, hi):
    """Leading EOF of daily anomalies after removing a three-harmonic seasonal cycle (as eval_annular_modes.py)."""
    from eval_annular_modes import eof1 as _eof1
    p, pc, ev, m = _eof1(field, doy, lat, lon, lo, hi)
    return p / np.abs(p).max(), ev


MODES = [("NAM", 20, 90, 70), ("SAM", -90, -20, -70)]


def compute_eof(gz, gdoy, ez, edoy, lat, lon):
    out = {}
    for mode, lo, hi, _ in MODES:
        for fld, doy, tag in [(ez, edoy, "ERA5"), (gz / (10 * G), gdoy, "generative")]:
            out[(mode, tag)] = eof1(fld, doy, lat, lon, lo, hi)
        pe, pg = out[(mode, "ERA5")][0], out[(mode, "generative")][0]
        m = (lat >= lo) & (lat <= hi)
        w = np.cos(np.deg2rad(lat[m]))[:, None] * np.ones_like(pe)
        a_, b_ = pe - (pe * w).sum() / w.sum(), pg - (pg * w).sum() / w.sum()
        r = float((w * a_ * b_).sum() / np.sqrt((w * a_ ** 2).sum() * (w * b_ ** 2).sum()))
        out[(mode, "r")] = r
        print(f"  {mode}: EOF1 variance ERA5 {out[(mode, 'ERA5')][1]*100:.1f}%  run {out[(mode, 'generative')][1]*100:.1f}%  pattern r {r:+.2f}", flush=True)
    return out


def draw_eof(eofs, lat, lon):
    fig = npj.figure(npj.ONE_HALF, height_mm=130)
    gs = fig.add_gridspec(2, 2, left=0.05, right=0.99, top=0.948, bottom=0.10,
                          hspace=0.14, wspace=0.06)
    letters = [["a", "b"], ["c", "d"]]
    lev = npj.levels(-1.0, 1.0, 20)
    axes = []
    for c, (mode, lo, hi, clat) in enumerate(MODES):
        for r, (tag, col) in enumerate([("ERA5", npj.ERA), ("Generative run", npj.GEN)]):
            p, ev = eofs[(mode, tag if r == 0 else "generative")]
            ax = polar_axes(fig, gs[r, c], north=clat > 0)
            m = (lat >= lo) & (lat <= hi)
            im = polar_contourf(ax, lon, lat[m], p, lev, npj.CMAP_DIV, extend="neither")
            ttl = f"{mode}, EOF1 {ev*100:.0f}%" + (f", r = {eofs[(mode, 'r')]:+.2f}".replace("-", "\u2212") if r == 1 else "")
            npj.panel(ax, letters[r][c], ttl, dx=0.0, dy=1.01)
            if c == 0:
                row_label(ax, tag, col)
            axes.append(ax)
    npj.hbar(fig, im, axes, "Normalized EOF1 loading", pad=0.030, height=0.012, shrink=0.5,
             ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    npj.save(fig, PSF / "gen_fig_nam_sam.png")


def main():
    d = np.load(GEN, allow_pickle=True)
    lat = d["lat"]; lon = d["lon"]
    gz = d["gen_z"].astype(np.float64); gm = d["gen_mslp"].astype(np.float64)
    gt = d["gen_t2m"].astype(np.float64); gdoy = d["gen_doy"].astype(np.float64)
    e = np.load(ERA_Z, allow_pickle=True)
    ez = e["era_z"].astype(np.float64); edoy = e["era_doy"].astype(np.float64)
    em_ = np.load(ERA_M, allow_pickle=True)
    em = em_["era_mslp"].astype(np.float64); emdoy = em_["era_doy"].astype(np.float64)
    print(f"generative frames={gz.shape[0]} ({gz.shape[0]/365.25:.1f} y)", flush=True)

    draw_seasonal(*compute_seasonal(gz, gdoy, ez, edoy), lat, lon)
    draw_variability(*compute_variability(gz, gdoy, ez, edoy, gm, gdoy, em, emdoy), lat, lon)
    draw_stability(*compute_stability(gt, lat))
    draw_eof(compute_eof(gz, gdoy, ez, edoy, lat, lon), lat, lon)


if __name__ == "__main__":
    main()
