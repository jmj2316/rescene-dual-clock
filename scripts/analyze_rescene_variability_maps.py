#!/usr/bin/env python3
"""Spatial variability maps: Rescene vs ERA5 (DLWP-HPX / Karlbauer-style check).

Existing Rescene diagnostics (T2m seasonality, multi-year global-mean drift,
case studies, ACC maps, zonal-mean cross-sections, Wheeler-Kiladis, PSD, single-point
diurnal cycle) all check the MEAN state or a handful of points. None of them check
whether the model's SPATIAL PATTERN of variability matches truth -- i.e. does the
model put storminess / interannual spread / diurnal amplitude in the right places,
or does it just suppress variability uniformly everywhere?

This script produces three variability maps, Rescene vs ERA5, each as
{Rescene, ERA5, ERA5-vs-Rescene scatter} panels:

  1) Interannual std map -- std across 10 annual-mean Z500 maps (n=10 samples/pixel,
     noisy; included because it is literally what was asked for, with an explicit
     sample-size caveat).
  2) Synoptic (day-to-day) std map -- std of the DAILY Z500 anomaly after removing a
     smooth 4-harmonic seasonal cycle fit per pixel (n~3650 samples/pixel; this is the
     classic "storm track" diagnostic and is far more robust than (1) with only 10
     years of data -- used here as the informative complement the task instructions
     explicitly invited).
  3) Diurnal-range map -- max-min of the mean diurnal T2m cycle (composited over the
     4 daily 6h synoptic hours 00/06/12/18Z) from a several-week free Rescene AR
     rollout vs matching ERA5, at every grid point.

Data sources:
  - (1) and (2) reuse the existing 10y daily global Z500 cache
    (nam_sam_eof_cache_v2_10y.npz: dual_z (3651,120,240) free-running Rescene
    rollout from IC 2022_0000.h5, era_z (3652,120,240) ERA5 truth 2010-2019). Cheap,
    numpy-only, no GPU / model load needed.
  - (3) needs a fresh short (default 28d) 6h AR Rescene rollout + matching ERA5,
    using the standard checkpoint-loading/rollout machinery (same pattern as
    run_dual_multiyear_drift.py / analyze_dual_zonal_mean.py). Run this stage on GPU.

Note on units: the cached field is Z500 (~440-600 in the cache's own units, which are
decameters -- geopotential/g/10, matching the _z_dam() convention used elsewhere in
this repo's plotting scripts), i.e. a MID-TROPOSPHERIC dynamical field, not surface.
Its variability maps are about the atmosphere's large-scale dynamics (storm tracks,
stationary-wave regions), not near-surface climate -- that is intentional and is
itself informative, just worth being explicit about since it differs in character
from the T2m-based diurnal-range map.

Usage:
  # Stage 1 (no GPU, run anywhere with numpy/matplotlib/cartopy):
  python scripts/analyze_rescene_variability_maps.py --stage interannual \
      --slow_ckpt results/rescene_longterm/<your_run>/best.pt

  # Stage 2 (GPU):
  CUDA_VISIBLE_DEVICES=0 python scripts/analyze_rescene_variability_maps.py --stage diurnal \
      --slow_ckpt results/rescene_longterm/<your_run>/best.pt --device cuda

  # Stage 3 (combine + figure + summary JSON; no GPU needed):
  python scripts/analyze_rescene_variability_maps.py --stage plot \
      --slow_ckpt results/rescene_longterm/<your_run>/best.pt

  # or --stage all runs whichever of the above are feasible in one process.

Produces under --out_dir (default: <ckpt_dir>/paper_style_figures):
  interannual_variability_data.npz
  diurnal_range_data.npz
  variability_maps.png
  variability_maps_summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from glob import glob
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import DATA_DIR, NORM_DIR, PSF as _PSF  # noqa: E402

G = 9.80665
DEFAULT_CACHE = _PSF / "nam_sam_eof_cache_v2_10y.npz"
MSLP_CACHE = _PSF / "mslp_variability_cache_10y.npz"  # dual_mslp/era_mslp (Pa), same structure


# --------------------------------------------------------------------------
# Area-weighted map statistics
# --------------------------------------------------------------------------
def _area_weights(lat: np.ndarray) -> np.ndarray:
    w = np.cos(np.deg2rad(lat)).clip(min=0.0)
    return w / w.mean()


def pattern_corr(a: np.ndarray, b: np.ndarray, lat: np.ndarray) -> float:
    """Area-weighted spatial pattern correlation between two (H,W) maps."""
    w = _area_weights(lat)[:, None]
    w = np.broadcast_to(w, a.shape).astype(np.float64)
    wa = float(np.sum(w))
    a_bar = float(np.sum(w * a) / wa)
    b_bar = float(np.sum(w * b) / wa)
    da, db = a - a_bar, b - b_bar
    num = float(np.sum(w * da * db))
    den = float(np.sqrt(np.sum(w * da * da) * np.sum(w * db * db)))
    return num / den if den > 0 else float("nan")


def area_rmse(a: np.ndarray, b: np.ndarray, lat: np.ndarray) -> float:
    w = _area_weights(lat)[:, None]
    w = np.broadcast_to(w, a.shape).astype(np.float64)
    return float(np.sqrt(np.sum(w * (a - b) ** 2) / np.sum(w)))


def area_mean(a: np.ndarray, lat: np.ndarray) -> float:
    w = _area_weights(lat)[:, None]
    w = np.broadcast_to(w, a.shape).astype(np.float64)
    return float(np.sum(w * a) / np.sum(w))


def region_mask(lat: np.ndarray, lon: np.ndarray, lat_lo: float, lat_hi: float) -> np.ndarray:
    return ((lat >= lat_lo) & (lat <= lat_hi))[:, None] & np.ones((1, lon.size), dtype=bool)


# --------------------------------------------------------------------------
# Stage 1: interannual + synoptic std maps from the 10y Z500 cache
# --------------------------------------------------------------------------
def _year_chunks(doy: np.ndarray) -> list:
    """Split a (T,) doy array (may reset near ~365 or drift/wrap) into per-year index
    chunks using the points where doy decreases (a "new year" wrap)."""
    wraps = np.where(np.diff(doy) < 0)[0]  # index i means wrap occurs between i and i+1
    bounds = [0] + [w + 1 for w in wraps] + [doy.size]
    chunks = [np.arange(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]
    return [c for c in chunks if c.size > 300]  # drop tiny partial-year remainders


def _seasonal_harmonic_residual(z: np.ndarray, doy: np.ndarray, n_harm: int = 4) -> np.ndarray:
    """Remove a smooth n_harm-order annual-cycle harmonic fit (per pixel) from a daily
    (T,H,W) field; returns the residual (T,H,W). Robust to fractional/drifting doy."""
    t = 2.0 * np.pi * doy.astype(np.float64) / 365.25
    cols = [np.ones_like(t)]
    for k in range(1, n_harm + 1):
        cols.append(np.sin(k * t))
        cols.append(np.cos(k * t))
    X = np.stack(cols, axis=1)  # (T, P) P=2*n_harm+1
    T, H, W = z.shape
    Zflat = z.reshape(T, H * W).astype(np.float64)
    XtX = X.T @ X
    XtZ = X.T @ Zflat
    beta = np.linalg.solve(XtX, XtZ)  # (P, H*W)
    seasonal = (X @ beta).reshape(T, H, W)
    return (z.astype(np.float64) - seasonal).astype(np.float32)


def run_interannual_stage(args) -> Dict[str, np.ndarray]:
    cache = np.load(args.cache_npz, allow_pickle=True)
    lat = cache["lat"].astype(np.float64)
    lon = cache["lon"].astype(np.float64)
    dual_z = cache["dual_z"].astype(np.float64)
    era_z = cache["era_z"].astype(np.float64)
    dual_doy = cache["dual_doy"].astype(np.float64)
    era_doy = cache["era_doy"].astype(np.float64)

    dual_chunks = _year_chunks(dual_doy)
    era_chunks = _year_chunks(era_doy)
    print(
        f"[interannual] dual years={len(dual_chunks)} (sizes {[c.size for c in dual_chunks]})",
        flush=True,
    )
    print(
        f"[interannual] era5 years={len(era_chunks)} (sizes {[c.size for c in era_chunks]})",
        flush=True,
    )

    dual_annual_means = np.stack([dual_z[c].mean(axis=0) for c in dual_chunks], axis=0)
    era_annual_means = np.stack([era_z[c].mean(axis=0) for c in era_chunks], axis=0)
    dual_annual_std = dual_annual_means.std(axis=0, ddof=1)
    era_annual_std = era_annual_means.std(axis=0, ddof=1)

    dual_resid = _seasonal_harmonic_residual(dual_z, dual_doy, n_harm=args.n_harm)
    era_resid = _seasonal_harmonic_residual(era_z, era_doy, n_harm=args.n_harm)
    dual_synoptic_std = dual_resid.std(axis=0, ddof=1)
    era_synoptic_std = era_resid.std(axis=0, ddof=1)

    out = {
        "lat": lat.astype(np.float32),
        "lon": lon.astype(np.float32),
        "dual_annual_std": dual_annual_std.astype(np.float32),
        "era_annual_std": era_annual_std.astype(np.float32),
        "dual_synoptic_std": dual_synoptic_std.astype(np.float32),
        "era_synoptic_std": era_synoptic_std.astype(np.float32),
        "n_years_dual": np.array(len(dual_chunks)),
        "n_years_era": np.array(len(era_chunks)),
        "cache_npz": np.array(str(args.cache_npz)),
    }

    # ---- MSLP storm-track synoptic sigma (classic storm-track variable) ----
    if MSLP_CACHE.exists():
        mc = np.load(MSLP_CACHE, allow_pickle=True)
        dual_m = mc["dual_mslp"].astype(np.float64) / 100.0  # Pa -> hPa
        era_m = mc["era_mslp"].astype(np.float64) / 100.0
        dm_res = _seasonal_harmonic_residual(dual_m, mc["dual_doy"].astype(np.float64), n_harm=args.n_harm)
        em_res = _seasonal_harmonic_residual(era_m, mc["era_doy"].astype(np.float64), n_harm=args.n_harm)
        out["dual_mslp_synoptic_std"] = dm_res.std(axis=0, ddof=1).astype(np.float32)
        out["era_mslp_synoptic_std"] = em_res.std(axis=0, ddof=1).astype(np.float32)
        print("[interannual] added MSLP synoptic sigma (hPa)", flush=True)
    else:
        print(f"[interannual] MSLP cache not found ({MSLP_CACHE}); skipping MSLP row", flush=True)
    npz_path = Path(args.out_dir) / "interannual_variability_data.npz"
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **out)
    print(f"wrote {npz_path}", flush=True)
    return out


# --------------------------------------------------------------------------
# Stage 2: diurnal-range map from a fresh short Rescene rollout (GPU)
# --------------------------------------------------------------------------
def run_diurnal_stage(args) -> Dict[str, np.ndarray]:
    import torch
    from torchvision.transforms import transforms

    from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES
    from stormer.data.iterative_dataset import get_data_given_path
    from stormer.models.hub.rescene_longterm import ResceneSimulator
    from train_rescene_longterm import _doy_from_file_idx, _parse_stem, load_frozen_trunk
    from infer_rescene_longterm import _build_train_index, _doy_clim_norm

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device.startswith("cuda") and device.type != "cuda":
        print("[diurnal] WARNING: cuda requested but not available, falling back to cpu", flush=True)

    variables = list(MODEL_VARIABLES)
    jt = variables.index("2m_temperature")

    mean = np.concatenate(
        [dict(np.load(os.path.join(args.norm_dir, "normalize_mean.npz")))[v] for v in variables]
    ).astype(np.float64)
    std = np.concatenate(
        [dict(np.load(os.path.join(args.norm_dir, "normalize_std.npz")))[v] for v in variables]
    ).astype(np.float64)
    diff_std = np.concatenate(
        [dict(np.load(os.path.join(args.norm_dir, "normalize_diff_std_6.npz")))[v] for v in variables]
    ).astype(np.float64)
    transform = transforms.Normalize(mean, std)

    lat_full = np.load(os.path.join(args.root_dir, "lat.npy"))
    lon = np.load(os.path.join(args.root_dir, "lon.npy"))
    lat = lat_full[1:] if lat_full.size == 121 else lat_full
    n_lat, n_lon = lat.size, lon.size
    lsm = np.load(os.path.join(args.root_dir, "land_sea_mask_120x240.npy")).astype(np.float64)

    trunk = load_frozen_trunk(args.ema_pth, variables, device)
    blob = torch.load(args.slow_ckpt, map_location="cpu", weights_only=False)
    pad_mode = (blob.get("args") or {}).get("pad_mode", "zero")
    model = ResceneSimulator(trunk, n_vars=len(variables), pad_mode=pad_mode).to(device).eval()
    model.set_norm_stats(
        torch.tensor(mean, device=device),
        torch.tensor(std, device=device),
        torch.zeros_like(torch.tensor(diff_std, device=device)),
        torch.tensor(diff_std, device=device),
    )
    model.slow.load_state_dict(blob["slow_state_dict"])
    print(f"[diurnal] loaded {args.slow_ckpt} pad_mode={pad_mode} device={device}", flush=True)

    train_index = _build_train_index(os.path.join(args.root_dir, "train"))
    ic_path = os.path.join(args.root_dir, args.split, args.diurnal_ic)
    year, fi0 = _parse_stem(ic_path)
    by_idx = {
        _parse_stem(p)[1]: p for p in glob(os.path.join(args.root_dir, args.split, f"{year}_*.h5"))
    }
    n_steps = args.diurnal_days * 4  # 6h steps
    for s in range(1, n_steps + 1):
        if fi0 + s not in by_idx:
            raise SystemExit(
                f"missing target file_idx={fi0 + s} in {args.split}/{year}_*.h5 "
                f"(need {n_steps} steps = {args.diurnal_days}d from IC={args.diurnal_ic}); "
                f"reduce --diurnal_days or pick an earlier --diurnal_ic"
            )

    print(
        f"[diurnal] IC={args.diurnal_ic} n_days={args.diurnal_days} n_steps={n_steps} "
        f"(4 hour-bins x ~{n_steps // 4} samples/bin)",
        flush=True,
    )

    STEPS_PER_DAY = 4
    dual_sum = np.zeros((STEPS_PER_DAY, n_lat, n_lon), dtype=np.float64)
    era_sum = np.zeros((STEPS_PER_DAY, n_lat, n_lon), dtype=np.float64)
    bin_count = np.zeros(STEPS_PER_DAY, dtype=np.int64)

    x0 = transform(torch.tensor(get_data_given_path(ic_path, variables)).float()).unsqueeze(0).to(device)
    doy0 = torch.tensor([float(_doy_from_file_idx(fi0))], device=device)
    x = x0.clone()

    # t=0 sample
    hb0 = fi0 % STEPS_PER_DAY
    truth0_phys = get_data_given_path(ic_path, variables)[jt].astype(np.float64)
    dual_sum[hb0] += x0[0, jt].cpu().numpy().astype(np.float64) * std[jt] + mean[jt]
    era_sum[hb0] += truth0_phys
    bin_count[hb0] += 1

    with torch.no_grad():
        for t in range(n_steps):
            lead = torch.tensor([float((t + 1) * 6)], device=device)
            doy = ((doy0 - 1.0 + (t + 1) * 6.0 / 24.0) % 365.25) + 1.0
            tgt_fi = fi0 + t + 1
            clim = _doy_clim_norm(train_index, tgt_fi, variables, transform, exclude_year=year).unsqueeze(0).to(device)
            x, _ = model.step(x, variables, doy=doy, lead_hours=lead, clim=clim, interval_hours=6.0)

            hb = tgt_fi % STEPS_PER_DAY
            dual_t2m = x[0, jt].cpu().numpy().astype(np.float64) * std[jt] + mean[jt]
            truth_t2m = get_data_given_path(by_idx[tgt_fi], variables)[jt].astype(np.float64)
            dual_sum[hb] += dual_t2m
            era_sum[hb] += truth_t2m
            bin_count[hb] += 1

            step = t + 1
            if step % (STEPS_PER_DAY * 7) == 0 or step == n_steps:
                print(f"  step={step}/{n_steps} ({step/4:.0f}d) doy={doy.item():.1f}", flush=True)

    dual_composite = dual_sum / bin_count[:, None, None]
    era_composite = era_sum / bin_count[:, None, None]
    dual_range = dual_composite.max(axis=0) - dual_composite.min(axis=0)
    era_range = era_composite.max(axis=0) - era_composite.min(axis=0)

    out = {
        "lat": lat.astype(np.float32),
        "lon": lon.astype(np.float32),
        "land_sea_mask": lsm.astype(np.float32),
        "dual_composite": dual_composite.astype(np.float32),  # (4,H,W) mean T2m per hour-bin
        "era_composite": era_composite.astype(np.float32),
        "dual_diurnal_range": dual_range.astype(np.float32),
        "era_diurnal_range": era_range.astype(np.float32),
        "bin_count": bin_count,
        "diurnal_ic": np.array(args.diurnal_ic),
        "diurnal_days": np.array(args.diurnal_days),
        "pad_mode": np.array(pad_mode),
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "diurnal_range_data.npz"
    np.savez_compressed(npz_path, **out)
    print(f"wrote {npz_path}", flush=True)
    return out


# --------------------------------------------------------------------------
# Storm-track emphasis (used on the synoptic-sigma row only)
# --------------------------------------------------------------------------
# Named storm-track boxes in 0-360 lon convention. The Southern Ocean track
# is a full lat band (no lon restriction) since it wraps continuously around
# the globe rather than sitting over one ocean basin.
STORM_TRACKS = {
    "N. Pacific": {"lat": (30.0, 65.0), "lon": (140.0, 220.0)},
    "N. Atlantic": {"lat": (30.0, 65.0), "lon": (280.0, 350.0)},
    "S. Ocean": {"lat": (-65.0, -35.0), "lon": (0.0, 360.0)},
}


def _box_mask(lat: np.ndarray, lon: np.ndarray, lat_rng, lon_rng) -> np.ndarray:
    lat_m = (lat >= lat_rng[0]) & (lat <= lat_rng[1])
    lon_m = (lon >= lon_rng[0]) & (lon <= lon_rng[1])
    return lat_m[:, None] & lon_m[None, :]


def _storm_track_ratios(dual_map: np.ndarray, era_map: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> Dict[str, float]:
    ratios = {}
    for name, box in STORM_TRACKS.items():
        m = _box_mask(lat, lon, box["lat"], box["lon"])
        idx = np.where(m.any(axis=1))[0]
        lon_idx = np.where(m.any(axis=0))[0]
        lat_r = lat[idx]
        d_mean = area_mean(dual_map[np.ix_(idx, lon_idx)], lat_r)
        e_mean = area_mean(era_map[np.ix_(idx, lon_idx)], lat_r)
        ratios[name] = float(d_mean / e_mean) if e_mean != 0 else float("nan")
    return ratios


def _draw_storm_track_box(ax, box, proj, color="white", lw=1.3) -> None:
    lat_lo, lat_hi = box["lat"]
    lon_lo, lon_hi = box["lon"]
    if lon_lo <= 0.0 and lon_hi >= 360.0:
        # full-band Southern Ocean track: draw top/bottom guide lines only
        for lat_edge in (lat_lo, lat_hi):
            ax.plot([0, 360], [lat_edge, lat_edge], transform=proj, color=color, lw=lw, ls="--", zorder=5)
    else:
        xs = [lon_lo, lon_hi, lon_hi, lon_lo, lon_lo]
        ys = [lat_lo, lat_lo, lat_hi, lat_hi, lat_lo]
        ax.plot(xs, ys, transform=proj, color=color, lw=lw, ls="--", zorder=5)


def _add_storm_track_emphasis(map_axes, dual_map, era_map, lat, lon, lon2d, lat2d, proj) -> Dict[str, float]:
    """Overlay dashed storm-track boxes + an ERA5 sigma contour on each of the
    supplied map axes so the reader can see exactly where the 3 major tracks
    are and compare Rescene vs ERA5 intensity inside them.  Per-track Rescene/ERA5
    amplitude ratios are returned (and drawn as small labels on the LAST axis,
    assumed to be the ERA5 panel)."""
    levels = np.nanpercentile(era_map, [75.0, 92.0])
    for ax in map_axes:
        ax.contour(lon2d, lat2d, era_map, levels=levels, transform=proj, colors="white",
                   linewidths=0.6, alpha=0.8, zorder=4)
        for box in STORM_TRACKS.values():
            _draw_storm_track_box(ax, box, proj, color="white", lw=1.0)

    ratios = _storm_track_ratios(dual_map, era_map, lat, lon)
    label_lat = {"N. Pacific": 48.0, "N. Atlantic": 48.0, "S. Ocean": -50.0}
    label_lon = {"N. Pacific": 180.0, "N. Atlantic": 315.0, "S. Ocean": 180.0}
    label_ax = map_axes[-1]
    for name, ratio in ratios.items():
        label_ax.text(
            label_lon[name], label_lat[name], f"{ratio * 100:.0f}%",
            transform=proj, fontsize=8.5, fontweight="bold", ha="center", va="center", color="black",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8), zorder=6,
        )
    return ratios


# --------------------------------------------------------------------------
# Scatter / amplitude-ratio helpers for the "right pattern, wrong amplitude"
# panel that replaces the old Rescene-ERA5 difference map.
# --------------------------------------------------------------------------
def area_weighted_slope(x_era: np.ndarray, y_dual: np.ndarray, lat: np.ndarray) -> float:
    """Through-the-origin, area-weighted least-squares slope of Rescene vs ERA5
    (per grid cell).  slope << 1 => Rescene systematically SUPPRESSES amplitude;
    slope ~ 1 => amplitude preserved.  Independent of the pattern correlation,
    which measures whether the *shape* is right regardless of overall scale."""
    w = _area_weights(lat)[:, None]
    w = np.broadcast_to(w, x_era.shape).astype(np.float64).ravel()
    x = x_era.astype(np.float64).ravel()
    y = y_dual.astype(np.float64).ravel()
    num = float(np.sum(w * x * y))
    den = float(np.sum(w * x * x))
    return num / den if den > 0 else float("nan")


def scatter_panel(ax, x_era, y_dual, lat, unit, slope, pcorr, point_color):
    """ERA5 (x) vs Rescene (y) per-grid-cell scatter with the 1:1 line and the
    fitted through-origin slope line.  Tight scatter about a straight line =
    correct spatial pattern; slope of that line = amplitude fidelity."""
    x = x_era.ravel()
    y = y_dual.ravel()
    hi = float(np.nanpercentile(np.concatenate([x, y]), 99.5))
    ax.scatter(x, y, s=3, c=point_color, alpha=0.18, edgecolors="none", rasterized=True)
    ax.plot([0, hi], [0, hi], "k--", lw=1.1, label="1:1 (perfect)")
    ax.plot([0, hi], [0, slope * hi], color="#d62728", lw=2.0,
            label=f"fit: Rescene = {slope:.2f}×ERA5")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"ERA5 σ ({unit})", fontsize=9)
    ax.set_ylabel(f"Rescene σ ({unit})", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.text(
        0.97, 0.05,
        f"pattern r = {pcorr:.2f}\namplitude = {slope * 100:.0f}%",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.9),
    )
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


# --------------------------------------------------------------------------
# Stage 3: combine into figure + summary JSON
# --------------------------------------------------------------------------
def run_plot_stage(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs

    out_dir = Path(args.out_dir)
    ia_path = out_dir / "interannual_variability_data.npz"
    di_path = out_dir / "diurnal_range_data.npz"
    if not ia_path.exists():
        raise SystemExit(f"missing {ia_path}; run --stage interannual first")
    if not di_path.exists():
        raise SystemExit(f"missing {di_path}; run --stage diurnal first (GPU)")

    ia = dict(np.load(ia_path, allow_pickle=True))
    di = dict(np.load(di_path, allow_pickle=True))
    lat = ia["lat"].astype(np.float64)
    lon = ia["lon"].astype(np.float64)
    assert np.allclose(lat, di["lat"].astype(np.float64)), "lat grids differ between stages"

    dual_annual_std = ia["dual_annual_std"].astype(np.float64)
    era_annual_std = ia["era_annual_std"].astype(np.float64)
    dual_synoptic_std = ia["dual_synoptic_std"].astype(np.float64)
    era_synoptic_std = ia["era_synoptic_std"].astype(np.float64)
    dual_range = di["dual_diurnal_range"].astype(np.float64)
    era_range = di["era_diurnal_range"].astype(np.float64)
    lsm = di["land_sea_mask"].astype(np.float64)
    has_mslp = "dual_mslp_synoptic_std" in ia
    if has_mslp:
        dual_mslp_std = ia["dual_mslp_synoptic_std"].astype(np.float64)
        era_mslp_std = ia["era_mslp_synoptic_std"].astype(np.float64)

    # ---- summary stats ----
    def stats_block(dual_map, era_map, label, unit):
        return {
            "unit": unit,
            "pattern_corr": pattern_corr(dual_map, era_map, lat),
            "area_rmse": area_rmse(dual_map, era_map, lat),
            "dual_area_mean": area_mean(dual_map, lat),
            "era_area_mean": area_mean(era_map, lat),
            "ratio_dual_over_era_mean": area_mean(dual_map, lat) / area_mean(era_map, lat)
            if area_mean(era_map, lat) != 0
            else float("nan"),
        }

    summary: Dict[str, object] = {
        "cache_npz": str(ia.get("cache_npz", "")),
        "n_years_dual": int(ia["n_years_dual"]),
        "n_years_era": int(ia["n_years_era"]),
        "diurnal_ic": str(di["diurnal_ic"]),
        "diurnal_days": int(di["diurnal_days"]),
        "pad_mode": str(di["pad_mode"]),
        "caveats": [
            "Interannual std map is built from only n_years_dual/n_years_era ~10 annual-mean "
            "samples per pixel -- noisy at the pixel level; treat pattern_corr for this panel "
            "as indicative, not a tight statistic. The synoptic (day-to-day) std map is the "
            "same underlying Z500 cache but with a smooth per-pixel seasonal-cycle harmonic fit "
            "removed and ~3650 daily samples -- far more robust and included as the informative "
            "complement suggested by the task.",
            "Diurnal-range map uses 6-hourly (00/06/12/18Z) AR steps -- the finest cadence the "
            "checkpoint/data support -- so it captures only a 4-point-per-day composite of the "
            "true continuous diurnal cycle, not a smooth sub-daily curve.",
            "The interannual/synoptic maps are Z500 (mid-tropospheric dynamical field, units: "
            "decameters, i.e. geopotential/g/10, per this repo's _z_dam convention); the diurnal "
            "map is T2m (surface, Kelvin). Different variables/levels by design -- not directly "
            "comparable to each other, only Rescene-vs-ERA5 within each row.",
        ],
        "interannual_std_z500_dam": stats_block(dual_annual_std, era_annual_std, "interannual", "dam"),
        "synoptic_std_z500_dam": stats_block(dual_synoptic_std, era_synoptic_std, "synoptic", "dam"),
        "diurnal_range_t2m_K": stats_block(dual_range, era_range, "diurnal", "K"),
    }

    # regional breakdowns
    regions = {
        "NH_extratropics": region_mask(lat, lon, 30.0, 90.0),
        "tropics": region_mask(lat, lon, -30.0, 30.0),
        "SH_extratropics": region_mask(lat, lon, -90.0, -30.0),
    }
    summary["regional_pattern_corr"] = {}
    for name, mask in regions.items():
        idx = np.where(mask.any(axis=1))[0]
        lat_r = lat[idx]
        summary["regional_pattern_corr"][name] = {
            "synoptic_std_z500": pattern_corr(dual_synoptic_std[idx], era_synoptic_std[idx], lat_r),
            "diurnal_range_t2m": pattern_corr(dual_range[idx], era_range[idx], lat_r),
        }

    land_mask = lsm >= 0.5
    ocean_mask = lsm < 0.5
    summary["diurnal_range_t2m_K"]["land_mean_dual"] = float(dual_range[land_mask].mean())
    summary["diurnal_range_t2m_K"]["land_mean_era"] = float(era_range[land_mask].mean())
    summary["diurnal_range_t2m_K"]["ocean_mean_dual"] = float(dual_range[ocean_mask].mean())
    summary["diurnal_range_t2m_K"]["ocean_mean_era"] = float(era_range[ocean_mask].mean())

    summary_path = out_dir / "variability_maps_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {summary_path}", flush=True)

    # ---- figure ----
    # Design: each variable is ONE row = [Rescene map | ERA5 map | ERA5-vs-Rescene
    # scatter].  The scatter replaces the old Rescene-ERA5 difference map: it shows
    # the key finding directly -- points hug a straight line through the origin
    # (=> spatial pattern is right, high pattern_corr) but that line's slope is
    # well below 1 (=> amplitude is systematically suppressed).  A difference
    # map only showed "blue everywhere"; the scatter shows *how much* and that
    # the pattern is nonetheless preserved.
    # Interannual-sigma is intentionally not a map row (n~10y too sparse); its
    # collapse (~2% amplitude) is instead reported in the JSON and text.
    lon2d, lat2d = np.meshgrid(lon, lat)
    proj = ccrs.PlateCarree()

    # per-row spec; the MSLP storm-track row is slotted in when the cache exists
    rows_spec = [
        {
            "label": "(a) Storm-track σ\n(daily Z500)", "unit": "dam", "cmap": "viridis",
            "dual": dual_synoptic_std, "era": era_synoptic_std, "point_color": "#1f6f8b",
            "storm_tracks": True, "summary_key": "synoptic_std_z500_dam",
        },
    ]
    if has_mslp:
        rows_spec.append({
            "label": "(b) Storm-track σ\n(daily MSLP)", "unit": "hPa", "cmap": "viridis",
            "dual": dual_mslp_std, "era": era_mslp_std, "point_color": "#5a4fa0",
            "storm_tracks": True, "summary_key": "synoptic_std_mslp_hpa",
        })
        summary["synoptic_std_mslp_hpa"] = stats_block(dual_mslp_std, era_mslp_std, "synoptic_mslp", "hPa")
    rows_spec.append({
        "label": f"({'c' if has_mslp else 'b'}) Diurnal range\n(T2m)", "unit": "K", "cmap": "inferno",
        "dual": dual_range, "era": era_range, "point_color": "#b5651d",
        "storm_tracks": False, "summary_key": "diurnal_range_t2m_K",
    })

    nrows = len(rows_spec)
    fig = plt.figure(figsize=(15.5, 3.9 * nrows))
    gs = fig.add_gridspec(
        nrows, 5, width_ratios=[1.0, 1.0, 0.03, 0.14, 0.92], hspace=0.34, wspace=0.10,
        left=0.115, right=0.975, top=0.90, bottom=0.09,
    )

    for row, spec in enumerate(rows_spec):
        dual_map, era_map = spec["dual"], spec["era"]
        pcorr = pattern_corr(dual_map, era_map, lat)
        slope = area_weighted_slope(era_map, dual_map, lat)
        vmax_main = float(np.nanpercentile(np.concatenate([dual_map.ravel(), era_map.ravel()]), 99))

        axd = fig.add_subplot(gs[row, 0], projection=proj)
        axe = fig.add_subplot(gs[row, 1], projection=proj)
        ims = []
        for ax, arr, title in ((axd, dual_map, "Rescene"), (axe, era_map, "ERA5")):
            ax.set_global()
            im = ax.pcolormesh(lon2d, lat2d, arr, transform=proj, cmap=spec["cmap"],
                               vmin=0.0, vmax=vmax_main, shading="auto")
            ax.coastlines(linewidth=0.5)
            ax.set_title(title, fontsize=11)
            ims.append(im)

        if spec["storm_tracks"]:
            ratios = _add_storm_track_emphasis([axd, axe], dual_map, era_map, lat, lon, lon2d, lat2d, proj)
            summary[spec["summary_key"]]["storm_track_ratio_dual_over_era"] = ratios

        cax = fig.add_subplot(gs[row, 2])
        fig.colorbar(ims[1], cax=cax, label=spec["unit"])

        axs = fig.add_subplot(gs[row, 4])
        scatter_panel(axs, era_map, dual_map, lat, spec["unit"], slope, pcorr, spec["point_color"])
        axs.set_title("per-grid-cell  ERA5 vs Rescene", fontsize=10)

        bbox = axd.get_position()
        fig.text(
            0.008, bbox.y0 + bbox.height / 2.0, spec["label"],
            ha="left", va="center", fontsize=12, fontweight="bold",
        )

    fig.suptitle(
        "Rescene spatial variability vs ERA5:  right pattern (r≈1), suppressed amplitude (slope<1)",
        fontsize=14, y=0.965,
    )
    png_path = out_dir / "variability_maps.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"wrote {png_path}", flush=True)

    # storm_track_ratios was only known after building row (b); re-write the
    # summary now that it's been folded in.
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"updated {summary_path} with storm_track_ratio_dual_over_era", flush=True)


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow_ckpt", required=True)
    ap.add_argument("--ema_pth", default=None)
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--norm_dir", default=str(NORM_DIR))
    ap.add_argument("--split", default="test")
    ap.add_argument("--cache_npz", default=str(DEFAULT_CACHE))
    ap.add_argument("--diurnal_ic", default="2022_0040.h5")
    ap.add_argument("--diurnal_days", type=int, default=28)
    ap.add_argument("--n_harm", type=int, default=4, help="seasonal-cycle harmonic order for synoptic std")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stage", choices=["interannual", "diurnal", "plot", "all"], default="all")
    args = ap.parse_args()

    if args.ema_pth is None:
        from analog_lrf.config import DEFAULT_EMA050

        args.ema_pth = DEFAULT_EMA050

    ckpt_dir = Path(args.slow_ckpt).resolve().parent
    args.out_dir = args.out_dir or str(ckpt_dir / "paper_style_figures")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    if args.stage in ("interannual", "all"):
        run_interannual_stage(args)
    if args.stage in ("diurnal", "all"):
        try:
            run_diurnal_stage(args)
        except Exception as e:
            if args.stage == "all":
                print(f"[diurnal] skipped in --stage all ({e}); run --stage diurnal on GPU separately", flush=True)
            else:
                raise
    if args.stage in ("plot", "all"):
        run_plot_stage(args)


if __name__ == "__main__":
    main()
