#!/usr/bin/env python3
"""Generate an MSLP spatial-variability data cache: Rescene 10y free-run vs ERA5.

This is the MSLP (mean_sea_level_pressure, the standard storm-track variable)
analogue of the existing Z500 cache
    .../paper_style_figures/nam_sam_eof_cache_v2_10y.npz
which was produced by the same rollout machinery (plot_dual_nam_sam_eof.py /
run_dual_multiyear_drift.py). Keys/shapes are kept identical in spirit so the
same variability-map plotting code can add an MSLP row.

Two parts:
  1) Rescene 10-year free AR rollout from IC test/2022_0000.h5, pad from ckpt
     (geo_cyclic). 10y = 14600 6h steps. Every 4th step (daily) the DENORMALIZED
     global MSLP field (variable index 3, units Pa) is saved as float32, plus the
     day-of-year. Includes the t=0 initial field, giving 1 + 14600/4 = 3651 maps.
     -> dual_mslp (~3651,120,240), dual_doy (~3651,)
  2) ERA5 MSLP truth for years 2010-2019 (matching the Z500 cache's ERA5 period):
     daily 00Z files (file_idx % 4 == 0) across whatever split dirs exist. Truth is
     read directly from get_data_given_path (already physical Pa) -- no denorm.
     -> era_mslp (M,120,240), era_doy (M,)

IMPORTANT (comparability, not a bug): lead_hours is NOT reset during the long free
rollout -- it grows to ~87600h over 10y, far outside the <=240h training range.
This exactly replicates run_dual_multiyear_drift.py and the sibling long-rollout
scripts that produced the existing Z500 cache, so the MSLP cache stays comparable.

Output:
  .../paper_style_figures/mslp_variability_cache_10y.npz
with keys: dual_mslp, era_mslp, dual_doy, era_doy, lat, lon, + scalar metadata
(dual_ic, n_years, era_years, pad_mode).
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from glob import glob
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torchvision.transforms import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_DIR, NORM_DIR, RUN_DIR  # noqa

from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES
from stormer.data.iterative_dataset import get_data_given_path
from stormer.models.hub.rescene_longterm import ResceneSimulator
from train_rescene_longterm import _doy_from_file_idx, _parse_stem, load_frozen_trunk
from infer_rescene_longterm import _build_train_index, _doy_clim_norm

STEPS_PER_YEAR = 1460  # 365 * 4 @ 6h
DATA_FREQ = 6


def resolve_era5_files(root_dir: str, years: List[int]) -> Tuple[List[str], List[int]]:
    """Collect 00Z daily files (file_idx % 4 == 0) for each requested year across all
    split dirs (train/val/test). Returns (paths_sorted_by_year_then_idx, years_found)."""
    paths: List[str] = []
    years_found: List[int] = []
    for y in years:
        found = []
        for split in ("train", "val", "test"):
            found.extend(glob(os.path.join(root_dir, split, f"{y}_*.h5")))
        if not found:
            print(f"[era5] WARNING: no files for year {y}; skipping", flush=True)
            continue
        daily = []
        for p in found:
            _, fi = _parse_stem(p)
            if fi % 4 == 0:
                daily.append((fi, p))
        daily.sort()
        paths.extend([p for _, p in daily])
        years_found.append(y)
    return paths, years_found


def load_era5_mslp(paths: List[str], jt_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (T,H,W) MSLP in physical Pa and DOY array. Truth is used directly from
    get_data_given_path (physical units) -- NO mean/std applied, matching the diurnal
    stage's treatment of truth in analyze_rescene_variability_maps.py."""
    fields = []
    doys = []
    for i, p in enumerate(paths):
        raw = get_data_given_path(p, [jt_name])[0]  # (H,W) physical Pa
        fields.append(raw.astype(np.float32))
        _, fi = _parse_stem(p)
        doys.append(float(_doy_from_file_idx(fi)))
        if (i + 1) % 500 == 0 or i == 0:
            print(f"  ERA5 MSLP load {i+1}/{len(paths)}", flush=True)
    return np.stack(fields, axis=0), np.asarray(doys, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--slow_ckpt",
        default=str(RUN_DIR / "best.pt"),
    )
    ap.add_argument("--ema_pth", default=DEFAULT_EMA050)
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--norm_dir", default=str(NORM_DIR))
    ap.add_argument("--split", default="test")
    ap.add_argument("--ic", default="2022_0000.h5")
    ap.add_argument("--n_years", type=int, default=10)
    ap.add_argument("--sample_every", type=int, default=4, help="daily sample stride")
    ap.add_argument(
        "--era5_years", default="2010,2011,2012,2013,2014,2015,2016,2017,2018,2019"
    )
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ckpt_dir = Path(args.slow_ckpt).resolve().parent
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_dir / "paper_style_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device.startswith("cuda") and device.type != "cuda":
        print("[warn] cuda requested but not available; falling back to cpu", flush=True)

    variables = list(MODEL_VARIABLES)
    jt = variables.index("mean_sea_level_pressure")  # index 3, units Pa
    print(f"[vars] mean_sea_level_pressure index={jt}", flush=True)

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
    w_lat = np.cos(np.deg2rad(lat)).astype(np.float64)
    w2 = (w_lat / (w_lat.sum() * lon.size))[:, None]  # area-weight for global-mean printouts

    # ------------------------------------------------------------------
    # Part 2 (cheap, numpy-only): ERA5 MSLP truth 2010-2019
    # ------------------------------------------------------------------
    era_years_req = [int(x) for x in args.era5_years.split(",") if x.strip()]
    print(f"=== ERA5 MSLP daily years={era_years_req} ===", flush=True)
    era_paths, era_years_used = resolve_era5_files(args.root_dir, era_years_req)
    print(f"  n_files={len(era_paths)} years_used={era_years_used}", flush=True)
    era_mslp, era_doy = load_era5_mslp(era_paths, "mean_sea_level_pressure")
    print(f"  era_mslp={era_mslp.shape} mean={era_mslp.mean():.1f}Pa", flush=True)

    # ------------------------------------------------------------------
    # Part 1 (GPU): Rescene 10y free rollout, daily denormalized MSLP
    # ------------------------------------------------------------------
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
    print(f"loaded {args.slow_ckpt} pad_mode={pad_mode} device={device}", flush=True)

    train_index = _build_train_index(os.path.join(args.root_dir, "train"))
    ic_path = os.path.join(args.root_dir, args.split, args.ic)
    year0, fi0 = _parse_stem(ic_path)
    # clim calendar length: prefer 1460; fall back to max idx+1 in a train year
    sample_year = next(iter(train_index))
    cal_len = max(train_index[sample_year].keys()) + 1
    if cal_len < 1400:
        cal_len = STEPS_PER_YEAR
    print(f"[clim] calendar_len={cal_len}", flush=True)

    n_steps = int(args.n_years * STEPS_PER_YEAR)
    x = transform(torch.tensor(get_data_given_path(ic_path, variables)).float()).unsqueeze(0).to(device)
    doy0 = torch.tensor([float(_doy_from_file_idx(fi0))], device=device)

    dual_fields = []
    dual_doys = []
    # t=0 initial denormalized MSLP field
    phys0 = (x[0, jt].cpu().numpy() * std[jt] + mean[jt]).astype(np.float32)
    dual_fields.append(phys0)
    dual_doys.append(float(doy0.item()))

    clim_cache: Dict[int, torch.Tensor] = {}

    def clim_for_step(step: int) -> torch.Tensor:
        # cycle file_idx for clim across years (replicates run_dual_multiyear_drift.py)
        fi = (fi0 + step) % cal_len
        if fi not in clim_cache:
            clim_cache[fi] = _doy_clim_norm(
                train_index, fi, variables, transform, exclude_year=year0
            )
        return clim_cache[fi]

    print(f"[free-run] IC={args.ic} n_years={args.n_years} n_steps={n_steps}", flush=True)
    with torch.no_grad():
        for t in range(n_steps):
            # NOTE: lead_hours grows unbounded (no reset) -- replicates the existing
            # long-rollout behavior for comparability with the Z500 cache.
            lead = torch.tensor([float((t + 1) * DATA_FREQ)], device=device)
            doy = ((doy0 - 1.0 + (t + 1) * DATA_FREQ / 24.0) % 365.25) + 1.0
            clim = clim_for_step(t + 1).unsqueeze(0).to(device)
            x, _ = model.step(x, variables, doy=doy, lead_hours=lead, clim=clim, interval_hours=float(DATA_FREQ))
            step = t + 1
            if step % args.sample_every == 0 or step == n_steps:
                phys = (x[0, jt].cpu().numpy() * std[jt] + mean[jt]).astype(np.float32)
                dual_fields.append(phys)
                dual_doys.append(float(doy.item()))
            if step % (STEPS_PER_YEAR // 2) == 0 or step == n_steps:
                gm = float(np.sum(dual_fields[-1].astype(np.float64) * w2))
                print(
                    f"  step={step}/{n_steps} year~{step/STEPS_PER_YEAR:.2f} "
                    f"lead={step*DATA_FREQ}h mslp_gm={gm:.1f}Pa",
                    flush=True,
                )

    dual_mslp = np.stack(dual_fields, axis=0).astype(np.float32)
    dual_doy = np.asarray(dual_doys, dtype=np.float64)
    print(f"[free-run] dual_mslp={dual_mslp.shape} mean={dual_mslp.mean():.1f}Pa", flush=True)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    npz_path = out_dir / "mslp_variability_cache_10y.npz"
    np.savez_compressed(
        npz_path,
        dual_mslp=dual_mslp,
        era_mslp=era_mslp,
        dual_doy=dual_doy,
        era_doy=era_doy,
        lat=lat,
        lon=lon,
        pad_mode=np.array(pad_mode),
        dual_ic=np.array(args.ic),
        n_years=np.array(args.n_years),
        era_years=np.array(era_years_used),
    )
    print(
        f"wrote {npz_path}\n"
        f"  dual_mslp={dual_mslp.shape} era_mslp={era_mslp.shape} "
        f"dual_doy={dual_doy.shape} era_doy={era_doy.shape}\n"
        f"  era_years={era_years_used} pad_mode={pad_mode}",
        flush=True,
    )


if __name__ == "__main__":
    main()
