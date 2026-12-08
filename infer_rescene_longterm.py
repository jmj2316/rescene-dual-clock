#!/usr/bin/env python3
"""Long AR rollout compare: raw EMA-050 vs Rescene slow corrector."""

from __future__ import annotations

import argparse
import json
import os
import random
from glob import glob
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torchvision.transforms import transforms

ROOT = Path(__file__).resolve().parent
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES
from paths import DATA_DIR, NORM_DIR
from stormer.data.iterative_dataset import get_data_given_path
from stormer.models.hub.rescene_longterm import ResceneSimulator, lat_weights
from train_rescene_longterm import _doy_from_file_idx, _parse_stem, load_frozen_trunk


def _w_rmse_denorm_var(pred_2d: np.ndarray, truth_2d: np.ndarray, mean: float, std: float, w: np.ndarray) -> float:
    """Latitude-weighted RMSE for one variable in physical units."""
    p = pred_2d * std + mean
    t = truth_2d * std + mean
    return float(np.sqrt(((p - t) ** 2 * w).mean()))


def _build_train_index(train_dir: str) -> Dict[int, Dict[int, str]]:
    by_year: Dict[int, Dict[int, str]] = {}
    for p in glob(os.path.join(train_dir, "*.h5")):
        try:
            y, fi = _parse_stem(p)
        except ValueError:
            continue
        by_year.setdefault(y, {})[fi] = p
    return by_year


_CLEAN_CLIM = None


def _clean_clim():
    """Precomputed calendar climatology (scripts/build_clean_clim.py), if CLEAN_CLIM_FILE is set."""
    global _CLEAN_CLIM
    p = os.environ.get("CLEAN_CLIM_FILE")
    if not p:
        return None
    if _CLEAN_CLIM is None:
        _CLEAN_CLIM = np.load(p, mmap_mode="r")
    return _CLEAN_CLIM


def _doy_clim_norm(
    by_year: Dict[int, Dict[int, str]],
    file_idx: int,
    variables: List[str],
    transform,
    exclude_year: Optional[int] = None,
    n_pick: int = 4,
) -> torch.Tensor:
    """Mean of same calendar file_idx from other years (cheap DOY clim in norm space).

    With CLEAN_CLIM_FILE set, returns the precomputed 1979-2018 mean of that calendar slot instead
    (exclude_year / n_pick are then ignored: the file already excludes 2019 and later)."""
    cc = _clean_clim()
    if cc is not None:
        return torch.from_numpy(np.array(cc[int(file_idx) % cc.shape[0]]))
    picks = []
    years = [y for y in by_year if y != exclude_year]
    random.shuffle(years)
    for y in years:
        mp = by_year[y]
        path = None
        for off in range(0, 8):
            for cand in (file_idx + off, file_idx - off):
                if cand in mp:
                    path = mp[cand]
                    break
            if path is not None:
                break
        if path is None:
            continue
        picks.append(transform(torch.tensor(get_data_given_path(path, variables)).float()))
        if len(picks) >= n_pick:
            break
    if not picks:
        raise RuntimeError(f"no clim samples for file_idx={file_idx}")
    return torch.stack(picks, dim=0).mean(dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ema_pth", default=DEFAULT_EMA050)
    ap.add_argument("--slow_ckpt", required=True)
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--norm_dir", default=str(NORM_DIR))
    ap.add_argument("--split", default="test")
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--lead_hours", type=int, nargs="+", default=[72, 168, 336])
    ap.add_argument("--max_ics", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_json", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    variables = list(MODEL_VARIABLES)
    mean = np.concatenate([dict(np.load(os.path.join(args.norm_dir, "normalize_mean.npz")))[v] for v in variables]).astype(np.float64)
    std = np.concatenate([dict(np.load(os.path.join(args.norm_dir, "normalize_std.npz")))[v] for v in variables]).astype(np.float64)
    diff_std = np.concatenate(
        [dict(np.load(os.path.join(args.norm_dir, "normalize_diff_std_6.npz")))[v] for v in variables]
    ).astype(np.float64)
    diff_mean = np.zeros_like(diff_std)  # match official: Normalize(0, diff_std)
    transform = transforms.Normalize(mean, std)

    trunk = load_frozen_trunk(args.ema_pth, variables, device)
    blob = torch.load(args.slow_ckpt, map_location="cpu", weights_only=False)
    pad_mode = (blob.get("args") or {}).get("pad_mode", "zero")
    model = ResceneSimulator(trunk, n_vars=len(variables), pad_mode=pad_mode).to(device).eval()
    model.set_norm_stats(
        torch.tensor(mean, device=device),
        torch.tensor(std, device=device),
        torch.tensor(diff_mean, device=device),
        torch.tensor(diff_std, device=device),
    )
    # Old checkpoints were trained with broken absolute-AR; still load for A/B but warn.
    model.slow.load_state_dict(blob["slow_state_dict"])
    print(f"Loaded slow clock from {args.slow_ckpt} (epoch={blob.get('epoch')} pad_mode={pad_mode})")
    print("NOTE: trunk step uses residual AR (inp + denorm(diff)); prior dual ckpts may be mismatched.")

    train_index = _build_train_index(os.path.join(args.root_dir, "train"))
    clim_cache: Dict[int, torch.Tensor] = {}

    shard = os.path.join(args.root_dir, args.split)
    paths = sorted(glob(os.path.join(shard, f"{args.year}_*.h5")))
    by_idx = {_parse_stem(p)[1]: p for p in paths}
    max_lead = max(args.lead_hours)
    max_steps = max_lead // 6
    # Spread ICs across the year (monthly-ish) instead of only January
    candidates = []
    for fi, p in sorted(by_idx.items()):
        # 00UTC only (data_freq=6 → 4 steps/day)
        if fi % 4 != 0:
            continue
        if all((fi + s) in by_idx for s in range(1, max_steps + 1)):
            candidates.append((fi, p))
    if not candidates:
        raise SystemExit("No ICs with enough lead")
    if len(candidates) <= args.max_ics:
        ics = candidates
    else:
        idxs = np.linspace(0, len(candidates) - 1, args.max_ics, dtype=int)
        ics = [candidates[i] for i in idxs]
    print(
        f"Evaluating {len(ics)} ICs year={args.year} leads={args.lead_hours} "
        f"pad_mode={pad_mode} (00UTC, residual AR, interval/10)"
    )

    w = lat_weights(120, device, torch.float32).cpu().numpy()[0, 0]
    report_vars = ["geopotential_500", "2m_temperature", "mean_sea_level_pressure"]
    vi = {v: variables.index(v) for v in report_vars}

    results = {
        f"{lh}h": {"raw": {v: [] for v in report_vars}, "dual": {v: [] for v in report_vars}}
        for lh in args.lead_hours
    }

    with torch.no_grad():
        for ic_i, (fi, p0) in enumerate(ics):
            print(f"[{ic_i+1}/{len(ics)}] IC {os.path.basename(p0)} -> {max_steps} steps", flush=True)
            x0 = transform(torch.tensor(get_data_given_path(p0, variables)).float()).unsqueeze(0).to(device)
            doy0 = torch.tensor([float(_doy_from_file_idx(fi))], device=device)
            x_raw = x0.clone()
            x_dual = x0.clone()
            for t in range(max_steps):
                lead = torch.tensor([float((t + 1) * 6)], device=device)
                doy = ((doy0 - 1.0 + (t + 1) * 6.0 / 24.0) % 365.25) + 1.0
                tgt_fi = fi + t + 1
                if tgt_fi not in clim_cache:
                    clim_cache[tgt_fi] = _doy_clim_norm(
                        train_index, tgt_fi, variables, transform, exclude_year=args.year
                    )
                clim = clim_cache[tgt_fi].unsqueeze(0).to(device)

                x_raw = model.trunk_step(x_raw, variables, interval_hours=6.0)
                x_dual, _ = model.step(
                    x_dual,
                    variables,
                    doy=doy,
                    lead_hours=lead,
                    clim=clim,
                    analog_boundary=None,
                    interval_hours=6.0,
                )
                lead_h = (t + 1) * 6
                if lead_h in args.lead_hours:
                    truth = transform(
                        torch.tensor(get_data_given_path(by_idx[tgt_fi], variables)).float()
                    ).numpy()
                    pred_raw = x_raw[0].detach().cpu().numpy()
                    pred_dual = x_dual[0].detach().cpu().numpy()
                    for name, j in vi.items():
                        results[f"{lead_h}h"]["raw"][name].append(
                            _w_rmse_denorm_var(pred_raw[j], truth[j], float(mean[j]), float(std[j]), w)
                        )
                        results[f"{lead_h}h"]["dual"][name].append(
                            _w_rmse_denorm_var(pred_dual[j], truth[j], float(mean[j]), float(std[j]), w)
                        )

    summary = {}
    for lh, block in results.items():
        summary[lh] = {}
        n = len(next(iter(block["raw"].values())))
        print(f"=== lead {lh} (n={n}) ===")
        for name in report_vars:
            r = float(np.mean(block["raw"][name]))
            d = float(np.mean(block["dual"][name]))
            summary[lh][name] = {"raw": r, "dual": d, "delta": d - r, "n": n}
            print(f"  {name}: raw={r:.3f} dual={d:.3f} Δ={d - r:+.3f}")

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
