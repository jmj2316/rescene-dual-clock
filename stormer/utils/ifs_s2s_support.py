"""
Helpers for comparing ECMWF IFS S2S (pre-exported NPZ on the Stormer grid) with Sonny S2S / ERA5.

NPZ layout (written by ifs_s2s_grib_to_stormer_npz.py)::

    {YYYYDDD}_l{lead_hours:05d}.npz
      - One float32 array per variable name (e.g. geopotential_500), shape (120, 240).
      - _meta_json: JSON with init_stem, lead_hours, variables, physical units note.

Validation targets in infer_sonny_s2s_test_rmse use the datamodule ``out_transform``:
absolute ERA5 state normalized with (x - mean) / std per channel.
IFS fields must be in **physical units matching ERA5 H5** before that transform.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, timedelta
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import torch

from stormer.data.daily_h5_s2s_dataset import add_calendar_days, parse_daily_h5_stem

# ECMWF S2S operational / reforecast cycles are typically Monday & Thursday 00 UTC.
DEFAULT_S2S_WEEKDAYS = (0, 3)  # Monday=0, Thursday=3


def init_stem_from_h5_path(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def npz_path_for_init_lead(ifs_npz_dir: str, init_stem: str, lead_hours: int) -> str:
    return os.path.join(ifs_npz_dir, f"{init_stem}_l{int(lead_hours):05d}.npz")


def valid_time_doy_for_lead(init_stem: str, lead_hours: int, data_freq: int) -> Tuple[int, int]:
    """Return (year, day_of_year) of valid time for daily 00 UTC stepping."""
    y, doy = parse_daily_h5_stem(init_stem)
    nd = int(lead_hours) // int(data_freq)
    return add_calendar_days(y, doy, nd)


def weekday_utc_monday0(d: date) -> int:
    return d.weekday()


def filter_h5_paths_by_weekday_utc(
    paths: Sequence[str],
    weekdays: Sequence[int] = DEFAULT_S2S_WEEKDAYS,
) -> List[str]:
    """Keep only IC dates whose **valid-date at 00 UTC** (from filename DOY) falls on selected weekdays."""
    ws = set(int(w) for w in weekdays)
    out: List[str] = []
    for p in paths:
        stem = init_stem_from_h5_path(p)
        y, doy = parse_daily_h5_stem(stem)
        d0 = date(y, 1, 1) + timedelta(days=doy - 1)
        if weekday_utc_monday0(d0) in ws:
            out.append(p)
    return out


def ic_alignment_rows(
    inp_paths: Sequence[str],
    lead_hours_list: Sequence[int],
    data_freq: int,
) -> List[Dict[str, object]]:
    """Tabular description: init stem, IC date, per-lead valid date (for S2S matching)."""
    rows: List[Dict[str, object]] = []
    for p in inp_paths:
        stem = init_stem_from_h5_path(p)
        y, doy = parse_daily_h5_stem(stem)
        d_ic = date(y, 1, 1) + timedelta(days=doy - 1)
        row: Dict[str, object] = {
            "path": p,
            "init_stem": stem,
            "ic_date": d_ic.isoformat(),
            "ic_weekday_utc": weekday_utc_monday0(d_ic),
        }
        for lh in lead_hours_list:
            yv, dv = valid_time_doy_for_lead(stem, lh, data_freq)
            dv_date = date(yv, 1, 1) + timedelta(days=dv - 1)
            row[f"valid_l{lh}h"] = dv_date.isoformat()
        rows.append(row)
    return rows


def load_norm_tensors(
    norm_dir: str,
    variables: Sequence[str],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = dict(np.load(os.path.join(norm_dir, "normalize_mean.npz")))
    std = dict(np.load(os.path.join(norm_dir, "normalize_std.npz")))
    mean_v = np.concatenate([mean[v] for v in variables], axis=0).astype(np.float32)
    std_v = np.concatenate([std[v] for v in variables], axis=0).astype(np.float32)
    mean_t = torch.from_numpy(mean_v).to(device=device, dtype=dtype).view(1, -1, 1, 1)
    std_t = torch.from_numpy(std_v).to(device=device, dtype=dtype).view(1, -1, 1, 1)
    return mean_t, std_t


def normalize_physical_stack(
    x: torch.Tensor,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """x: (B, C, H, W) physical; same convention as datamodule out_transform."""
    return (x - mean_t) / (std_t + eps)


def load_ifs_npz_arrays(
    path: str,
) -> Tuple[Dict[str, np.ndarray], dict]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    raw = np.load(path, allow_pickle=True)
    meta: dict = {}
    if "_meta_json" in raw.files:
        meta = json.loads(str(raw["_meta_json"].item()))
    arrs = {k: np.asarray(raw[k], dtype=np.float32) for k in raw.files if not k.startswith("_")}
    return arrs, meta


def build_ifs_norm_tensor_batch(
    h5_paths: Sequence[str],
    lead_hours: int,
    ifs_npz_dir: str,
    variables: Sequence[str],
    report_canons: Set[str],
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    *,
    device: torch.device,
    y_reference: torch.Tensor,
    strict: bool = True,
) -> torch.Tensor:
    """
    Build (B, C, H, W) normalized IFS state. Channels listed in ``report_canons`` must appear in each NPZ.
    Other channels are copied from the physical ERA5 valid-time field (denorm of ``y_reference``) so
    full-tensor shapes match the Sonny metric code without affecting reported variables.
    """
    B = len(h5_paths)
    C = len(variables)
    H, W = int(y_reference.shape[-2]), int(y_reference.shape[-1])
    y_phys = y_reference * std_t + mean_t
    phys = torch.empty((B, C, H, W), device=device, dtype=torch.float32)
    for b, hp in enumerate(h5_paths):
        stem = init_stem_from_h5_path(hp)
        npath = npz_path_for_init_lead(ifs_npz_dir, stem, lead_hours)
        arrs, meta = load_ifs_npz_arrays(npath)
        for i, v in enumerate(variables):
            if v in arrs:
                a = arrs[v]
                if a.shape != (H, W):
                    raise ValueError(f"{npath}: {v} shape {a.shape}, expected ({H},{W})")
                phys[b, i] = torch.from_numpy(np.ascontiguousarray(a)).to(device)
            elif v in report_canons:
                if strict:
                    raise KeyError(f"{npath}: missing required report variable {v!r} for IFS NPZ")
                phys[b, i] = y_phys[b, i]
            else:
                phys[b, i] = y_phys[b, i]

        if meta.get("lead_hours") is not None and int(meta["lead_hours"]) != int(lead_hours):
            raise ValueError(f"{npath}: meta lead_hours={meta['lead_hours']} != {lead_hours}")

    return normalize_physical_stack(phys, mean_t, std_t)


def summarize_npz_dir(ifs_npz_dir: str, init_glob: str = "*.npz") -> None:
    """Print counts of NPZ files and infer lead set from filenames."""
    from glob import glob

    paths = sorted(glob(os.path.join(ifs_npz_dir, init_glob)))
    leads: Set[int] = set()
    pat = re.compile(r"^(\d{7})_l(\d{5})\.npz$")
    for p in paths:
        m = pat.match(os.path.basename(p))
        if m:
            leads.add(int(m.group(2)))
    print(f"[ifs_s2s] dir={ifs_npz_dir!r} n_files={len(paths)} leads={sorted(leads)}")
