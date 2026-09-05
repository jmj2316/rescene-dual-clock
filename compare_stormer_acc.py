"""Shared eval helpers for Stormer / Stormbreaker5 comparison scripts."""

from __future__ import annotations

import sys
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import xarray as xr


def _extract_net_state_dict(ckpt_obj: object) -> Dict[str, torch.Tensor]:
    if not isinstance(ckpt_obj, dict):
        raise ValueError("Checkpoint format is not a dict.")
    if "ema_model_state_dict" in ckpt_obj:
        state = ckpt_obj["ema_model_state_dict"]
    elif "model_state_dict" in ckpt_obj:
        state = ckpt_obj["model_state_dict"]
    elif "state_dict" in ckpt_obj:
        state = ckpt_obj["state_dict"]
    else:
        state = ckpt_obj
    if not isinstance(state, dict):
        raise ValueError("Could not extract a valid state_dict from checkpoint.")
    normalized: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        key = k
        if key.startswith("net."):
            key = key.replace("net.", "", 1)
        if key.startswith("model."):
            key = key.replace("model.", "", 1)
        normalized[key] = v
    return normalized


def _wb2_lat_weights_from_lat(lat_deg: np.ndarray) -> np.ndarray:
    """WeatherBench2-style cell-area weights from lat centers (120,)."""
    lat_rad = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    bounds = np.concatenate(
        [np.array([-np.pi / 2.0]), (lat_rad[:-1] + lat_rad[1:]) / 2.0, np.array([np.pi / 2.0])]
    )
    w = np.sin(bounds[1:]) - np.sin(bounds[:-1])
    w = w / np.mean(w)
    return w.astype(np.float32)


def _load_normalization(norm_dir: str, variables: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    import os

    mean = dict(np.load(os.path.join(norm_dir, "normalize_mean.npz")))
    mean = np.concatenate([mean[v] for v in variables], axis=0)
    std = dict(np.load(os.path.join(norm_dir, "normalize_std.npz")))
    std = np.concatenate([std[v] for v in variables], axis=0)
    return mean, std


def _reverse_normalize_fn(mean: np.ndarray, std: np.ndarray) -> Callable[[torch.Tensor], torch.Tensor]:
    def reverse_normalize(x: torch.Tensor) -> torch.Tensor:
        mean_t = torch.from_numpy(mean).to(device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
        std_t = torch.from_numpy(std).to(device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
        return x * std_t + mean_t

    return reverse_normalize


def _our_var_to_wb2(var: str) -> Tuple[str, Optional[int]]:
    parts = var.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0], int(parts[1])
    return var, None


def _to_120x240(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape == (121, 240):
        return arr[1:, :]
    if arr.shape == (120, 240):
        return arr
    if arr.shape[0] >= 120 and arr.shape[1] >= 240:
        return arr[:120, :240].copy()
    return np.zeros((120, 240), dtype=np.float32)


def _load_climatology_doy(nc_path: str, variables: List[str]) -> Dict[str, np.ndarray]:
    """Per-variable DOY lookup table, shape (367, 120, 240); index by tm_yday 1..366."""
    ds_clim = xr.open_dataset(nc_path)
    out: Dict[str, np.ndarray] = {}

    def _to_latlon(da: xr.DataArray) -> xr.DataArray:
        lat_dim = "latitude" if "latitude" in da.dims else ("lat" if "lat" in da.dims else None)
        lon_dim = "longitude" if "longitude" in da.dims else ("lon" if "lon" in da.dims else None)
        if lat_dim is None or lon_dim is None:
            return xr.DataArray(np.zeros((120, 240), dtype=np.float32), dims=("latitude", "longitude"))
        extra = [d for d in da.dims if d not in (lat_dim, lon_dim)]
        return da.transpose(*extra, lat_dim, lon_dim) if extra else da.transpose(lat_dim, lon_dim)

    for var in variables:
        base_name, level = _our_var_to_wb2(var)
        da = None
        if var in ds_clim.data_vars:
            da = ds_clim[var]
        elif base_name in ds_clim.data_vars:
            da = ds_clim[base_name]
            dim_level = None
            for cand in ("level", "pressure", "isobaricInhPa"):
                if cand in da.dims:
                    dim_level = cand
                    break
            if dim_level is not None and level is not None:
                lev_coord = np.asarray(da.coords[dim_level].values)
                if lev_coord.size > 0:
                    idx = int(np.argmin(np.abs(lev_coord - level)))
                    da = da.isel({dim_level: idx})
                else:
                    da = None
            elif level is not None:
                da = None

        if da is None:
            print(f"[clim] warning: {var} missing in {nc_path}; using zeros", file=sys.stderr)
            out[var] = np.zeros((367, 120, 240), dtype=np.float32)
            continue

        da = _to_latlon(da)
        if "hour" in da.dims:
            da = da.mean(dim="hour", skipna=True)

        if "dayofyear" in da.dims:
            day_vals = np.asarray(da.coords["dayofyear"].values).astype(int)
            lut = np.zeros((367, 120, 240), dtype=np.float32)
            for d in range(1, 367):
                idx = int(np.argmin(np.abs(day_vals - d))) if day_vals.size > 0 else 0
                da_d = da.isel(dayofyear=idx)
                red = [x for x in da_d.dims if x not in ("latitude", "lat", "longitude", "lon")]
                if red:
                    da_d = da_d.mean(dim=red, skipna=True)
                lut[d] = _to_120x240(np.asarray(da_d.values))
            out[var] = lut
        else:
            red = [x for x in da.dims if x not in ("latitude", "lat", "longitude", "lon")]
            if red:
                da = da.mean(dim=red, skipna=True)
            static = _to_120x240(np.asarray(da.values))
            lut = np.zeros((367, 120, 240), dtype=np.float32)
            for d in range(1, 367):
                lut[d] = static
            out[var] = lut

    ds_clim.close()
    return out
