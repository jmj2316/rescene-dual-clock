"""ERA5 HDF5 iterators for iterative / multi-step training and multi-lead val/test."""

import os
import random
from typing import List, Optional, Sequence, Set

import numpy as np
import torch
import h5py

from glob import glob
from torch.utils.data import Dataset


def get_data_given_path(path, variables, return_nan_mask=False):
    """Load ``variables`` channels from ``input`` group; (V, lat, lon) float32, north pole stripped."""
    with h5py.File(path, "r") as f:
        data = {
            main_key: {
                sub_key: np.array(value)
                for sub_key, value in group.items()
                if sub_key in variables + ["time"]
            }
            for main_key, group in f.items()
            if main_key in ["input"]
        }

    x = []
    masks = [] if return_nan_mask else None
    lsm = data["input"].get("land_sea_mask")
    if lsm is not None:
        lsm = np.asarray(lsm, dtype=np.float32)
        if np.nanmax(lsm) > 1.0:
            lsm = lsm / np.nanmax(lsm)
        if np.nanmean(lsm) < 0.5:
            lsm = 1.0 - lsm
    for v in variables:
        if v in data["input"]:
            var_data = data["input"][v]
            if return_nan_mask:
                masks.append(~np.isnan(var_data))
            if np.any(np.isnan(var_data)) or np.any(np.isinf(var_data)):
                if v in ("sea_surface_temperature", "sea_ice_cover"):
                    finite_vals = var_data[np.isfinite(var_data)]
                    fill_value = float(finite_vals.mean()) if finite_vals.size > 0 else 0.0
                    var_data = np.nan_to_num(var_data, nan=fill_value, posinf=fill_value, neginf=fill_value)
                else:
                    var_data = np.nan_to_num(var_data, nan=0.0, posinf=0.0, neginf=0.0)
            if v in ("sea_surface_temperature", "sea_ice_cover") and lsm is not None:
                finite_ocean = np.isfinite(var_data) & (lsm > 0.5)
                if np.any(finite_ocean):
                    ocean_mean = float(np.mean(var_data[finite_ocean]))
                else:
                    finite_vals = var_data[np.isfinite(var_data)]
                    ocean_mean = float(finite_vals.mean()) if finite_vals.size > 0 else 0.0
                var_data = np.where(lsm > 0.5, var_data, ocean_mean).astype(np.float32, copy=False)
            x.append(var_data)
        else:
            if len(data["input"]) > 0:
                first_var = list(data["input"].keys())[0]
                ref_shape = data["input"][first_var].shape
                x.append(np.zeros(ref_shape, dtype=np.float32))
                if return_nan_mask:
                    masks.append(np.zeros(ref_shape, dtype=bool))
            else:
                raise ValueError(f"Variable {v} not found in {path} and no reference shape.")

    x = np.stack(x, axis=0)
    x = np.transpose(x, (0, 2, 1))
    x = x[:, 1:, :]
    if return_nan_mask:
        masks = np.stack(masks, axis=0)
        masks = np.transpose(masks, (0, 2, 1))
        masks = masks[:, 1:, :]
        return x, masks
    return x


def _to_float_tensor(x):
    if isinstance(x, torch.Tensor):
        return x.to(dtype=torch.float32)
    if isinstance(x, np.ndarray):
        return torch.tensor(x.tolist(), dtype=torch.float32)
    return torch.tensor(x, dtype=torch.float32)


def _norm_stat_tensor(x):
    if torch.is_tensor(x):
        return x
    if hasattr(x, "tolist"):
        return torch.tensor(x.tolist(), dtype=torch.float32)
    return torch.tensor(x, dtype=torch.float32)


def _select_output_from_input(x_inp, input_variables, output_variables):
    """Pick / align channels so ``output_variables`` order matches training targets."""
    out = []
    for var in output_variables:
        if var in input_variables:
            out.append(x_inp[input_variables.index(var)])
        else:
            out.append(np.zeros_like(x_inp[0]))
    return np.stack(out, axis=0)


def get_out_path(root_dir, year, inp_file_idx, steps):
    # year: current year
    # inp_file_idx: file index of the input in the current year
    # steps: number of steps forward (6-hourly increments)
    out_file_idx = inp_file_idx + steps
    out_path = os.path.join(root_dir, f"{year}_{out_file_idx:04}.h5")
    if not os.path.exists(out_path):
        max_step_forward = 0
        for i in range(steps):
            out_file_idx = inp_file_idx + i
            cand = os.path.join(root_dir, f"{year}_{out_file_idx:04}.h5")
            if os.path.exists(cand):
                max_step_forward = i
        remaining_steps = steps - max_step_forward
        next_year = year + 1
        out_path = os.path.join(root_dir, f"{next_year}_{remaining_steps - 1:04}.h5")
    return out_path


class ERA5MultiStepRandomizedDataset(Dataset):
    def __init__(
        self,
        root_dir,
        input_variables,
        output_variables,
        inp_transform,
        out_transform_dict,
        steps,
        list_intervals=(6, 12, 24),
        data_freq=6,
        years=None,
    ):
        super().__init__()

        for l in list_intervals:
            assert l % data_freq == 0

        self.root_dir = root_dir
        self.input_variables = input_variables
        self.output_variables = output_variables
        self.inp_transform = inp_transform
        self.out_transform_dict = out_transform_dict
        self.steps = steps
        self.list_intervals = list_intervals
        self.data_freq = data_freq
        self.years = years

        file_paths = glob(os.path.join(root_dir, "*.h5"))
        file_paths = sorted(file_paths)
        if self.years is not None:
            file_paths = [p for p in file_paths if int(os.path.basename(p).split("_")[0]) in self.years]

        trim = steps * max(list_intervals) // data_freq
        self.inp_file_paths = file_paths[:-trim] if len(file_paths) > trim else []

    def __len__(self):
        return len(self.inp_file_paths)

    def __getitem__(self, index):
        inp_path = self.inp_file_paths[index]
        inp_data = get_data_given_path(inp_path, self.input_variables)
        chosen_interval = random.choice(self.list_intervals)
        year_s, inp_idx_s = os.path.basename(inp_path).split(".")[0].split("_")
        year_i, inp_file_idx = int(year_s), int(inp_idx_s)

        outs = []
        diffs = []
        last_out = _select_output_from_input(inp_data, self.input_variables, self.output_variables)

        for step in range(1, self.steps + 1):
            out_path = get_out_path(
                self.root_dir,
                year_i,
                inp_file_idx,
                steps=(step * chosen_interval) // self.data_freq,
            )
            out, out_mask = get_data_given_path(out_path, self.output_variables, return_nan_mask=True)
            diff = out - last_out
            diff = _to_float_tensor(diff)
            diffs.append(self.out_transform_dict[chosen_interval](diff))
            outs.append(out)
            last_out = out

        inp_data = _to_float_tensor(inp_data)
        diffs = torch.stack(diffs, dim=0)
        ot = self.out_transform_dict[chosen_interval]
        om = _norm_stat_tensor(ot.mean)
        osd = _norm_stat_tensor(ot.std)
        out_transform_mean = om.to(dtype=inp_data.dtype)
        out_transform_std = osd.to(dtype=inp_data.dtype)
        list_intervals_t = torch.full(
            (self.steps,), float(chosen_interval), dtype=inp_data.dtype
        ) / 10.0

        return (
            self.inp_transform(inp_data),
            diffs,
            out_transform_mean,
            out_transform_std,
            list_intervals_t,
            self.input_variables,
            self.output_variables,
        )


def _filter_inp_paths_by_utc_hours(
    inp_paths: Sequence[str],
    data_freq: int,
    utc_hours_set: Set[int],
) -> List[str]:
    n_per_day = 24 // data_freq
    if 24 % data_freq != 0:
        raise ValueError("data_freq must divide 24 for UTC-hour filtering.")
    keep: List[str] = []
    for p in inp_paths:
        base = os.path.basename(p).split(".")[0]
        _, idx_s = base.split("_")
        idx_i = int(idx_s)
        h = (idx_i % n_per_day) * data_freq
        if h in utc_hours_set:
            keep.append(p)
    return keep


class ERA5MultiLeadtimeDataset(Dataset):
    """One IC tensor + dict of normalized targets keyed by lead (hours)."""

    def __init__(
        self,
        root_dir,
        input_variables,
        output_variables,
        inp_transform,
        out_transform,
        list_lead_times,
        data_freq=6,
        years=None,
        init_utc_hours: Optional[Sequence[int]] = None,
    ):
        super().__init__()

        for l in list_lead_times:
            assert l % data_freq == 0

        self.root_dir = root_dir
        self.input_variables = input_variables
        self.output_variables = output_variables
        self.inp_transform = inp_transform
        self.out_transform = out_transform
        self.list_lead_times = list_lead_times
        self.data_freq = data_freq
        self.years = years
        self.init_utc_hours: Optional[Set[int]] = (
            {int(h) for h in init_utc_hours} if init_utc_hours is not None else None
        )

        file_paths = glob(os.path.join(root_dir, "*.h5"))
        file_paths = sorted(file_paths)
        if self.years is not None:
            file_paths = [p for p in file_paths if int(os.path.basename(p).split("_")[0]) in self.years]

        max_lead_time = max(list_lead_times) if len(list_lead_times) > 1 else list_lead_times[0]
        max_steps = max_lead_time // data_freq
        self.inp_file_paths = file_paths[:-max_steps] if len(file_paths) > max_steps else []

        if self.init_utc_hours:
            self.inp_file_paths = _filter_inp_paths_by_utc_hours(
                self.inp_file_paths,
                data_freq,
                self.init_utc_hours,
            )

        self.file_paths = file_paths

    def __len__(self):
        return len(self.inp_file_paths)

    def __getitem__(self, index):
        inp_path = self.inp_file_paths[index]
        inp_data = get_data_given_path(inp_path, self.input_variables)
        year_s, inp_idx_s = os.path.basename(inp_path).split(".")[0].split("_")
        year_i, inp_file_idx = int(year_s), int(inp_idx_s)

        dict_out = {}
        for lead_time in self.list_lead_times:
            out_path = get_out_path(
                self.root_dir,
                year_i,
                inp_file_idx,
                steps=lead_time // self.data_freq,
            )
            out_data = get_data_given_path(out_path, self.output_variables, return_nan_mask=False)
            dict_out[lead_time] = out_data

        inp_data = _to_float_tensor(inp_data)
        dict_out_tf = {}
        for lead_time, raw in dict_out.items():
            dict_out_tf[lead_time] = self.out_transform(_to_float_tensor(raw))

        return (
            self.inp_transform(inp_data),
            dict_out_tf,
            self.input_variables,
            self.output_variables,
        )
