"""Daily (24h) ERA5 H5 datasets for iterative one-step / multi-lead training."""
from __future__ import annotations

import os
import random
from glob import glob
from typing import List, Optional, Sequence, Set

import numpy as np
import torch
from torch.utils.data import Dataset

from stormer.data.daily_h5_utils import (
    add_calendar_days,
    daily_get_out_path,
    max_trim_days,
    parse_daily_h5_stem,
    parse_daily_h5_year,
)
from stormer.data.iterative_dataset import (
    _select_output_from_input,
    _to_float_tensor,
    get_data_given_path,
)


def _filter_daily_paths(paths: Sequence[str], years: Optional[Sequence[int]]) -> List[str]:
    if years is None:
        return list(paths)
    if isinstance(years, (int, np.integer)):
        years = [int(years)]
    ys = set(int(y) for y in years)
    out: List[str] = []
    for p in paths:
        try:
            if parse_daily_h5_year(p) in ys:
                out.append(p)
        except ValueError:
            continue
    return out


class DailyERA5MultiStepDataset(Dataset):
    """One-step (or multi-step) diff training on daily H5; fixed first train interval."""

    def __init__(
        self,
        root_dir,
        input_variables,
        output_variables,
        inp_transform,
        out_transform_dict,
        steps,
        list_intervals=(24,),
        data_freq=24,
        years=None,
        randomize_interval: bool = False,
        clim=None,
    ):
        super().__init__()
        for l in list_intervals:
            assert int(l) % int(data_freq) == 0

        self.root_dir = root_dir
        self.input_variables = input_variables
        self.output_variables = output_variables
        self.inp_transform = inp_transform
        self.out_transform_dict = out_transform_dict
        self.steps = steps
        self.list_intervals = [int(x) for x in list_intervals]
        self.data_freq = int(data_freq)
        self.years = years
        self.randomize_interval = randomize_interval
        self.clim = clim

        file_paths = sorted(glob(os.path.join(root_dir, "*.h5")))
        file_paths = _filter_daily_paths(file_paths, years)
        trim = max_trim_days(steps, self.list_intervals, self.data_freq)
        self.inp_file_paths = file_paths[:-trim] if len(file_paths) > trim else []

    def __len__(self):
        return len(self.inp_file_paths)

    def __getitem__(self, index):
        inp_path = self.inp_file_paths[index]
        inp_data = get_data_given_path(inp_path, self.input_variables)
        if self.randomize_interval and len(self.list_intervals) > 1:
            chosen_interval = int(random.choice(self.list_intervals))
        else:
            chosen_interval = self.list_intervals[0]

        stem = os.path.splitext(os.path.basename(inp_path))[0]
        year_i, doy_i = parse_daily_h5_stem(stem)
        step_days = int(chosen_interval // self.data_freq)

        diffs = []
        last_out = _select_output_from_input(inp_data, self.input_variables, self.output_variables)

        for step in range(1, self.steps + 1):
            out_path = daily_get_out_path(
                self.root_dir,
                year_i,
                doy_i,
                step_days=step * step_days,
            )
            out = get_data_given_path(out_path, self.output_variables, return_nan_mask=True)
            if isinstance(out, tuple):
                out, _ = out
            diff = out - last_out
            diff = _to_float_tensor(diff)
            diffs.append(self.out_transform_dict[chosen_interval](diff))
            last_out = out

        inp_data = _to_float_tensor(inp_data)
        diffs = torch.stack(diffs, dim=0)
        ot = self.out_transform_dict[chosen_interval]
        om = ot.mean if torch.is_tensor(ot.mean) else torch.as_tensor(ot.mean)
        osd = ot.std if torch.is_tensor(ot.std) else torch.as_tensor(ot.std)
        out_transform_mean = om.to(dtype=inp_data.dtype)
        out_transform_std = osd.to(dtype=inp_data.dtype)
        list_intervals_t = torch.full((self.steps,), float(chosen_interval), dtype=inp_data.dtype) / 10.0

        inp_t = self.inp_transform(inp_data)
        if self.clim is not None:
            _, valid_doy = add_calendar_days(year_i, doy_i, step_days)
            clim_np = self.clim.stack(valid_doy)
            clim_t = self.inp_transform(_to_float_tensor(clim_np))
            return (
                inp_t,
                clim_t,
                diffs,
                out_transform_mean,
                out_transform_std,
                list_intervals_t,
                self.input_variables,
                self.output_variables,
            )

        return (
            inp_t,
            diffs,
            out_transform_mean,
            out_transform_std,
            list_intervals_t,
            self.input_variables,
            self.output_variables,
        )


class DailyERA5MultiLeadtimeDataset(Dataset):
    """IC + dict of absolute normalized targets keyed by lead (hours)."""

    def __init__(
        self,
        root_dir,
        input_variables,
        output_variables,
        inp_transform,
        out_transform,
        list_lead_times,
        data_freq=24,
        years=None,
        init_utc_hours: Optional[Sequence[int]] = None,
        clim=None,
    ):
        super().__init__()
        _ = init_utc_hours  # daily shards are 00 UTC only
        for l in list_lead_times:
            assert int(l) % int(data_freq) == 0

        self.root_dir = root_dir
        self.input_variables = input_variables
        self.output_variables = output_variables
        self.inp_transform = inp_transform
        self.out_transform = out_transform
        self.list_lead_times = [int(x) for x in list_lead_times]
        self.data_freq = int(data_freq)
        self.clim = clim

        file_paths = sorted(glob(os.path.join(root_dir, "*.h5")))
        file_paths = _filter_daily_paths(file_paths, years)
        max_lead = max(self.list_lead_times)
        max_step_days = max_lead // self.data_freq
        self.inp_file_paths = file_paths[:-max_step_days] if len(file_paths) > max_step_days else []

    def __len__(self):
        return len(self.inp_file_paths)

    def __getitem__(self, index):
        inp_path = self.inp_file_paths[index]
        inp_data = get_data_given_path(inp_path, self.input_variables)
        stem = os.path.splitext(os.path.basename(inp_path))[0]
        year_i, doy_i = parse_daily_h5_stem(stem)

        dict_out = {}
        dict_clim = {}
        for lead_time in self.list_lead_times:
            step_days = lead_time // self.data_freq
            out_path = daily_get_out_path(self.root_dir, year_i, doy_i, step_days)
            out_data = get_data_given_path(out_path, self.output_variables)
            dict_out[lead_time] = out_data
            if self.clim is not None:
                _, valid_doy = add_calendar_days(year_i, doy_i, step_days)
                dict_clim[lead_time] = self.inp_transform(
                    _to_float_tensor(self.clim.stack(valid_doy))
                )

        inp_data = _to_float_tensor(inp_data)
        dict_out_tf = {
            lt: self.out_transform(_to_float_tensor(raw)) for lt, raw in dict_out.items()
        }
        if self.clim is not None:
            return (
                self.inp_transform(inp_data),
                dict_out_tf,
                dict_clim,
                self.input_variables,
                self.output_variables,
            )
        return (
            self.inp_transform(inp_data),
            dict_out_tf,
            self.input_variables,
            self.output_variables,
        )


# Aliases for S2S datamodule compatibility (same daily path logic)
DailyS2SRandomDataset = DailyERA5MultiStepDataset
DailyS2SMultiLeadtimeValDataset = DailyERA5MultiLeadtimeDataset
