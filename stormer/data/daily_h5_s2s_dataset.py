"""Compatibility shim: S2S scripts import from here; re-export daily utils + datasets."""
from stormer.data.daily_h5_utils import add_calendar_days, daily_get_out_path, parse_daily_h5_stem
from stormer.data.daily_iterative_dataset import DailyS2SMultiLeadtimeValDataset, DailyS2SRandomDataset

__all__ = [
    "add_calendar_days",
    "parse_daily_h5_stem",
    "daily_get_out_path",
    "DailyS2SRandomDataset",
    "DailyS2SMultiLeadtimeValDataset",
]
