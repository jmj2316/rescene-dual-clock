#!/usr/bin/env python3
"""Precompute a clean calendar climatology in normalized space.

Why: `_doy_clim_norm` builds the nudge target from only 4 random donor years, so the target
carries ~1/4 of a weather anomaly as sampling noise (at 16 donors the ensemble-mean RMSE vs
climatology drops measurably at identical constants). Reading donor files every step is also
the dominant cost of a rollout.

Output: float32 memmap (1460, 69, 120, 240) = mean over `--years` of the normalized state at
each 6-hourly calendar slot (file index i = slot i of a 1460-slot year; Feb 29 is not in the data).
Default years 1979-2018: excludes 2019 (the tuning year) and everything later, so neither the
2019 tuning nor the 2022 test sees its own year in the target.

Use: export CLEAN_CLIM_FILE=<out>.npy  -> infer_rescene_longterm._doy_clim_norm returns slot
`file_idx % 1460` from this file (all rollout scripts go through that function).
"""
from __future__ import annotations
import argparse, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import DATA_DIR, NORM_DIR, RESULTS_DIR, ROOT  # noqa
sys.path.insert(0, str(ROOT))
from analog_lrf.config import MODEL_VARIABLES  # noqa
from stormer.data.iterative_dataset import get_data_given_path  # noqa

N_SLOT, C, H, W = 1460, 69, 120, 240
_G = {}


def _init(out, root, years):
    variables = list(MODEL_VARIABLES)
    nd = NORM_DIR
    mean = np.concatenate([np.load(nd / "normalize_mean.npz")[v] for v in variables]).astype(np.float32)
    std = np.concatenate([np.load(nd / "normalize_std.npz")[v] for v in variables]).astype(np.float32)
    _G.update(out=out, root=root, years=years, variables=variables,
              mean=mean.reshape(-1, 1, 1), std=std.reshape(-1, 1, 1),
              mm=np.lib.format.open_memmap(out, mode="r+"))


def _slot(i):
    acc = np.zeros((C, H, W), np.float64); n = 0
    for y in _G["years"]:
        p = os.path.join(_G["root"], "train", f"{y}_{i:04d}.h5")
        if not os.path.exists(p):
            continue
        x = np.asarray(get_data_given_path(p, _G["variables"]), dtype=np.float32)
        acc += (x - _G["mean"]) / _G["std"]; n += 1
    _G["mm"][i] = (acc / max(n, 1)).astype(np.float32)
    return i, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--out", default=str(RESULTS_DIR / "clean_clim_1979_2018.npy"))
    ap.add_argument("--year0", type=int, default=1979)
    ap.add_argument("--year1", type=int, default=2018)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--slots", type=int, default=N_SLOT, help="only the first N slots (timing test)")
    args = ap.parse_args()
    years = list(range(args.year0, args.year1 + 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.float32, shape=(N_SLOT, C, H, W)); del mm
    t0 = time.time(); done = 0; mn = 10 ** 9
    with Pool(args.workers, initializer=_init, initargs=(args.out, args.root_dir, years)) as pool:
        for i, n in pool.imap_unordered(_slot, range(args.slots), chunksize=2):
            done += 1; mn = min(mn, n)
            if done % 50 == 0 or done == args.slots:
                print(f"  {done}/{args.slots} slots, {time.time()-t0:.0f}s, min donors so far {mn}", flush=True)
    print(f"wrote {args.out} ({len(years)} years, min donors per slot {mn})", flush=True)


if __name__ == "__main__":
    main()
