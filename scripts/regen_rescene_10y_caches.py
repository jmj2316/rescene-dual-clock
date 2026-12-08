#!/usr/bin/env python3
"""Regenerate the DETERMINISTIC 10-year caches (Z500 and MSLP) in one rollout.

Same machinery as generate_dual_mslp_variability.py / run_dual_multiyear_drift.py (one member, IC
test/2022_0000.h5, lead_hours NOT reset, nudge-target climatology cycled over the 1460-slot calendar,
daily samples, t=0 included), so the new caches are comparable to the old ones. The only intended
change is the nudge-target climatology: run with CLEAN_CLIM_FILE set (scripts/build_clean_clim.py)
instead of the historical 4-donor-year mean, which injected real donor-year anomalies into the target.

The ERA5 arrays (era_z, era_mslp, era_doy, ...) are unchanged and are copied from the existing caches.

Writes <out_dir>/nam_sam_eof_cache_v2_10y_clean.npz and mslp_variability_cache_10y_clean.npz
(keys identical to the old files); swap them in after checking.
"""
from __future__ import annotations
import argparse, os, random, sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torchvision.transforms import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import DATA_DIR, NORM_DIR, PSF, ROOT, RUN_DIR  # noqa
sys.path.insert(0, str(ROOT))
from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES  # noqa
from stormer.data.iterative_dataset import get_data_given_path  # noqa
from stormer.models.hub.rescene_longterm import ResceneSimulator  # noqa
from train_rescene_longterm import _doy_from_file_idx, _parse_stem, load_frozen_trunk  # noqa
from infer_rescene_longterm import _build_train_index, _doy_clim_norm  # noqa

STEPS_PER_YEAR = 1460
DATA_FREQ = 6
G = 9.80665

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow_ckpt", default=str(RUN_DIR / "best.pt"))
    ap.add_argument("--ema_pth", default=DEFAULT_EMA050)
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--norm_dir", default=str(NORM_DIR))
    ap.add_argument("--split", default="test")
    ap.add_argument("--ic", default="2022_0000.h5")
    ap.add_argument("--n_years", type=int, default=10)
    ap.add_argument("--sample_every", type=int, default=4)
    ap.add_argument("--old_z", default=str(PSF / "nam_sam_eof_cache_v2_10y.npz"))
    ap.add_argument("--old_mslp", default=str(PSF / "mslp_variability_cache_10y.npz"))
    ap.add_argument("--out_dir", default=str(PSF))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    print(f"[clim] CLEAN_CLIM_FILE={os.environ.get('CLEAN_CLIM_FILE')}", flush=True)

    variables = list(MODEL_VARIABLES)
    jz = variables.index("geopotential_500"); jm = variables.index("mean_sea_level_pressure")
    nd = args.norm_dir
    mean = np.concatenate([np.load(os.path.join(nd, "normalize_mean.npz"))[v] for v in variables]).astype(np.float64)
    std = np.concatenate([np.load(os.path.join(nd, "normalize_std.npz"))[v] for v in variables]).astype(np.float64)
    diff_std = np.concatenate([np.load(os.path.join(nd, "normalize_diff_std_6.npz"))[v] for v in variables]).astype(np.float64)
    transform = transforms.Normalize(mean, std)

    trunk = load_frozen_trunk(args.ema_pth, variables, device)
    blob = torch.load(args.slow_ckpt, map_location="cpu", weights_only=False)
    pad_mode = (blob.get("args") or {}).get("pad_mode", "zero")
    model = ResceneSimulator(trunk, n_vars=len(variables), pad_mode=pad_mode).to(device).eval()
    model.set_norm_stats(torch.tensor(mean, device=device), torch.tensor(std, device=device),
                         torch.zeros_like(torch.tensor(diff_std, device=device)), torch.tensor(diff_std, device=device))
    model.slow.load_state_dict(blob["slow_state_dict"])

    train_index = _build_train_index(os.path.join(args.root_dir, "train"))
    ic_path = os.path.join(args.root_dir, args.split, args.ic)
    year0, fi0 = _parse_stem(ic_path)
    n_steps = int(args.n_years * STEPS_PER_YEAR)
    x = transform(torch.tensor(get_data_given_path(ic_path, variables)).float()).unsqueeze(0).to(device)
    doy0 = torch.tensor([float(_doy_from_file_idx(fi0))], device=device)

    def snap(xx):
        a = xx[0].cpu().numpy()
        z = ((a[jz] * std[jz] + mean[jz]) / G / 10.0).astype(np.float32)      # dam, as in the old Z500 cache
        m = (a[jm] * std[jm] + mean[jm]).astype(np.float32)                    # Pa
        return z, m

    z0, m0 = snap(x)
    zs, ms, doys = [z0], [m0], [float(doy0.item())]
    clim_cache: Dict[int, torch.Tensor] = {}
    print(f"[free-run] deterministic, {n_steps} steps", flush=True)
    with torch.no_grad():
        for t in range(n_steps):
            lead = torch.tensor([float((t + 1) * DATA_FREQ)], device=device)       # unbounded, as in the old caches
            doy = ((doy0 - 1.0 + (t + 1) * DATA_FREQ / 24.0) % 365.25) + 1.0
            fi = (fi0 + t + 1) % STEPS_PER_YEAR
            if fi not in clim_cache:
                clim_cache[fi] = _doy_clim_norm(train_index, fi, variables, transform, exclude_year=year0)
            x, _ = model.step(x, variables, doy=doy, lead_hours=lead, clim=clim_cache[fi].unsqueeze(0).to(device),
                              interval_hours=float(DATA_FREQ))
            step = t + 1
            if step % args.sample_every == 0 or step == n_steps:
                z, m = snap(x); zs.append(z); ms.append(m); doys.append(float(doy.item()))
            if step % (STEPS_PER_YEAR // 2) == 0 or step == n_steps:
                print(f"  step={step}/{n_steps} year~{step/STEPS_PER_YEAR:.2f} Z500gm={zs[-1].mean():.1f}dam", flush=True)
    dual_z = np.stack(zs).astype(np.float32); dual_m = np.stack(ms).astype(np.float32)
    dual_doy = np.asarray(doys, dtype=np.float64)

    oz = np.load(args.old_z, allow_pickle=True); om = np.load(args.old_mslp, allow_pickle=True)
    assert dual_z.shape == oz["dual_z"].shape and dual_doy.shape == oz["dual_doy"].shape, (dual_z.shape, oz["dual_z"].shape)
    out = Path(args.out_dir)
    keep_z = {k: oz[k] for k in oz.files if k not in ("dual_z", "dual_doy")}
    np.savez_compressed(out / "nam_sam_eof_cache_v2_10y_clean.npz", dual_z=dual_z, dual_doy=dual_doy, **keep_z)
    keep_m = {k: om[k] for k in om.files if k not in ("dual_mslp", "dual_doy")}
    np.savez_compressed(out / "mslp_variability_cache_10y_clean.npz", dual_mslp=dual_m, dual_doy=dual_doy, **keep_m)
    print(f"wrote {out}/nam_sam_eof_cache_v2_10y_clean.npz and mslp_variability_cache_10y_clean.npz "
          f"(old dual_z mean {float(oz['dual_z'].mean()):.1f} dam, new {float(dual_z.mean()):.1f} dam)", flush=True)


if __name__ == "__main__":
    main()
