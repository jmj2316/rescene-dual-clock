#!/usr/bin/env python3
"""Does the FROZEN BACKBONE itself have intraseasonal memory?

The nudge-relaxation sweep showed that our full system cannot sustain annular
modes, and that relaxing the climatology nudge buys persistence of the model's
bias rather than of physical low-frequency variability. That leaves the question:
is the missing memory a property of the wrapper, or of the backbone?

Direct test. Start from real ERA5 states with a STRONG annular-mode anomaly and
integrate freely for 30 days with:
    trunk-only        (no slow clock at all)
    trunk + slow clock (the deployed deterministic configuration)
and track the NAM/SAM index (projection on the ERA5 EOF1) against what ERA5
itself did from the same initial dates. If the trunk alone loses the anomaly in a
few days, the missing memory belongs to the backbone.
"""
from __future__ import annotations
import argparse, os
from glob import glob
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import transforms

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_DIR, NORM_DIR, PSF  # noqa
from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES  # noqa
from stormer.data.iterative_dataset import get_data_given_path  # noqa
from stormer.models.hub.rescene_longterm import ResceneSimulator  # noqa
from train_rescene_longterm import _doy_from_file_idx, _parse_stem, load_frozen_trunk  # noqa
from infer_rescene_longterm import _build_train_index, _doy_clim_norm  # noqa

G = 9.80665


def harm_fit(x, doy, n=3):
    t = 2 * np.pi * doy / 365.25
    A = [np.ones_like(t)]
    for h in range(1, n + 1):
        A += [np.cos(h * t), np.sin(h * t)]
    A = np.stack(A, 1)
    f = x.reshape(x.shape[0], -1)
    c, *_ = np.linalg.lstsq(A, f, rcond=None)
    return A @ c, c


def eof1_pattern(field, doy, lat, lon, lo, hi):
    fit, coef = harm_fit(field, doy)
    a = (field.reshape(field.shape[0], -1) - fit).reshape(field.shape)
    m = (lat >= lo) & (lat <= hi)
    w = np.sqrt(np.cos(np.deg2rad(lat[m])))[None, :, None]
    X = (a[:, m, :] * w).reshape(a.shape[0], -1)
    X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    p = Vt[0].reshape(m.sum(), lon.size)
    pc = U[:, 0] * S[0]
    jp = 0 if lo < 0 else -1
    if p[jp].mean() > 0:
        p, pc = -p, -pc
    return p, pc, m, coef, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow_ckpt", required=True)
    ap.add_argument("--ema_pth", default=DEFAULT_EMA050)
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--norm_dir", default=str(NORM_DIR))
    ap.add_argument("--split", default="test")
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--mode", default="NAM", choices=["NAM", "SAM"])
    ap.add_argument("--n_cases", type=int, default=6)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--out", default=str(PSF / "lowfreq_memory.npz"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    lo, hi = (20, 90) if args.mode == "NAM" else (-90, -20)

    device = args.device
    variables = list(MODEL_VARIABLES)
    jz = variables.index("geopotential_500")
    mean = np.concatenate([np.load(os.path.join(args.norm_dir, "normalize_mean.npz"))[v] for v in variables]).astype(np.float32)
    std = np.concatenate([np.load(os.path.join(args.norm_dir, "normalize_std.npz"))[v] for v in variables]).astype(np.float32)
    diff_std = np.concatenate([np.load(os.path.join(args.norm_dir, "normalize_diff_std_6.npz"))[v] for v in variables]).astype(np.float32)
    transform = transforms.Normalize(mean, std)

    # --- ERA5 EOF1 pattern from the 10-year cache ---
    era = np.load(PSF / "nam_sam_eof_cache_v2_10y.npz", allow_pickle=True)
    ez = era["era_z"].astype(np.float64); edoy = era["era_doy"].astype(np.float64)
    lat = era["lat"].astype(np.float64); lon = era["lon"].astype(np.float64)
    patt, epc, msk, coef, wgt = eof1_pattern(ez, edoy, lat, lon, lo, hi)
    print(f"[{args.mode}] ERA5 EOF1 ready; PC sd {epc.std():.1f}", flush=True)

    def project(z_dam, doy_v):
        """Project a Z500 field (dam) on the ERA5 EOF1, removing the seasonal fit."""
        t = 2 * np.pi * doy_v / 365.25
        A = np.array([1.0] + [f(h * t) for h in (1, 2, 3) for f in (np.cos, np.sin)])
        clim = (A @ coef).reshape(z_dam.shape)
        a = (z_dam - clim)[msk] * wgt[0]
        return float((a * patt).sum())

    # --- pick strong-anomaly initial dates from ERA5 ---
    order = np.argsort(-np.abs(epc))
    picks, used = [], []
    for i in order:
        if i + args.days * 1 >= ez.shape[0]:
            continue
        if any(abs(i - u) < 30 for u in used):
            continue
        used.append(i); picks.append(i)
        if len(picks) >= args.n_cases:
            break
    print(f"selected {len(picks)} strong-{args.mode} dates, |PC| = "
          f"{[round(abs(epc[i])/epc.std(),1) for i in picks]} sd", flush=True)

    # --- model ---
    trunk = load_frozen_trunk(args.ema_pth, variables, device)
    blob = torch.load(args.slow_ckpt, map_location="cpu", weights_only=False)
    pad_mode = (blob.get("args") or {}).get("pad_mode", "geo_cyclic")
    model = ResceneSimulator(trunk, n_vars=len(variables), pad_mode=pad_mode).to(device).eval()
    model.set_norm_stats(torch.tensor(mean, device=device), torch.tensor(std, device=device),
                         torch.zeros_like(torch.tensor(diff_std, device=device)),
                         torch.tensor(diff_std, device=device))
    model.slow.load_state_dict(blob["slow_state_dict"])
    train_index = _build_train_index(os.path.join(args.root_dir, "train"))

    # ERA5 cache index i corresponds to a daily frame; map to test-split files by DOY match
    paths = sorted(glob(os.path.join(args.root_dir, args.split, f"{args.year}_*.h5")))
    by_idx = {_parse_stem(p)[1]: p for p in paths}
    avail = sorted(by_idx)
    nsteps = args.days * 4
    starts = [fi for fi in avail if all((fi + s) in by_idx for s in range(1, nsteps + 1))]
    step = max(1, len(starts) // args.n_cases)
    ics = starts[::step][: args.n_cases]

    # rank the available test ICs by |projected anomaly| so we start from strong states
    scored = []
    for fi in ics + starts[: 60]:
        z = get_data_given_path(by_idx[fi], variables)[jz] / (10 * G)
        scored.append((abs(project(z, float(_doy_from_file_idx(fi)))), fi))
    scored.sort(reverse=True)
    ics = [fi for _, fi in scored[: args.n_cases]]
    print(f"IC file idx {ics}", flush=True)

    ndays = args.days + 1
    out = {k: np.full((len(ics), ndays), np.nan) for k in ("trunk", "dual", "era5")}
    with torch.no_grad():
        for ci, fi in enumerate(ics):
            x0 = transform(torch.tensor(get_data_given_path(by_idx[fi], variables)).float()).unsqueeze(0).to(device)
            doy0 = float(_doy_from_file_idx(fi))
            xt, xd = x0.clone(), x0.clone()
            clim_cache = {}
            for d in range(ndays):
                if d > 0:
                    for _ in range(4):
                        t_abs = (d - 1) * 4 + _
                        lead = torch.tensor([float((t_abs + 1) * 6)], device=device)
                        doy = torch.tensor([((doy0 - 1.0 + (t_abs + 1) * 0.25) % 365.25) + 1.0], device=device)
                        tgt = fi + t_abs + 1
                        if tgt not in clim_cache:
                            clim_cache[tgt] = _doy_clim_norm(train_index, tgt, variables, transform,
                                                             exclude_year=args.year)
                        cl = clim_cache[tgt].unsqueeze(0).to(device)
                        xt = model.trunk_step(xt, variables, interval_hours=6.0)
                        xd, _ = model.step(xd, variables, doy=doy, lead_hours=lead, clim=cl, interval_hours=6.0)
                dv = ((doy0 - 1.0 + d) % 365.25) + 1.0
                # convert to dam BEFORE projecting: the EOF/climatology fit is in dam
                zt = (xt[0, jz].cpu().numpy() * std[jz] + mean[jz]) / (10 * G)
                zd = (xd[0, jz].cpu().numpy() * std[jz] + mean[jz]) / (10 * G)
                out["trunk"][ci, d] = project(zt, dv)
                out["dual"][ci, d] = project(zd, dv)
                tgt = fi + d * 4
                if tgt in by_idx:
                    z = get_data_given_path(by_idx[tgt], variables)[jz] / (10 * G)
                    out["era5"][ci, d] = project(z, dv)
            print(f"  case {ci+1}/{len(ics)} done (day0 trunk {out['trunk'][ci,0]:.0f}, "
                  f"day{args.days} trunk {out['trunk'][ci,-1]:.0f}, era5 {out['era5'][ci,-1]:.0f})", flush=True)

    np.savez_compressed(args.out, mode=args.mode, days=args.days, ics=np.array(ics),
                        trunk=out["trunk"], dual=out["dual"], era5=out["era5"], pc_sd=float(epc.std()))
    # normalized decay
    for k in ("era5", "trunk", "dual"):
        a = out[k]
        r = a / a[:, :1]
        m = np.nanmean(r, 0)
        tau = next((d for d in range(m.size) if m[d] < 1 / np.e), None)
        print(f"{k:6s}: normalized index day0 {m[0]:.2f} d5 {m[min(5,m.size-1)]:.2f} "
              f"d10 {m[min(10,m.size-1)]:.2f} d30 {m[-1]:.2f} | e-folding {tau} d", flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
