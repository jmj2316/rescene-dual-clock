#!/usr/bin/env python3
"""Rescene ACC (WB2 DOY climatology) + anomaly map pack.

WeatherBench2-style ACC:
  ACC = <f' t'> / sqrt(<f'^2><t'^2>)  with latitude area weights,
  where f', t' are forecast/truth anomalies vs 1990–2017 DOY climatology.

Also saves anomaly maps (truth / dual / raw / clim) at selected leads.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from glob import glob
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torchvision.transforms import transforms

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_DIR, NORM_DIR  # noqa

from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES
from compare_stormer_acc import _load_climatology_doy, _wb2_lat_weights_from_lat
from stormer.data.iterative_dataset import get_data_given_path
from stormer.models.hub.rescene_longterm import ResceneSimulator
from train_rescene_longterm import _doy_from_file_idx, _parse_stem, load_frozen_trunk
from infer_rescene_longterm import _build_train_index, _doy_clim_norm

DATA_FREQ = 6
DEFAULT_CLIM = str(
    ROOT / "wb2_climatology_1990_2017_1.5deg" / "era5_climatology_1990_2017_240x121_dailymean.nc"
)
TRACK_VARS = ["2m_temperature", "geopotential_500", "mean_sea_level_pressure"]
LEAD_HOURS_DEFAULT = [24, 72, 168, 336, 720, 1440, 2160]  # 1d..90d


def wb2_acc(pred: np.ndarray, truth: np.ndarray, clim: np.ndarray, w_lat: np.ndarray) -> float:
    """Lat-weighted ACC for one (H,W) field."""
    f = pred - clim
    t = truth - clim
    w = np.broadcast_to(w_lat.reshape(-1, 1), f.shape)
    valid = np.isfinite(f) & np.isfinite(t) & np.isfinite(w)
    if valid.sum() < 2:
        return float("nan")
    fv, tv, wv = f[valid], t[valid], w[valid]
    num = float(np.sum(wv * fv * tv))
    den = float(np.sqrt(np.sum(wv * fv * fv) * np.sum(wv * tv * tv)))
    return num / den if den > 0 else float("nan")


def wb2_rmse(pred: np.ndarray, truth: np.ndarray, w_lat: np.ndarray) -> float:
    w = np.broadcast_to(w_lat.reshape(-1, 1), pred.shape)
    valid = np.isfinite(pred) & np.isfinite(truth)
    if not valid.any():
        return float("nan")
    err2 = (pred - truth) ** 2
    return float(np.sqrt(np.sum(w[valid] * err2[valid]) / np.sum(w[valid])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow_ckpt", required=True)
    ap.add_argument("--ema_pth", default=DEFAULT_EMA050)
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--norm_dir", default=str(NORM_DIR))
    ap.add_argument("--climatology", default=DEFAULT_CLIM)
    ap.add_argument("--split", default="test")
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--lead_hours", type=int, nargs="+", default=LEAD_HOURS_DEFAULT)
    ap.add_argument("--max_ics", type=int, default=8)
    ap.add_argument("--map_ic", default="2022_0000.h5", help="IC basename for anomaly maps")
    ap.add_argument("--map_leads", type=int, nargs="+", default=[168, 336, 720, 2160])
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    # inference-time overrides for the climatology-blend schedule (no retrain):
    # blend reaches 50% at lead ~ exp(lead_center)-1 hours; larger center = blend
    # delayed to longer lead = more of the trunk's anomaly (ACC) preserved.
    ap.add_argument("--lead_center", type=float, default=None)
    ap.add_argument("--lead_scale", type=float, default=None)
    ap.add_argument("--a_max", type=float, default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ckpt_dir = Path(args.slow_ckpt).resolve().parent
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_dir / "acc_maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = out_dir / "maps"
    maps_dir.mkdir(exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    variables = list(MODEL_VARIABLES)
    track_idx = {v: variables.index(v) for v in TRACK_VARS}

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
    lat = lat_full[1:]
    w_lat = _wb2_lat_weights_from_lat(lat)  # (120,)

    print(f"[clim] loading {args.climatology} for {TRACK_VARS}", flush=True)
    clim_lut = _load_climatology_doy(args.climatology, TRACK_VARS)
    for v in TRACK_VARS:
        print(f"  {v}: {clim_lut[v].shape} finite={np.isfinite(clim_lut[v]).mean():.3f}", flush=True)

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
    print(f"loaded slow ckpt pad_mode={pad_mode}", flush=True)
    if args.lead_center is not None:
        model.slow.lead_center = float(args.lead_center)
    if args.lead_scale is not None:
        model.slow.lead_scale = float(args.lead_scale)
    if args.a_max is not None:
        model.slow.a_max = float(args.a_max)
    print(f"[blend schedule] lead_center={model.slow.lead_center} "
          f"lead_scale={model.slow.lead_scale} a_max={model.slow.a_max} "
          f"(blend 50% at lead ~ {np.expm1(model.slow.lead_center):.0f} h)", flush=True)

    # Rescene conditioning clim (cheap train-year DOY mean) — separate from WB2 eval clim
    train_index = _build_train_index(os.path.join(args.root_dir, "train"))
    cond_clim_cache: Dict[int, torch.Tensor] = {}

    def get_cond_clim(year: int, fi: int) -> torch.Tensor:
        if fi not in cond_clim_cache:
            cond_clim_cache[fi] = _doy_clim_norm(
                train_index, fi, variables, transform, exclude_year=year
            )
        return cond_clim_cache[fi]

    def denorm_var(x_norm_vhw: np.ndarray, var: str) -> np.ndarray:
        j = track_idx[var]
        return (x_norm_vhw[j] * std[j] + mean[j]).astype(np.float32)

    def wb2_clim_field(var: str, doy: int) -> np.ndarray:
        d = int(max(1, min(366, doy)))
        return clim_lut[var][d]

    # IC selection: 00UTC-ish evenly spaced (file_idx % 4 == 0)
    split_dir = os.path.join(args.root_dir, args.split)
    candidates = sorted(glob(os.path.join(split_dir, f"{args.year}_*.h5")))
    max_lead = max(args.lead_hours)
    n_steps_max = max_lead // DATA_FREQ
    usable = []
    for p in candidates:
        y, fi = _parse_stem(p)
        if fi % 4 != 0:
            continue
        ok = all(
            os.path.isfile(os.path.join(split_dir, f"{y}_{fi + s:04d}.h5"))
            for s in range(1, n_steps_max + 1)
        )
        if ok:
            usable.append(p)
    if len(usable) <= args.max_ics:
        ics = usable
    else:
        idxs = np.linspace(0, len(usable) - 1, args.max_ics, dtype=int)
        ics = [usable[i] for i in idxs]
    print(f"Evaluating {len(ics)} ICs year={args.year} leads={args.lead_hours}", flush=True)

    need_steps = {lh // DATA_FREQ for lh in args.lead_hours}
    map_steps = {lh // DATA_FREQ for lh in args.map_leads}
    map_ic_path = os.path.join(split_dir, args.map_ic)

    # accumulators: var -> lead_h -> list
    acc_dual: Dict[str, Dict[int, List[float]]] = {v: {lh: [] for lh in args.lead_hours} for v in TRACK_VARS}
    acc_raw: Dict[str, Dict[int, List[float]]] = {v: {lh: [] for lh in args.lead_hours} for v in TRACK_VARS}
    acc_clim: Dict[str, Dict[int, List[float]]] = {v: {lh: [] for lh in args.lead_hours} for v in TRACK_VARS}
    rmse_dual: Dict[str, Dict[int, List[float]]] = {v: {lh: [] for lh in args.lead_hours} for v in TRACK_VARS}
    rmse_raw: Dict[str, Dict[int, List[float]]] = {v: {lh: [] for lh in args.lead_hours} for v in TRACK_VARS}
    rmse_clim: Dict[str, Dict[int, List[float]]] = {v: {lh: [] for lh in args.lead_hours} for v in TRACK_VARS}

    map_snapshots = {}  # (lead_h, var) -> dict of fields

    with torch.no_grad():
        for i_ic, ic_path in enumerate(ics):
            year, fi = _parse_stem(ic_path)
            x0 = transform(torch.tensor(get_data_given_path(ic_path, variables)).float()).unsqueeze(0).to(device)
            doy0 = torch.tensor([float(_doy_from_file_idx(fi))], device=device)
            x_raw = x0.clone()
            x_dual = x0.clone()
            is_map_ic = os.path.basename(ic_path) == args.map_ic
            print(f"[{i_ic+1}/{len(ics)}] IC {os.path.basename(ic_path)} -> {n_steps_max} steps", flush=True)

            for t in range(n_steps_max):
                lead = torch.tensor([float((t + 1) * DATA_FREQ)], device=device)
                doy = ((doy0 - 1.0 + (t + 1) * DATA_FREQ / 24.0) % 365.25) + 1.0
                tgt_fi = fi + t + 1
                cond = get_cond_clim(year, tgt_fi).unsqueeze(0).to(device)
                x_raw = model.trunk_step(x_raw, variables, interval_hours=float(DATA_FREQ))
                x_dual, _ = model.step(
                    x_dual,
                    variables,
                    doy=doy,
                    lead_hours=lead,
                    clim=cond,
                    analog_boundary=None,
                    interval_hours=float(DATA_FREQ),
                )
                step = t + 1
                if step not in need_steps and not (is_map_ic and step in map_steps):
                    continue

                lh = step * DATA_FREQ
                doy_i = int(round(float(doy.item())))
                truth_n = transform(
                    torch.tensor(
                        get_data_given_path(os.path.join(split_dir, f"{year}_{tgt_fi:04d}.h5"), variables)
                    ).float()
                ).numpy()
                raw_n = x_raw[0].cpu().numpy()
                dual_n = x_dual[0].cpu().numpy()

                for v in TRACK_VARS:
                    truth = denorm_var(truth_n, v)
                    dual = denorm_var(dual_n, v)
                    raw = denorm_var(raw_n, v)
                    clim = wb2_clim_field(v, doy_i)

                    if step in need_steps:
                        acc_dual[v][lh].append(wb2_acc(dual, truth, clim, w_lat))
                        acc_raw[v][lh].append(wb2_acc(raw, truth, clim, w_lat))
                        # climatology ACC vs truth anomaly is always ~0 by construction of ACC
                        # of clim vs truth: clim anomaly=0 → undefined; instead report persistence of clim RMSE
                        acc_clim[v][lh].append(wb2_acc(clim, truth, clim, w_lat))  # nan / 0
                        rmse_dual[v][lh].append(wb2_rmse(dual, truth, w_lat))
                        rmse_raw[v][lh].append(wb2_rmse(raw, truth, w_lat))
                        rmse_clim[v][lh].append(wb2_rmse(clim, truth, w_lat))

                    if is_map_ic and step in map_steps:
                        map_snapshots[(lh, v)] = {
                            "truth": truth,
                            "dual": dual,
                            "raw": raw,
                            "clim": clim,
                            "truth_anom": truth - clim,
                            "dual_anom": dual - clim,
                            "raw_anom": raw - clim,
                            "doy": doy_i,
                            "ic": args.map_ic,
                        }

    # summarize
    def mean_or_nan(xs: List[float]) -> float:
        arr = np.asarray(xs, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        return float(arr.mean()) if arr.size else float("nan")

    summary = {
        "climatology": args.climatology,
        "pad_mode": pad_mode,
        "year": args.year,
        "n_ics": len(ics),
        "ics": [os.path.basename(p) for p in ics],
        "lead_hours": args.lead_hours,
        "variables": TRACK_VARS,
        "acc": {},
        "rmse": {},
    }
    for v in TRACK_VARS:
        summary["acc"][v] = {
            "dual": {str(lh): mean_or_nan(acc_dual[v][lh]) for lh in args.lead_hours},
            "raw": {str(lh): mean_or_nan(acc_raw[v][lh]) for lh in args.lead_hours},
        }
        summary["rmse"][v] = {
            "dual": {str(lh): mean_or_nan(rmse_dual[v][lh]) for lh in args.lead_hours},
            "raw": {str(lh): mean_or_nan(rmse_raw[v][lh]) for lh in args.lead_hours},
            "clim": {str(lh): mean_or_nan(rmse_clim[v][lh]) for lh in args.lead_hours},
        }

    out_json = out_dir / "acc_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_json}", flush=True)

    # CSV
    import csv

    csv_path = out_dir / "acc_vs_lead.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "variable",
                "lead_hours",
                "lead_days",
                "acc_dual",
                "acc_raw",
                "rmse_dual",
                "rmse_raw",
                "rmse_clim",
                "n",
            ]
        )
        for v in TRACK_VARS:
            for lh in args.lead_hours:
                w.writerow(
                    [
                        v,
                        lh,
                        lh / 24.0,
                        mean_or_nan(acc_dual[v][lh]),
                        mean_or_nan(acc_raw[v][lh]),
                        mean_or_nan(rmse_dual[v][lh]),
                        mean_or_nan(rmse_raw[v][lh]),
                        mean_or_nan(rmse_clim[v][lh]),
                        len(acc_dual[v][lh]),
                    ]
                )
    print(f"wrote {csv_path}", flush=True)

    # ---- plots ----
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    days = [lh / 24.0 for lh in args.lead_hours]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, v in zip(axes, TRACK_VARS):
        ax.plot(days, [mean_or_nan(acc_dual[v][lh]) for lh in args.lead_hours], "-o", color="#4c72b0", label="rescene")
        ax.plot(days, [mean_or_nan(acc_raw[v][lh]) for lh in args.lead_hours], "--o", color="#c44e52", label="raw")
        ax.axhline(0.5, color="gray", ls=":", lw=1)
        ax.axhline(0.0, color="k", lw=0.6)
        ax.set_ylim(-0.3, 1.05)
        ax.set_xlabel("lead (days)")
        ax.set_ylabel("ACC")
        ax.set_title(v)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"WB2-style ACC vs lead  (n={len(ics)} ICs, {args.year})", y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_acc_vs_lead.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out_dir / 'fig_acc_vs_lead.png'}", flush=True)

    # ACC + RMSE combined panel
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for j, v in enumerate(TRACK_VARS):
        ax = axes[0, j]
        ax.plot(days, [mean_or_nan(acc_dual[v][lh]) for lh in args.lead_hours], "-o", color="#4c72b0", label="rescene")
        ax.plot(days, [mean_or_nan(acc_raw[v][lh]) for lh in args.lead_hours], "--o", color="#c44e52", label="raw")
        ax.axhline(0.5, color="gray", ls=":", lw=1)
        ax.set_ylim(-0.3, 1.05)
        ax.set_title(f"ACC — {v}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
        ax = axes[1, j]
        ax.plot(days, [mean_or_nan(rmse_dual[v][lh]) for lh in args.lead_hours], "-o", color="#4c72b0", label="rescene")
        ax.plot(days, [mean_or_nan(rmse_raw[v][lh]) for lh in args.lead_hours], "--o", color="#c44e52", label="raw")
        ax.plot(days, [mean_or_nan(rmse_clim[v][lh]) for lh in args.lead_hours], ":o", color="gray", label="clim")
        ax.set_yscale("log")
        ax.set_title(f"RMSE — {v}")
        ax.set_xlabel("lead (days)")
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.suptitle("ACC & RMSE vs lead (WB2 clim anomalies)", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_acc_rmse_vs_lead.png", dpi=150)
    plt.close(fig)

    # anomaly maps
    lon180 = ((lon + 180.0) % 360.0) - 180.0
    order = np.argsort(lon180)
    lon_s = lon180[order]

    for (lh, v), snap in sorted(map_snapshots.items()):
        # skip raw if exploded for color scale
        ta = snap["truth_anom"][:, order]
        da = snap["dual_anom"][:, order]
        ra = snap["raw_anom"][:, order]
        vlim = float(np.nanpercentile(np.abs(ta), 98))
        vlim = max(vlim, 1.0)
        ra_plot = np.where(np.abs(ra) <= 3 * vlim, ra, np.nan)

        fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
        panels = [
            (ta, "truth anomaly"),
            (da, "Rescene anomaly"),
            (ra_plot, "raw anomaly (clipped)"),
            (snap["clim"][:, order], "WB2 DOY clim (absolute)"),
        ]
        for ax, (field, title) in zip(axes.ravel(), panels):
            if "clim (absolute)" in title:
                im = ax.pcolormesh(lon_s, lat, field, shading="auto", cmap="coolwarm")
            else:
                im = ax.pcolormesh(lon_s, lat, field, shading="auto", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
            ax.set_title(title)
            ax.set_ylabel("lat")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        axes[1, 0].set_xlabel("lon")
        axes[1, 1].set_xlabel("lon")
        acc_d = wb2_acc(snap["dual"], snap["truth"], snap["clim"], w_lat)
        acc_r = wb2_acc(snap["raw"], snap["truth"], snap["clim"], w_lat)
        fig.suptitle(
            f"{v} anomalies  IC={args.map_ic}  lead={lh}h ({lh/24:.0f}d)  DOY={snap['doy']}\n"
            f"ACC Rescene={acc_d:.3f}  raw={acc_r:.3f}",
            fontsize=11,
        )
        fig.tight_layout()
        fname = maps_dir / f"anom_{v}_lead{lh:04d}h.png"
        fig.savefig(fname, dpi=140)
        plt.close(fig)
        print(f"wrote {fname}", flush=True)

        # Rescene vs truth anomaly side-by-side only (clean)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, field, title in zip(axes, [ta, da], ["truth anomaly", "Rescene anomaly"]):
            im = ax.pcolormesh(lon_s, lat, field, shading="auto", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
            ax.set_title(title)
            ax.set_xlabel("lon")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        axes[0].set_ylabel("lat")
        fig.suptitle(f"{v}  lead={lh/24:.0f}d  ACC(Rescene)={acc_d:.3f}", fontsize=11)
        fig.tight_layout()
        fname2 = maps_dir / f"anom_compare_{v}_lead{lh:04d}h.png"
        fig.savefig(fname2, dpi=140)
        plt.close(fig)

    # print table
    print("\n=== ACC (mean over ICs) ===", flush=True)
    for v in TRACK_VARS:
        print(f"-- {v}", flush=True)
        for lh in args.lead_hours:
            print(
                f"  {lh:4d}h ({lh/24:5.1f}d): rescene={mean_or_nan(acc_dual[v][lh]):+.3f}  "
                f"raw={mean_or_nan(acc_raw[v][lh]):+.3f}  "
                f"RMSE rescene={mean_or_nan(rmse_dual[v][lh]):.3f} clim={mean_or_nan(rmse_clim[v][lh]):.3f}",
                flush=True,
            )
    print(f"done → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
