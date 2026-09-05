#!/usr/bin/env python3
"""
Train Rescene slow corrector on frozen Stormbreaker5 EMA-050.

Example (run from the repository root, single GPU)::

  CUDA_VISIBLE_DEVICES=0 python train_rescene_longterm.py --smoke

Data/checkpoint locations default to repository-root-relative paths and can be
redirected with the $RESCENE_* environment variables documented in
scripts/paths.py, or with the --root_dir / --norm_dir / --out_dir flags.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime, timezone
from glob import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import transforms

ROOT = Path(__file__).resolve().parent
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analog_lrf.config import MODEL_VARIABLES, DEFAULT_EMA050
from paths import DATA_DIR, NORM_DIR, RESULTS_DIR
from stormer.data.iterative_dataset import get_data_given_path
from stormer.models.hub.rescene_longterm import (
    ResceneSimulator,
    lowpass_blur,
    spectral_lock_loss,
    weighted_mse,
)
from stormer.models.hub.stormbreaker5 import Stormbreaker5


def _parse_stem(path: str) -> Tuple[int, int]:
    stem = os.path.splitext(os.path.basename(path))[0]
    year_s, idx_s = stem.split("_")
    return int(year_s), int(idx_s)


def _doy_from_file_idx(file_idx: int, data_freq: int = 6) -> int:
    steps_per_day = 24 // data_freq
    return (file_idx // steps_per_day) + 1


class ResceneARDataset(Dataset):
    """Random IC → multi-step AR targets from 6h HDF5 shards."""

    def __init__(
        self,
        root_dir: str,
        variables: List[str],
        years: List[int],
        transform,
        max_steps: int = 12,
        samples_per_epoch: int = 2048,
        data_freq: int = 6,
    ) -> None:
        self.variables = variables
        self.transform = transform
        self.max_steps = max_steps
        self.samples_per_epoch = samples_per_epoch
        self.data_freq = data_freq
        paths = sorted(glob(os.path.join(root_dir, "*.h5")))
        by_year: Dict[int, Dict[int, str]] = {}
        for p in paths:
            try:
                y, fi = _parse_stem(p)
            except ValueError:
                continue
            if y not in years:
                continue
            by_year.setdefault(y, {})[fi] = p
        self.ics: List[Tuple[int, int, str]] = []
        for y, mp in by_year.items():
            for fi, p in mp.items():
                # need room for max_steps ahead
                if all((fi + s) in mp for s in range(1, max_steps + 1)):
                    self.ics.append((y, fi, p))
        if not self.ics:
            raise RuntimeError(f"No usable ICs under {root_dir} for years={years}")
        self.by_year = by_year
        print(f"[data] usable ICs={len(self.ics)} years={years} max_steps={max_steps}")

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        y, fi, p0 = random.choice(self.ics)
        n_steps = random.randint(max(1, self.max_steps // 3), self.max_steps)
        x0 = self.transform(torch.tensor(get_data_given_path(p0, self.variables)).float())
        targets = []
        clims = []
        for s in range(1, n_steps + 1):
            pt = self.by_year[y][fi + s]
            xt = self.transform(torch.tensor(get_data_given_path(pt, self.variables)).float())
            targets.append(xt)
            # proxy clim / analog-boundary: same calendar day from a random other year if available
            clims.append(xt)  # placeholder, replaced below
        # Build DOY clim proxy: average a few same-doy samples from other years (cheap boundary prior)
        doy0 = _doy_from_file_idx(fi, self.data_freq)
        clim_frames = []
        for s in range(1, n_steps + 1):
            doy_t = ((doy0 - 1 + s * self.data_freq / 24.0) % 365.25) + 1.0
            file_idx_proxy = int(round((doy_t - 1) * (24 // self.data_freq)))
            picks = []
            for yy, mp in self.by_year.items():
                if yy == y:
                    continue
                # nearest available around that doy
                for off in range(0, 8):
                    for cand in (file_idx_proxy + off, file_idx_proxy - off):
                        if cand in mp:
                            picks.append(mp[cand])
                            break
                    if picks and picks[-1] in [mp.get(file_idx_proxy + off), mp.get(file_idx_proxy - off)]:
                        break
                if len(picks) >= 3:
                    break
            if not picks:
                clim_frames.append(targets[s - 1])
            else:
                arrs = [
                    self.transform(torch.tensor(get_data_given_path(pp, self.variables)).float())
                    for pp in picks[:3]
                ]
                clim_frames.append(torch.stack(arrs, dim=0).mean(dim=0))
        return {
            "x0": x0,
            "targets": torch.stack(targets, dim=0),  # (T,V,H,W)
            "clim": torch.stack(clim_frames, dim=0),
            "doy0": torch.tensor(float(doy0)),
            "n_steps": torch.tensor(n_steps, dtype=torch.int64),
        }


def collate(batch):
    # ragged T -> pad to max T in batch
    max_t = max(int(b["n_steps"]) for b in batch)
    v, h, w = batch[0]["x0"].shape
    B = len(batch)
    x0 = torch.stack([b["x0"] for b in batch], dim=0)
    doy0 = torch.stack([b["doy0"] for b in batch], dim=0)
    n_steps = torch.stack([b["n_steps"] for b in batch], dim=0)
    targets = torch.zeros(B, max_t, v, h, w)
    clim = torch.zeros(B, max_t, v, h, w)
    mask = torch.zeros(B, max_t)
    for i, b in enumerate(batch):
        t = int(b["n_steps"])
        targets[i, :t] = b["targets"]
        clim[i, :t] = b["clim"]
        mask[i, :t] = 1.0
    return {
        "x0": x0,
        "targets": targets,
        "clim": clim,
        "doy0": doy0,
        "n_steps": n_steps,
        "mask": mask,
    }


def load_frozen_trunk(ema_pth: str, variables: List[str], device: torch.device) -> Stormbreaker5:
    net = Stormbreaker5(
        variables=variables,
        in_img_size=[120, 240],
        patch_size=2,
        use_cnn_head=True,
        cnn_head_channels=256,
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        step_ratio=0.5,
    )
    blob = torch.load(ema_pth, map_location="cpu", weights_only=False)
    sd = blob.get("ema_model_state_dict") or blob.get("model_state_dict") or blob
    missing, unexpected = net.load_state_dict(sd, strict=False)
    print(f"[trunk] loaded {ema_pth} missing={len(missing)} unexpected={len(unexpected)}")
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad = False
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ema_pth", default=DEFAULT_EMA050)
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--norm_dir", default=str(NORM_DIR))
    ap.add_argument("--out_dir", default=str(RESULTS_DIR / "rescene_longterm"))
    ap.add_argument("--train_years", type=int, nargs="+", default=list(range(2000, 2017)))
    ap.add_argument("--val_years", type=int, nargs="+", default=[2019])
    ap.add_argument("--max_steps", type=int, default=40, help="AR steps of 6h (40=10d)")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--samples_per_epoch", type=int, default=512)
    ap.add_argument("--val_samples", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--spec_w", type=float, default=0.2)
    ap.add_argument("--season_w", type=float, default=0.5, help="weight for LP clim seasonality loss")
    ap.add_argument("--mid_w", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="tiny run for wiring check")
    ap.add_argument(
        "--pad_mode",
        default="geo_cyclic",
        choices=["zero", "geo_cyclic"],
        help="fine residual CNN padding: zero vs GeoCyclicPadding",
    )
    ap.add_argument("--run_tag", default="", help="optional suffix for run directory name")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.smoke:
        args.epochs = 1
        args.samples_per_epoch = 8
        args.val_samples = 4
        args.max_steps = 4
        args.batch_size = 1
        args.train_years = [2016]
        args.val_years = [2019]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    variables = list(MODEL_VARIABLES)
    os.makedirs(args.out_dir, exist_ok=True)

    mean = np.concatenate([dict(np.load(os.path.join(args.norm_dir, "normalize_mean.npz")))[v] for v in variables])
    std = np.concatenate([dict(np.load(os.path.join(args.norm_dir, "normalize_std.npz")))[v] for v in variables])
    diff_std = np.concatenate(
        [dict(np.load(os.path.join(args.norm_dir, "normalize_diff_std_6.npz")))[v] for v in variables]
    )
    diff_mean = np.zeros_like(diff_std)  # official inference uses zero mean for diffs
    transform = transforms.Normalize(mean, std)

    train_ds = ResceneARDataset(
        os.path.join(args.root_dir, "train"),
        variables,
        args.train_years,
        transform,
        max_steps=args.max_steps,
        samples_per_epoch=args.samples_per_epoch,
    )
    # Prefer train/ for late train years (e.g. 2019); else val/ then test/
    val_root_candidates = [
        os.path.join(args.root_dir, "train"),
        os.path.join(args.root_dir, "val"),
        os.path.join(args.root_dir, "test"),
    ]
    val_root = None
    for cand in val_root_candidates:
        hits = [p for p in glob(os.path.join(cand, "*.h5")) if _parse_stem(p)[0] in args.val_years]
        if hits:
            val_root = cand
            break
    if val_root is None:
        raise RuntimeError(f"No val files for years={args.val_years}")
    val_ds = ResceneARDataset(
        val_root,
        variables,
        args.val_years,
        transform,
        max_steps=args.max_steps,
        samples_per_epoch=args.val_samples,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
        collate_fn=collate,
        pin_memory=True,
    )

    trunk = load_frozen_trunk(args.ema_pth, variables, device)
    model = ResceneSimulator(trunk, n_vars=len(variables), pad_mode=args.pad_mode).to(device)
    model.set_norm_stats(
        torch.tensor(mean, device=device),
        torch.tensor(std, device=device),
        torch.tensor(diff_mean, device=device),
        torch.tensor(diff_std, device=device),
    )
    opt = torch.optim.AdamW(model.slow.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    tag = args.run_tag or f"{args.pad_mode}_season_v2"
    ckpt_dir = os.path.join(args.out_dir, f"run_{run_id}_{tag}")
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(ckpt_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(
        f"[run] {ckpt_dir} device={device} pad_mode={args.pad_mode} "
        f"max_steps={args.max_steps} season_w={args.season_w} "
        f"slow_params={sum(p.numel() for p in model.slow.parameters())/1e6:.2f}M"
    )

    best_val = float("inf")
    history = []

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        tr_loss = tr_mse = tr_spec = tr_season = tr_alpha = 0.0
        n_tr = 0
        for batch in train_loader:
            x0 = batch["x0"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)  # B,T,V,H,W
            clim = batch["clim"].to(device, non_blocking=True)
            doy0 = batch["doy0"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            max_t = targets.shape[1]

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                x = x0
                mse_acc = x0.new_zeros(())
                spec_acc = x0.new_zeros(())
                season_acc = x0.new_zeros(())
                alpha_acc = x0.new_zeros(())
                wsum = x0.new_zeros(())
                for t in range(max_t):
                    active = mask[:, t] > 0
                    if not bool(active.any()):
                        continue
                    lead = torch.full((x.shape[0],), float((t + 1) * 6), device=device)
                    doy = ((doy0 - 1.0 + (t + 1) * 6.0 / 24.0) % 365.25) + 1.0
                    # clim only as seasonal LP prior (do not double-apply as analog)
                    x_step, info = model.step(
                        x,
                        variables,
                        doy=doy,
                        lead_hours=lead,
                        clim=clim[:, t],
                        analog_boundary=None,
                        interval_hours=6.0,
                    )
                    x = torch.where(active.view(-1, 1, 1, 1), x_step, x)
                    m = active.float().view(-1, 1, 1, 1)
                    mse_t = weighted_mse(x_step * m, targets[:, t] * m)
                    blur_k = model.slow.blur_k
                    season_t = weighted_mse(
                        lowpass_blur(x_step, blur_k) * m,
                        lowpass_blur(clim[:, t], blur_k) * m,
                    )
                    step_w = 1.0 + args.mid_w * ((t + 1) / max_t)
                    mse_acc = mse_acc + step_w * mse_t * active.float().mean()
                    season_acc = season_acc + step_w * season_t * active.float().mean()
                    alpha_acc = alpha_acc + info["lead_alpha_mean"] * active.float().mean()
                    if t == max_t - 1 or t % 4 == 3:
                        spec_acc = spec_acc + spectral_lock_loss(x_step, targets[:, t]) * active.float().mean()
                    wsum = wsum + active.float().mean()
                mse_term = mse_acc / wsum.clamp_min(1e-6)
                season_term = season_acc / wsum.clamp_min(1e-6)
                spec_term = spec_acc / wsum.clamp_min(1e-6)
                loss = mse_term + args.season_w * season_term + args.spec_w * spec_term

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.slow.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            tr_loss += float(loss.detach())
            tr_mse += float(mse_term.detach())
            tr_spec += float(spec_term.detach())
            tr_season += float(season_term.detach())
            tr_alpha += float((alpha_acc / wsum.clamp_min(1e-6)).detach())
            n_tr += 1

        # val
        model.eval()
        va_mse = va_season = 0.0
        n_va = 0
        with torch.no_grad():
            for batch in val_loader:
                x0 = batch["x0"].to(device)
                targets = batch["targets"].to(device)
                clim = batch["clim"].to(device)
                doy0 = batch["doy0"].to(device)
                mask = batch["mask"].to(device)
                max_t = targets.shape[1]
                x = x0
                mse_acc = 0.0
                season_acc = 0.0
                wsum = 0.0
                for t in range(max_t):
                    active = mask[:, t] > 0
                    if not bool(active.any()):
                        continue
                    lead = torch.full((x.shape[0],), float((t + 1) * 6), device=device)
                    doy = ((doy0 - 1.0 + (t + 1) * 6.0 / 24.0) % 365.25) + 1.0
                    x, _ = model.step(
                        x,
                        variables,
                        doy=doy,
                        lead_hours=lead,
                        clim=clim[:, t],
                        analog_boundary=None,
                        interval_hours=6.0,
                    )
                    w_act = float(active.float().mean())
                    mse_acc += float(weighted_mse(x, targets[:, t]).detach()) * w_act
                    season_acc += float(
                        weighted_mse(lowpass_blur(x, model.slow.blur_k), lowpass_blur(clim[:, t], model.slow.blur_k)).detach()
                    ) * w_act
                    wsum += w_act
                va_mse += mse_acc / max(wsum, 1e-6)
                va_season += season_acc / max(wsum, 1e-6)
                n_va += 1

        row = {
            "epoch": epoch,
            "train_loss": tr_loss / max(n_tr, 1),
            "train_mse": tr_mse / max(n_tr, 1),
            "train_spec": tr_spec / max(n_tr, 1),
            "train_season": tr_season / max(n_tr, 1),
            "train_lead_alpha": tr_alpha / max(n_tr, 1),
            "val_mse": va_mse / max(n_va, 1),
            "val_season": va_season / max(n_va, 1),
            "secs": time.time() - t0,
        }
        history.append(row)
        print(
            f"epoch {epoch:03d} loss={row['train_loss']:.4f} mse={row['train_mse']:.4f} "
            f"season={row['train_season']:.4f} spec={row['train_spec']:.4f} "
            f"alpha={row['train_lead_alpha']:.3f} val_mse={row['val_mse']:.4f} "
            f"val_season={row['val_season']:.4f} ({row['secs']:.1f}s)"
        )
        torch.save(
            {
                "epoch": epoch,
                "slow_state_dict": model.slow.state_dict(),
                "args": vars(args),
                "val_mse": row["val_mse"],
            },
            os.path.join(ckpt_dir, "last.pt"),
        )
        if row["val_mse"] < best_val:
            best_val = row["val_mse"]
            torch.save(
                {
                    "epoch": epoch,
                    "slow_state_dict": model.slow.state_dict(),
                    "args": vars(args),
                    "val_mse": row["val_mse"],
                },
                os.path.join(ckpt_dir, "best.pt"),
            )
            print(f"  ✓ best val_mse={best_val:.4f}")

    with open(os.path.join(ckpt_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"[done] best_val_mse={best_val:.4f} -> {ckpt_dir}")


if __name__ == "__main__":
    main()
