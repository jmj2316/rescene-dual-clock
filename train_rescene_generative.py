#!/usr/bin/env python3
"""Phase 2 — LEARNED generative residual for the Rescene (energy-score / CRPS).

Frozen: the Stormbreaker-5 trunk AND the trained deterministic slow-clock
corrector (they give the stable, climatology-locked ensemble MEAN). Trainable: a
small stochastic GenHead g(x_det, z) that maps a noise field z to a NOVEL
correction, producing an ensemble x_m = x_det + g(x_det, z_m). Trained with the
energy score (a proper multivariate scoring rule = multivariate CRPS), which
rewards accuracy AND calibrated spread — no analog data, no adversarial training.

Single-step teacher forcing (GenCast-style): cheap and stable. Free-running
generative ensembles emerge by applying g every step at inference.
"""
from __future__ import annotations
import argparse, json, os, random, time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES  # noqa
from stormer.models.hub.rescene_longterm import ResceneSimulator, lowpass_blur  # noqa
from stormer.models.hub.geo_padding import GeoCyclicPadding  # noqa
from train_rescene_longterm import ResceneARDataset, collate, load_frozen_trunk, _parse_stem  # noqa


def lat_w(h, device, dtype):
    lat = torch.linspace(-90, 90, h, device=device, dtype=dtype)
    w = torch.cos(torch.deg2rad(lat)).clamp_min(0)
    return (w / w.mean()).view(1, 1, h, 1)


class SpectralGenHead(nn.Module):
    """BAND-LIMITED generator. The perturbation is built in spectral space by
    coloring white noise with a LEARNABLE per-variable radial amplitude envelope
    A_v(k), so its power spectrum is controlled by construction (no grid-scale
    runaway). A small, low-passed CNN adds a smooth spatial modulation (localizes
    variance, e.g. to storm tracks) without broadening the spectrum. Per-variable
    amplitude is bounded via sigmoid. Trained by the energy score + spectral loss,
    which shape A_v(k) toward ERA5's anomaly spectrum.
    """
    def __init__(self, n_vars, H=120, W=240, n_rad=24, hidden=48, out_scale=0.5,
                 pad_mode="geo_cyclic", **_):
        super().__init__()
        self.n_vars = n_vars; self.scale_cap = float(out_scale); self.n_rad = int(n_rad)
        ky = torch.fft.fftfreq(H).view(H, 1)
        kx = torch.fft.rfftfreq(W).view(1, W // 2 + 1)
        r = torch.sqrt(ky ** 2 + kx ** 2); r = r / r.max().clamp_min(1e-8)
        self.register_buffer("bins", (r * (n_rad - 1)).round().long().clamp(0, n_rad - 1))
        # radial log-amplitude per var. FIXED (buffer) to ERA5's measured anomaly
        # spectrum via set_envelope(); the energy score alone would push a learnable
        # envelope toward grid scales (far more modes there), so we do NOT learn it.
        self.register_buffer("log_A", -torch.linspace(0.0, 3.0, n_rad).view(1, n_rad).repeat(n_vars, 1))
        self.raw_scale = nn.Parameter(torch.zeros(1, n_vars, 1, 1))
        self.mask_net = nn.Sequential(
            GeoCyclicPadding(1), nn.Conv2d(n_vars, hidden, 3), nn.GELU(),
            GeoCyclicPadding(1), nn.Conv2d(hidden, n_vars, 3),
        )
        nn.init.zeros_(self.mask_net[-1].weight); nn.init.zeros_(self.mask_net[-1].bias)

    @torch.no_grad()
    def set_envelope(self, anom):
        """Fix the radial envelope to the measured anomaly spectrum. anom:(N,V,H,W)."""
        P = (torch.fft.rfft2(anom, norm="ortho").abs() ** 2).mean(0)      # (V,H,W//2+1)
        nb = self.log_A.shape[1]
        prad = torch.zeros(P.shape[0], nb, device=P.device)
        cnt = torch.zeros(nb, device=P.device)
        b = self.bins.reshape(-1)
        prad.index_add_(1, b, P.reshape(P.shape[0], -1))
        cnt.index_add_(0, b, torch.ones_like(b, dtype=P.dtype))
        prad = prad / cnt.clamp_min(1).unsqueeze(0)
        A = prad.clamp_min(1e-12).sqrt()
        A = A / A.mean(1, keepdim=True).clamp_min(1e-12)                  # shape only
        self.log_A.copy_(A.clamp_min(1e-8).log().to(self.log_A.device))

    def forward(self, x_det, z=None):
        B, V, H, W = x_det.shape
        if z is None:
            z = torch.randn(B, V, H, W, device=x_det.device, dtype=x_det.dtype)
        E = torch.fft.rfft2(z, norm="ortho")
        A = self.log_A.exp()[:, self.bins]                       # (V,H,W//2+1)
        p = torch.fft.irfft2(E * A.unsqueeze(0), s=(H, W), norm="ortho")
        p = p / p.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)  # unit-std, keeps spectral shape
        mask = 1.0 + 0.5 * torch.tanh(lowpass_blur(self.mask_net(x_det), 9))
        scale = self.scale_cap * torch.sigmoid(self.raw_scale)
        return scale * mask * p


class GenHead(nn.Module):
    """z (noise) + x_det -> novel additive correction field.

    Fixes over v1: (a) input noise is spatially LOW-PASSed so perturbations are
    red-spectrum (not grid-scale white noise); (b) PER-VARIABLE amplitude,
    bounded via sigmoid so each field is calibrated separately without runaway.
    """
    def __init__(self, n_vars, n_z=8, hidden=96, out_scale=0.5, z_blur=5):
        super().__init__()
        self.n_z = n_z; self.z_blur = int(z_blur); self.scale_cap = float(out_scale)
        self.net = nn.Sequential(
            GeoCyclicPadding(1), nn.Conv2d(n_vars + n_z, hidden, 3), nn.GELU(),
            GeoCyclicPadding(1), nn.Conv2d(hidden, hidden, 3), nn.GELU(),
            GeoCyclicPadding(1), nn.Conv2d(hidden, n_vars, 3),
        )
        # per-variable amplitude in (0, scale_cap): out_scale = cap * sigmoid(raw)
        self.raw_scale = nn.Parameter(torch.zeros(1, n_vars, 1, 1))  # -> 0.5*cap init
        nn.init.normal_(self.net[-1].weight, std=1e-2); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_det, z=None):
        if z is None:
            z = torch.randn(x_det.shape[0], self.n_z, x_det.shape[-2], x_det.shape[-1],
                            device=x_det.device, dtype=x_det.dtype)
        if self.z_blur > 1:
            z = lowpass_blur(z, self.z_blur)
            z = z / z.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)  # renormalize after blur
        h = torch.cat([x_det, z], dim=1)
        scale = self.scale_cap * torch.sigmoid(self.raw_scale)
        return scale * torch.tanh(self.net(h))


def energy_score(members, y, w):
    """members: (M,B,V,H,W), y: (B,V,H,W). Area-weighted energy score (mean over B)."""
    M = members.shape[0]
    sw = w.sqrt()
    mm = members * sw            # weight so ||.|| is area-weighted L2
    yy = (y * sw).unsqueeze(0)
    # E||X - y||
    d1 = torch.sqrt(((mm - yy) ** 2).flatten(2).sum(-1) + 1e-8).mean(0)     # (B,)
    # E||X - X'||
    diff = mm.unsqueeze(0) - mm.unsqueeze(1)                                 # (M,M,B,V,H,W)
    d2 = torch.sqrt((diff ** 2).flatten(3).sum(-1) + 1e-8)                   # (M,M,B)
    d2 = d2.sum((0, 1)) / (M * (M - 1))                                      # (B,)
    return (d1 - 0.5 * d2).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow_ckpt", required=True)
    ap.add_argument("--ema_pth", default=DEFAULT_EMA050)
    ap.add_argument("--root_dir", default=str(ROOT / "stormer_data_h5df_1.5deg"))
    ap.add_argument("--norm_dir", default=str(ROOT / "normalization_constants"))
    ap.add_argument("--out_dir", default=str(ROOT / "results/rescene_generative"))
    ap.add_argument("--train_years", type=int, nargs="+", default=list(range(2000, 2017)))
    ap.add_argument("--val_years", type=int, nargs="+", default=[2019])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--samples_per_epoch", type=int, default=512)
    ap.add_argument("--val_samples", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--n_z", type=int, default=8)
    ap.add_argument("--out_scale", type=float, default=0.5)
    ap.add_argument("--spec_pen_w", type=float, default=1.0)
    ap.add_argument("--z_blur", type=int, default=5)
    ap.add_argument("--gen_type", default="spectral", choices=["cnn", "spectral"])
    ap.add_argument("--n_rad", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--pad_mode", default="geo_cyclic")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run_tag", default="gen_v1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.samples_per_epoch, args.val_samples, args.batch_size = 1, 8, 4, 1
        args.train_years, args.val_years = [2016], [2019]

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    variables = list(MODEL_VARIABLES)
    mean = np.concatenate([dict(np.load(os.path.join(args.norm_dir, "normalize_mean.npz")))[v] for v in variables])
    std = np.concatenate([dict(np.load(os.path.join(args.norm_dir, "normalize_std.npz")))[v] for v in variables])
    diff_std = np.concatenate([dict(np.load(os.path.join(args.norm_dir, "normalize_diff_std_6.npz")))[v] for v in variables])

    from torchvision.transforms import transforms as _T
    transform = _T.Normalize(mean, std)

    def make_ds(years, n):
        return ResceneARDataset(os.path.join(args.root_dir, "train"), variables, years, transform,
                                  max_steps=1, samples_per_epoch=n)
    train_ds = make_ds(args.train_years, args.samples_per_epoch)
    val_ds = make_ds(args.val_years, args.val_samples)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=collate, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=max(1, args.num_workers // 2), collate_fn=collate)

    trunk = load_frozen_trunk(args.ema_pth, variables, device)
    model = ResceneSimulator(trunk, n_vars=len(variables), pad_mode=args.pad_mode).to(device)
    model.set_norm_stats(torch.tensor(mean, device=device), torch.tensor(std, device=device),
                         torch.zeros_like(torch.tensor(diff_std, device=device)), torch.tensor(diff_std, device=device))
    blob = torch.load(args.slow_ckpt, map_location="cpu", weights_only=False)
    model.slow.load_state_dict(blob["slow_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    if args.gen_type == "spectral":
        gen = SpectralGenHead(len(variables), n_rad=args.n_rad, out_scale=args.out_scale).to(device)
    else:
        gen = GenHead(len(variables), n_z=args.n_z, out_scale=args.out_scale, z_blur=args.z_blur).to(device)
    # fix the spectral envelope to ERA5's measured anomaly spectrum (spectral head only)
    if args.gen_type == "spectral":
        anoms = []
        for bb in train_loader:
            anoms.append((bb["targets"][:, 0] - bb["clim"][:, 0]).to(device))
            if sum(a.shape[0] for a in anoms) >= 64:
                break
        gen.set_envelope(torch.cat(anoms, 0))
        print("[gen] fixed spectral envelope to measured ERA5 anomaly spectrum", flush=True)
    opt = torch.optim.AdamW([p for p in gen.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    print(f"[gen] trainable params={sum(p.numel() for p in gen.parameters() if p.requires_grad)/1e6:.3f}M members={args.members}", flush=True)

    run_id = "smoke" if args.smoke else time.strftime("%Y%m%d_%H%M%S")
    ckpt_dir = os.path.join(args.out_dir, f"run_{run_id}_{args.run_tag}")
    os.makedirs(ckpt_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(ckpt_dir, "args.json"), "w"), indent=1, default=str)
    H = 120
    w = lat_w(H, device, torch.float32)
    best = 1e9
    for epoch in range(args.epochs):
        gen.train(); t0 = time.time(); tr = 0.0; n = 0
        for batch in train_loader:
            x0 = batch["x0"].to(device); targets = batch["targets"].to(device)
            clim = batch["clim"].to(device); doy0 = batch["doy0"].to(device)
            y = targets[:, 0]
            lead = torch.full((x0.shape[0],), 6.0, device=device)
            doy = ((doy0 - 1.0 + 0.25) % 365.25) + 1.0
            with torch.no_grad():
                x_det, _ = model.step(x0, variables, doy=doy, lead_hours=lead, clim=clim[:, 0],
                                      analog_boundary=None, interval_hours=6.0)
            B, V, Hh, Ww = x_det.shape
            members = torch.stack([x_det + gen(x_det) for _ in range(args.members)], 0)
            es = energy_score(members, y, w)
            # spectral penalty: excess grid-scale energy of the perturbation beyond
            # the true anomaly's small-scale energy (keeps the perturbation red).
            pert = (members - x_det.unsqueeze(0)).reshape(-1, *x_det.shape[1:])
            pert_hp = pert - lowpass_blur(pert, 9)
            truth_hp = (y - clim[:, 0]) - lowpass_blur(y - clim[:, 0], 9)
            hp_pen = torch.relu((pert_hp ** 2 * w).mean() - (truth_hp ** 2 * w).mean())
            loss = es + args.spec_pen_w * hp_pen
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0); opt.step()
            tr += float(loss.detach()); n += 1
        # val
        gen.eval(); va = 0.0; nv = 0
        with torch.no_grad():
            for batch in val_loader:
                x0 = batch["x0"].to(device); targets = batch["targets"].to(device)
                clim = batch["clim"].to(device); doy0 = batch["doy0"].to(device)
                y = targets[:, 0]
                lead = torch.full((x0.shape[0],), 6.0, device=device)
                doy = ((doy0 - 1.0 + 0.25) % 365.25) + 1.0
                x_det, _ = model.step(x0, variables, doy=doy, lead_hours=lead, clim=clim[:, 0],
                                      analog_boundary=None, interval_hours=6.0)
                members = torch.stack([x_det + gen(x_det) for _ in range(args.members)], 0)
                va += float(energy_score(members, y, w)); nv += 1
        va /= max(nv, 1); tr /= max(n, 1)
        sc = (gen.scale_cap * torch.sigmoid(gen.raw_scale)).mean().item()
        print(f"[epoch {epoch}] train_ES={tr:.4f} val_ES={va:.4f} mean_scale={sc:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        torch.save({"gen_state_dict": gen.state_dict(), "args": vars(args), "epoch": epoch, "val_ES": va},
                   os.path.join(ckpt_dir, "last.pt"))
        if va < best:
            best = va
            torch.save({"gen_state_dict": gen.state_dict(), "args": vars(args), "epoch": epoch, "val_ES": va},
                       os.path.join(ckpt_dir, "best.pt"))
    print(f"done best_val_ES={best:.4f} -> {ckpt_dir}", flush=True)


if __name__ == "__main__":
    main()
