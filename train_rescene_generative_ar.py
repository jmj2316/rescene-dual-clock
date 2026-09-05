#!/usr/bin/env python3
"""Phase-2b: AR-UNROLLED training of the generative residual.

Why: the single-step teacher-forced version never sees where a perturbation
leads, so part of the generated spread is uninformative, and the inference-time
constants (AR rho, wavenumber cut, per-variable amplitudes) had to be tuned by
hand afterwards.

Here the SAME operator that runs at inference is trained end-to-end over an
unrolled trajectory:
    x_{t+1} = SlowClock(Trunk(x_t)) + s_v * LowPass_k( AR1(pert) )
with the energy score accumulated over the rollout. The AR(1) coefficient, the
wavenumber cut softness and the per-variable amplitudes are LEARNED (bounded
reparameterisations), so no post-hoc calibration is needed.

Gradients flow through the frozen trunk (checkpointed to fit memory).
"""
from __future__ import annotations
import argparse, json, math, os, random, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent
from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES  # noqa
from stormer.models.hub.rescene_longterm import ResceneSimulator, lowpass_blur  # noqa
from stormer.models.hub.geo_padding import GeoCyclicPadding  # noqa
from train_rescene_longterm import ResceneARDataset, collate, load_frozen_trunk  # noqa
from train_rescene_generative import SpectralGenHead, energy_score, lat_w  # noqa


def grad_step(model, x, variables, doy, lead_hours, clim, interval_hours=6.0):
    """Same computation as ResceneSimulator.step but WITHOUT the internal
    no_grad blocks, so gradients reach the perturbation through the frozen
    trunk. Trunk/slow-clock weights stay frozen (requires_grad=False); only the
    activation path is differentiable, which is what lets the generative head
    learn how a perturbation evolves."""
    interval = torch.full((x.shape[0],), float(interval_hours) / 10.0, device=x.device, dtype=x.dtype)
    pred_diff_norm = model.trunk(x, list(variables), interval)
    pred_phys = model._denorm_inp(x) + model._denorm_diff(pred_diff_norm)
    y = model._norm_inp(pred_phys)
    out, _info = model.slow(y, doy=doy, lead_hours=lead_hours, clim=clim)
    return out


class ARGenerator(nn.Module):
    """SpectralGenHead + learned AR(1) memory, wavenumber cut and per-variable gain.

    All three inference knobs are learned here instead of being tuned by hand:
      rho   = sigmoid(raw_rho)            in (0,1)
      kcut  = kcut_min + softplus(...)     soft spectral low-pass
      gain  = cap * sigmoid(raw_gain)      per variable
    """
    def __init__(self, n_vars, H=120, W=240, n_rad=24, out_scale=0.6,
                 rho_init=0.9, kcut_init=20.0, taper=4.0):
        super().__init__()
        self.head = SpectralGenHead(n_vars, H=H, W=W, n_rad=n_rad, out_scale=out_scale)
        self.raw_rho = nn.Parameter(torch.tensor(math.log(rho_init / (1 - rho_init))))
        self.raw_kcut = nn.Parameter(torch.tensor(float(kcut_init)))
        self.taper = float(taper)
        ky = torch.fft.fftfreq(H).view(H, 1) * H
        kx = torch.fft.rfftfreq(W).view(1, W // 2 + 1) * W
        self.register_buffer("ktot", torch.sqrt(ky ** 2 + kx ** 2))

    @property
    def rho(self):
        return torch.sigmoid(self.raw_rho)

    def spectral_mask(self):
        kc = torch.clamp(self.raw_kcut, 6.0, 50.0)
        # smooth cosine taper: 1 below kc, ->0 over `taper` wavenumbers
        u = torch.clamp((self.ktot - kc) / self.taper, 0.0, 1.0)
        return 0.5 * (1.0 + torch.cos(u * math.pi))

    def step(self, x_det, prev):
        p = self.head(x_det)
        P = torch.fft.rfft2(p, norm="ortho") * self.spectral_mask()
        p = torch.fft.irfft2(P, s=p.shape[-2:], norm="ortho")
        if prev is None:
            return p, p
        r = self.rho
        cur = r * prev + torch.sqrt(torch.clamp(1 - r * r, min=1e-6)) * p
        return cur, cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow_ckpt", required=True)
    ap.add_argument("--gen_ckpt", default="", help="warm-start from a single-step SpectralGenHead")
    ap.add_argument("--ema_pth", default=DEFAULT_EMA050)
    ap.add_argument("--root_dir", default=str(ROOT / "stormer_data_h5df_1.5deg"))
    ap.add_argument("--norm_dir", default=str(ROOT / "normalization_constants"))
    ap.add_argument("--out_dir", default=str(ROOT / "results/rescene_generative"))
    ap.add_argument("--train_years", type=int, nargs="+", default=list(range(2000, 2017)))
    ap.add_argument("--val_years", type=int, nargs="+", default=[2019])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--samples_per_epoch", type=int, default=192)
    ap.add_argument("--val_samples", type=int, default=32)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--unroll", type=int, default=8, help="AR steps (8 = 2 days)")
    ap.add_argument("--score_every", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out_scale", type=float, default=0.6)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--pad_mode", default="geo_cyclic")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run_tag", default="gen_ar")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.samples_per_epoch, args.val_samples = 1, 4, 2
        args.train_years, args.val_years, args.unroll = [2016], [2019], 4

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
                                  max_steps=args.unroll, samples_per_epoch=n)
    train_loader = DataLoader(make_ds(args.train_years, args.samples_per_epoch), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, collate_fn=collate, drop_last=True)
    val_loader = DataLoader(make_ds(args.val_years, args.val_samples), batch_size=args.batch_size,
                            shuffle=False, num_workers=max(1, args.num_workers // 2), collate_fn=collate)

    trunk = load_frozen_trunk(args.ema_pth, variables, device)
    model = ResceneSimulator(trunk, n_vars=len(variables), pad_mode=args.pad_mode).to(device)
    model.set_norm_stats(torch.tensor(mean, device=device), torch.tensor(std, device=device),
                         torch.zeros_like(torch.tensor(diff_std, device=device)), torch.tensor(diff_std, device=device))
    blob = torch.load(args.slow_ckpt, map_location="cpu", weights_only=False)
    model.slow.load_state_dict(blob["slow_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    gen = ARGenerator(len(variables), out_scale=args.out_scale).to(device)
    if args.gen_ckpt and os.path.exists(args.gen_ckpt):
        gb = torch.load(args.gen_ckpt, map_location="cpu", weights_only=False)
        gen.head.load_state_dict(gb["gen_state_dict"])
        print(f"[gen-ar] warm-started head from {os.path.basename(args.gen_ckpt)}", flush=True)
    else:
        # fix the envelope from data if not warm-started
        for bb in train_loader:
            gen.head.set_envelope((bb["targets"][:, 0] - bb["clim"][:, 0]).to(device))
            break
    opt = torch.optim.AdamW([p for p in gen.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    ntr = sum(p.numel() for p in gen.parameters() if p.requires_grad)
    print(f"[gen-ar] trainable={ntr/1e6:.3f}M unroll={args.unroll} members={args.members}", flush=True)

    run_id = "smoke" if args.smoke else time.strftime("%Y%m%d_%H%M%S")
    ckpt_dir = os.path.join(args.out_dir, f"run_{run_id}_{args.run_tag}")
    os.makedirs(ckpt_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(ckpt_dir, "args.json"), "w"), indent=1, default=str)
    w = lat_w(120, device, torch.float32)
    M = args.members

    def rollout(batch, train: bool):
        x0 = batch["x0"].to(device); targets = batch["targets"].to(device)
        clim = batch["clim"].to(device); doy0 = batch["doy0"].to(device)
        mask = batch["mask"].to(device)
        B = x0.shape[0]
        x = x0.unsqueeze(0).repeat(M, 1, 1, 1, 1).reshape(M * B, *x0.shape[1:])
        prev = None
        tot = x0.new_zeros(()); nsc = 0
        T = min(args.unroll, targets.shape[1])
        for t in range(T):
            if not bool((mask[:, t] > 0).any()):
                break
            lead = torch.full((M * B,), float((t + 1) * 6), device=device)
            doy = ((doy0 - 1.0 + (t + 1) * 6.0 / 24.0) % 365.25) + 1.0
            doy_r = doy.repeat(M)
            cl = clim[:, t].unsqueeze(0).repeat(M, 1, 1, 1, 1).reshape(M * B, *clim.shape[2:])
            # Gradient MUST flow through the (frozen) trunk+slow clock: that is the
            # only way the head can learn how a perturbation EVOLVES. Checkpoint the
            # step so the activations of the whole rollout fit in memory.
            if train:
                def _f(inp, _d=doy_r, _l=lead, _c=cl):
                    return grad_step(model, inp, variables, _d, _l, _c, 6.0)
                x_det = checkpoint(_f, x, use_reentrant=False)
            else:
                x_det = model.step(x, variables, doy=doy_r, lead_hours=lead, clim=cl, interval_hours=6.0)[0]
            pert, prev = gen.step(x_det, prev)
            x = x_det + pert
            if (t + 1) % args.score_every == 0 or t == T - 1:
                mem = x.reshape(M, B, *x.shape[1:])
                tot = tot + energy_score(mem, targets[:, t], w); nsc += 1
        return tot / max(nsc, 1)

    best = 1e9
    for epoch in range(args.epochs):
        gen.train(); t0 = time.time(); tr = 0.0; n = 0
        for batch in train_loader:
            loss = rollout(batch, True)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0); opt.step()
            tr += float(loss.detach()); n += 1
        gen.eval(); va = 0.0; nv = 0
        with torch.no_grad():
            for batch in val_loader:
                va += float(rollout(batch, False)); nv += 1
        tr /= max(n, 1); va /= max(nv, 1)
        gain = (gen.head.scale_cap * torch.sigmoid(gen.head.raw_scale)).mean().item()
        print(f"[epoch {epoch}] train_ES={tr:.4f} val_ES={va:.4f} rho={gen.rho.item():.3f} "
              f"kcut={float(torch.clamp(gen.raw_kcut,6,50)):.1f} gain={gain:.3f} ({time.time()-t0:.0f}s)", flush=True)
        state = {"gen_state_dict": gen.head.state_dict(), "ar_state_dict": gen.state_dict(),
                 "args": vars(args), "epoch": epoch, "val_ES": va,
                 "rho": gen.rho.item(), "kcut": float(torch.clamp(gen.raw_kcut, 6, 50))}
        torch.save(state, os.path.join(ckpt_dir, "last.pt"))
        if va < best:
            best = va; torch.save(state, os.path.join(ckpt_dir, "best.pt"))
    print(f"done best_val_ES={best:.4f} -> {ckpt_dir}", flush=True)


if __name__ == "__main__":
    main()
