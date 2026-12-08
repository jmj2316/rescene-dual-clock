#!/usr/bin/env python3
"""Direct measurement of the spectral energy budget of the frozen operator.

The cascade claim so far is indirect: we force only k <= 20 yet the run carries
realistic k >= 20 power. That is a correlation. Here we measure the transfer
itself. At each 6-hour step the state increment decomposes exactly as

    x_{t+1} - x_t = [trunk dynamics] + [slow clock] + [generative perturbation]

so, band by band in total wavenumber, the energy tendency of each term is

    T_term(k) = < E_k(x_t + d_term) - E_k(x_t) >

with E_k the area-weighted Z500 variance in band k. If the TRUNK term is
positive for k >= 20 while nothing is injected there, the frozen network is
actively transferring energy to small scales — a forward cascade, measured
rather than inferred. The slow-clock and perturbation terms are measured in the
same units so the budget closes.
"""
from __future__ import annotations
import argparse, math, os, random
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import transforms

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import DATA_DIR, NORM_DIR, PSF, ROOT  # noqa
import sys
sys.path.insert(0, str(ROOT))
from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES  # noqa
from stormer.data.iterative_dataset import get_data_given_path  # noqa
from stormer.models.hub.rescene_longterm import ResceneSimulator  # noqa
from train_rescene_longterm import _doy_from_file_idx, _parse_stem, load_frozen_trunk  # noqa
from infer_rescene_longterm import _build_train_index, _doy_clim_norm  # noqa
from train_rescene_generative import SpectralGenHead  # noqa


G = 9.80665


def band_energy(field, bins, nb, w):
    """Area-weighted spectral energy per total-wavenumber band. field (B,H,W)."""
    f = field * torch.sqrt(w)
    F = torch.fft.rfft2(f, norm="ortho")
    P = (F.real ** 2 + F.imag ** 2)
    out = torch.zeros(field.shape[0], nb, device=field.device, dtype=P.dtype)
    out.index_add_(1, bins.reshape(-1), P.reshape(P.shape[0], -1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow_ckpt", required=True)
    ap.add_argument("--gen_ckpt", required=True)
    ap.add_argument("--ema_pth", default=DEFAULT_EMA050)
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--norm_dir", default=str(NORM_DIR))
    ap.add_argument("--split", default="test")
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--ic", default="2022_0000.h5")
    ap.add_argument("--spinup_days", type=int, default=60, help="free-run spin-up before measuring")
    ap.add_argument("--n_steps", type=int, default=240, help="steps over which the budget is averaged")
    ap.add_argument("--n_members", type=int, default=4)
    ap.add_argument("--pert_rho", type=float, default=0.9)
    ap.add_argument("--pert_kcut", type=int, default=20)
    ap.add_argument("--pert_scale", type=float, default=1.0)
    ap.add_argument("--mid_damp", type=float, default=0.54)
    ap.add_argument("--var_scale", default="2m_temperature=0.70,mean_sea_level_pressure=2.8")
    ap.add_argument("--energy_of", choices=["full", "anomaly"], default="anomaly",
                    help="'full' = band energy of the full field (original, includes the stationary part, "
                         "which is 87-100%% of the energy at k>=20); 'anomaly' = of (field - calendar clim)")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device
    torch.manual_seed(0); random.seed(0)   # _doy_clim_norm shuffles donor years with the global RNG
    if not args.out:
        args.out = str(PSF / ("spectral_flux_anom.npz" if args.energy_of == "anomaly" else "spectral_flux.npz"))
    variables = list(MODEL_VARIABLES)
    jz = variables.index("geopotential_500")
    mean = np.concatenate([np.load(os.path.join(args.norm_dir, "normalize_mean.npz"))[v] for v in variables]).astype(np.float32)
    std = np.concatenate([np.load(os.path.join(args.norm_dir, "normalize_std.npz"))[v] for v in variables]).astype(np.float32)
    diff_std = np.concatenate([np.load(os.path.join(args.norm_dir, "normalize_diff_std_6.npz"))[v] for v in variables]).astype(np.float32)
    transform = transforms.Normalize(mean, std)

    trunk = load_frozen_trunk(args.ema_pth, variables, device)
    blob = torch.load(args.slow_ckpt, map_location="cpu", weights_only=False)
    pad_mode = (blob.get("args") or {}).get("pad_mode", "geo_cyclic")
    model = ResceneSimulator(trunk, n_vars=len(variables), pad_mode=pad_mode).to(device).eval()
    model.set_norm_stats(torch.tensor(mean, device=device), torch.tensor(std, device=device),
                         torch.zeros_like(torch.tensor(diff_std, device=device)), torch.tensor(diff_std, device=device))
    model.slow.load_state_dict(blob["slow_state_dict"])
    gb = torch.load(args.gen_ckpt, map_location="cpu", weights_only=False); ga = gb.get("args", {})
    gen = SpectralGenHead(len(variables), n_rad=int(ga.get("n_rad", 24)),
                          out_scale=float(ga.get("out_scale", 0.5))).to(device).eval()
    gen.load_state_dict(gb["gen_state_dict"])

    H, W = 120, 240
    ky = torch.fft.fftfreq(H).view(H, 1) * H
    kx = torch.fft.rfftfreq(W).view(1, W // 2 + 1) * W
    ktot = torch.sqrt(ky ** 2 + kx ** 2)
    nb = 61                                  # bands: k = 0..60
    bins = ktot.round().long().clamp(0, nb - 1).to(device)
    kmask = (0.5 * (1 + torch.cos(torch.clamp((ktot - args.pert_kcut) / 4.0, 0, 1) * math.pi))).to(device)
    band = ((ktot >= 8) & (ktot <= args.pert_kcut)).to(device)
    kmask = torch.where(band, kmask * args.mid_damp, kmask)
    vscale = torch.ones(1, len(variables), 1, 1, device=device)
    for it in filter(None, args.var_scale.split(",")):
        nm, val = it.split("="); vscale[0, variables.index(nm.strip()), 0, 0] = float(val)
    lat = torch.linspace(-90, 90, H, device=device)
    w = torch.cos(torch.deg2rad(lat)).clamp_min(0).view(1, H, 1)
    w = w / w.mean()

    train_index = _build_train_index(os.path.join(args.root_dir, "train"))
    p0 = os.path.join(args.root_dir, args.split, args.ic)
    fi0 = _parse_stem(args.ic)[1]
    x0 = transform(torch.tensor(get_data_given_path(p0, variables)).float()).unsqueeze(0).to(device)
    doy0 = float(_doy_from_file_idx(fi0))
    B = args.n_members
    x = x0.repeat(B, 1, 1, 1); pert = None
    clim_cache = {}
    zs = std[jz]

    acc = {k: np.zeros(nb) for k in ("trunk", "slow", "pert", "total", "base")}
    nacc = 0
    total_steps = args.spinup_days * 4 + args.n_steps
    print(f"[flux] spin-up {args.spinup_days} d then average {args.n_steps} steps, {B} members", flush=True)
    with torch.no_grad():
        for t in range(total_steps):
            lead = torch.full((B,), float((t + 1) * 6), device=device)
            doy_v = ((doy0 - 1.0 + (t + 1) * 0.25) % 365.25) + 1.0
            doy = torch.full((B,), doy_v, device=device)
            tgt = fi0 + t + 1
            key = tgt % 1460
            if key not in clim_cache:
                clim_cache[key] = _doy_clim_norm(train_index, tgt, variables, transform, exclude_year=args.year)
            climB = clim_cache[key].to(device).unsqueeze(0).repeat(B, 1, 1, 1)

            x_before = x
            y_trunk = model.trunk_step(x, variables, interval_hours=6.0)      # dynamics only
            x_slow, _ = model.step(x, variables, doy=doy, lead_hours=lead, clim=climB, interval_hours=6.0)
            p_new = gen(x_slow)
            P = torch.fft.rfft2(p_new, norm="ortho") * kmask
            p_new = torch.fft.irfft2(P, s=p_new.shape[-2:], norm="ortho")
            pert = p_new if pert is None else args.pert_rho * pert + math.sqrt(1 - args.pert_rho ** 2) * p_new
            x_next = x_slow + args.pert_scale * vscale * pert

            if t >= args.spinup_days * 4:
                off = climB[:, jz] if args.energy_of == "anomaly" else 0.0   # same offset for every term
                z0 = (x_before[:, jz] - off) * zs
                e0 = band_energy(z0, bins, nb, w)
                e_tr = band_energy((y_trunk[:, jz] - off) * zs, bins, nb, w)
                e_sl = band_energy((x_slow[:, jz] - off) * zs, bins, nb, w)
                e_tot = band_energy((x_next[:, jz] - off) * zs, bins, nb, w)
                acc["trunk"] += (e_tr - e0).mean(0).cpu().numpy()
                acc["slow"] += (e_sl - e_tr).mean(0).cpu().numpy()
                acc["pert"] += (e_tot - e_sl).mean(0).cpu().numpy()
                acc["total"] += (e_tot - e0).mean(0).cpu().numpy()
                acc["base"] += e0.mean(0).cpu().numpy()   # E_k itself, for relative growth rates
                nacc += 1
            x = x_next
            if (t + 1) % 200 == 0:
                print(f"  step {t+1}/{total_steps}", flush=True)

    for k in acc:
        acc[k] /= max(nacc, 1)
    kk = np.arange(nb)
    np.savez_compressed(args.out, k=kk, **{f"T_{k}": v for k, v in acc.items()},
                        n_avg=nacc, pert_kcut=args.pert_kcut)
    hi = kk >= 20
    print("\n=== Z500 spectral energy budget (m^2/s^2 per 6 h, area-weighted) ===")
    print(f"{'band':>10} {'trunk':>12} {'slow clock':>12} {'perturb':>12} {'net':>12}")
    for lo_, hi_ in [(1, 7), (8, 19), (20, 39), (40, 60)]:
        m = (kk >= lo_) & (kk <= hi_)
        print(f"{f'k {lo_}-{hi_}':>10} {acc['trunk'][m].sum():12.3e} {acc['slow'][m].sum():12.3e} "
              f"{acc['pert'][m].sum():12.3e} {acc['total'][m].sum():12.3e}")
    print(f"\nKEY: trunk term for k>=20 = {acc['trunk'][hi].sum():.3e} "
          f"({'POSITIVE -> forward cascade' if acc['trunk'][hi].sum() > 0 else 'negative -> dissipation only'})")
    print(f"     perturbation injects {acc['pert'][hi].sum():.3e} at k>=20 (should be ~0 by construction)")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
