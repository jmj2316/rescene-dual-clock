#!/usr/bin/env python3
"""Long GENERATIVE free run -> climate caches in the same format as the
deterministic ones, so every downstream climate figure can be regenerated from
the generative model.

Runs an N-member generative ensemble (frozen trunk + frozen slow clock + learned
SpectralGenHead, with the tuned AR(1)/wavenumber-cut/per-variable calibration)
for n_years and stores DAILY fields of member 0 (one realization of the model's
climate — the direct analogue of the deterministic run) plus the ensemble
mean/spread, for Z500, MSLP and T2m.

Outputs (keys mirror nam_sam_eof_cache_v2_10y.npz / mslp_variability_cache_10y.npz):
  gen_z, gen_mslp, gen_t2m, gen_doy, ens_mean_z, ens_std_z, lat, lon, ...
"""
from __future__ import annotations
import random
import argparse, math, os
from pathlib import Path
from typing import Dict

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

FIELDS = {"geopotential_500": "z", "mean_sea_level_pressure": "mslp", "2m_temperature": "t2m"}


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
    ap.add_argument("--n_years", type=float, default=10.0)
    ap.add_argument("--n_members", type=int, default=4)
    ap.add_argument("--save_every", type=int, default=4, help="steps between saved frames (4 = daily, 20 = 5-daily)")
    ap.add_argument("--save_fields", type=int, default=1, help="0 = store only global diagnostics (for very long runs)")
    ap.add_argument("--pert_rho", type=float, default=0.9)
    # Two-timescale (SPPT/SKEB-style) perturbation: a fast synoptic component plus a
    # slow, LARGE-SCALE-ONLY component. With a single rho=0.9 (e-folding ~2.4 d) the
    # run cannot sustain annular modes, whose PCs persist for 1-2 weeks in ERA5.
    ap.add_argument("--slow_rho", type=float, default=0.0, help="0 = off; e.g. 0.99 (~10 d memory)")
    ap.add_argument("--slow_frac", type=float, default=0.5, help="variance share of the slow component")
    ap.add_argument("--slow_kcut", type=int, default=8, help="slow component confined to total k <= this")
    # Annular modes are quasi-zonally-symmetric (low ZONAL wavenumber, structured in
    # latitude). Limiting the slow component by total wavenumber admits many zonally
    # asymmetric patterns whose leading EOF is unrelated to NAM/SAM; limiting it by
    # ZONAL wavenumber m instead projects the slow variance onto annular structure.
    ap.add_argument("--slow_mzonal", type=int, default=0, help="0 = off; else keep only zonal wavenumber |m| <= this")
    # Scale-selective relaxation of the climatology nudge. Injecting slow NOISE gives
    # persistence with the wrong pattern; weak forcing gives the right pattern (the
    # model's own dynamics) with no persistence. The nudge itself is what erases
    # low-frequency large-scale anomalies, so instead of adding noise we restore a
    # fraction of what the nudge removed, at large scales only.
    ap.add_argument("--nudge_relax_beta", type=float, default=0.0, help="0 = off; fraction of the large-scale nudge increment to undo")
    ap.add_argument("--nudge_relax_k", type=int, default=8, help="relaxation applied to total wavenumber <= this")
    # MODE-TARGETED relaxation. Relaxing the nudge over a whole wavenumber band also
    # frees the model's large-scale BIAS, which then persists and swamps the physical
    # signal. Direct measurement shows the frozen trunk sustains an annular anomaly at
    # the observed rate (SAM e-folding 5 d, same as ERA5) and that the slow clock cuts
    # it to 2 d. So relax the nudge ONLY along the observed annular-mode directions:
    # the bias, which is not aligned with those patterns, stays suppressed.
    ap.add_argument("--mode_relax_beta", type=float, default=0.0, help="0 = off; fraction of the nudge undone along the NAM/SAM EOF1 directions")
    ap.add_argument("--eof_cache", default=str(PSF / "nam_sam_eof_cache_v2_10y.npz"))
    ap.add_argument("--pert_kcut", type=int, default=20)
    ap.add_argument("--pert_scale", type=float, default=1.0)
    ap.add_argument("--mid_damp", type=float, default=0.54)
    ap.add_argument("--var_scale", default="2m_temperature=0.70,mean_sea_level_pressure=2.8")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = args.device
    torch.manual_seed(args.seed)
    random.seed(args.seed)   # _doy_clim_norm shuffles donor years with the global RNG
    variables = list(MODEL_VARIABLES)
    vi = {v: variables.index(v) for v in FIELDS}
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

    ky = torch.fft.fftfreq(120).view(120, 1) * 120.0
    kx = torch.fft.rfftfreq(240).view(1, 121) * 240.0
    ktot = torch.sqrt(ky ** 2 + kx ** 2)
    kmask = (0.5 * (1 + torch.cos(torch.clamp((ktot - args.pert_kcut) / 4.0, 0, 1) * math.pi))).to(device)
    band = ((ktot >= 8) & (ktot <= args.pert_kcut)).to(device)
    kmask = torch.where(band, kmask * args.mid_damp, kmask)
    # mask for the slow, large-scale-only component
    if args.slow_mzonal > 0:
        mz = kx.abs().expand_as(ktot)            # zonal wavenumber |m|
        slow_mask = (0.5 * (1 + torch.cos(torch.clamp((mz - args.slow_mzonal) / 2.0, 0, 1) * math.pi))).to(device)
    else:
        slow_mask = (0.5 * (1 + torch.cos(torch.clamp((ktot - args.slow_kcut) / 3.0, 0, 1) * math.pi))).to(device)
    relax_mask = (0.5 * (1 + torch.cos(torch.clamp((ktot - args.nudge_relax_k) / 3.0, 0, 1) * math.pi))).to(device)

    # --- annular-mode directions (unit vectors on the Z500 field, area-weighted) ---
    mode_vecs = None
    if args.mode_relax_beta > 0:
        ec = np.load(args.eof_cache, allow_pickle=True)
        ez = ec["era_z"].astype(np.float64); edoy = ec["era_doy"].astype(np.float64)
        elat = ec["lat"].astype(np.float64)
        t = 2 * np.pi * edoy / 365.25
        A = np.stack([np.ones_like(t)] + [f(h * t) for h in (1, 2, 3) for f in (np.cos, np.sin)], 1)
        c, *_ = np.linalg.lstsq(A, ez.reshape(ez.shape[0], -1), rcond=None)
        anom = (ez.reshape(ez.shape[0], -1) - A @ c).reshape(ez.shape)
        vecs = []
        for lo, hi in [(20, 90), (-90, -20)]:
            m = (elat >= lo) & (elat <= hi)
            w = np.sqrt(np.cos(np.deg2rad(elat[m])))[None, :, None]
            X = (anom[:, m, :] * w).reshape(anom.shape[0], -1)
            X = X - X.mean(0)
            _, _, Vt = np.linalg.svd(X, full_matrices=False)
            full = np.zeros((elat.size, ez.shape[2]), dtype=np.float32)
            full[m] = (Vt[0].reshape(m.sum(), ez.shape[2]) * w[0])
            full /= np.linalg.norm(full) + 1e-12
            vecs.append(full)
        mode_vecs = torch.tensor(np.stack(vecs), device=device)      # (2,H,W) orthonormal-ish
        jz_idx = variables.index("geopotential_500")
        print(f"[gen-climate] mode-targeted relaxation on NAM/SAM EOF1, beta={args.mode_relax_beta}", flush=True)
    vscale = torch.ones(1, len(variables), 1, 1, device=device)
    for it in filter(None, args.var_scale.split(",")):
        nm, val = it.split("="); vscale[0, variables.index(nm.strip()), 0, 0] = float(val)

    train_index = _build_train_index(os.path.join(args.root_dir, "train"))
    p0 = os.path.join(args.root_dir, args.split, args.ic)
    fi0 = _parse_stem(args.ic)[1]
    x0 = transform(torch.tensor(get_data_given_path(p0, variables)).float()).unsqueeze(0).to(device)
    doy0 = float(_doy_from_file_idx(fi0))
    B = args.n_members
    x = x0.repeat(B, 1, 1, 1); pert = None; pert_slow = None
    n_steps = int(round(args.n_years * 365.25 * 4))
    n_save = n_steps // args.save_every
    H, W = x.shape[-2], x.shape[-1]
    print(f"[gen-climate] {args.n_years}y = {n_steps} steps, {B} members, saving {n_save} daily frames", flush=True)

    keep = bool(args.save_fields)
    store = ({k: np.zeros((n_save, H, W), dtype=np.float32) for k in FIELDS.values()} if keep
             else {k: np.zeros((1, H, W), dtype=np.float32) for k in FIELDS.values()})
    ens_mean_z = np.zeros((n_save if keep else 1, H, W), dtype=np.float32)
    ens_std_z = np.zeros((n_save if keep else 1, H, W), dtype=np.float32)
    # always-kept cheap diagnostics for very long runs
    gm_z = np.zeros((B, n_save), dtype=np.float32)       # global-mean Z500
    sd_z = np.zeros((B, n_save), dtype=np.float32)       # spatial sd of Z500 (blow-up detector)
    nh_z = np.zeros((B, n_save), dtype=np.float32)       # 30-60N mean Z500
    doys = np.zeros(n_save, dtype=np.float64)
    gm_t2m = np.zeros((B, n_save), dtype=np.float32)
    clim_cache: Dict[int, torch.Tensor] = {}
    lat_grid = np.linspace(-90, 90, H)
    si = 0
    with torch.no_grad():
        for t in range(n_steps):
            lead = torch.full((B,), float((t + 1) * 6), device=device)
            doy_v = ((doy0 - 1.0 + (t + 1) * 6.0 / 24.0) % 365.25) + 1.0
            doy = torch.full((B,), doy_v, device=device)
            tgt = fi0 + t + 1
            key = tgt % 1460
            if key not in clim_cache:
                clim_cache[key] = _doy_clim_norm(train_index, tgt, variables, transform, exclude_year=args.year)
            climt = clim_cache[key].to(device)
            climB = climt.unsqueeze(0).repeat(B, 1, 1, 1)
            if mode_vecs is not None:
                y_trunk = model.trunk_step(x, variables, interval_hours=6.0)
                x_nudged, _ = model.step(x, variables, doy=doy, lead_hours=lead,
                                         clim=climB, interval_hours=6.0)
                inc = x_nudged - y_trunk                       # what the nudge did
                # undo only the component of the Z500 nudge along the NAM/SAM patterns
                incz = inc[:, jz_idx]                          # (B,H,W)
                proj = torch.einsum("bhw,mhw->bm", incz, mode_vecs)
                back = torch.einsum("bm,mhw->bhw", proj, mode_vecs)
                x = x_nudged.clone()
                x[:, jz_idx] = x_nudged[:, jz_idx] - args.mode_relax_beta * back
            elif args.nudge_relax_beta > 0:
                y_trunk = model.trunk_step(x, variables, interval_hours=6.0)
                x_nudged, _ = model.step(x, variables, doy=doy, lead_hours=lead,
                                         clim=climB, interval_hours=6.0)
                # undo a fraction of the nudge increment at large scales only
                inc = x_nudged - y_trunk
                INC = torch.fft.rfft2(inc, norm="ortho") * relax_mask
                x = x_nudged - args.nudge_relax_beta * torch.fft.irfft2(
                    INC, s=inc.shape[-2:], norm="ortho")
            else:
                x, _ = model.step(x, variables, doy=doy, lead_hours=lead,
                                  clim=climB, interval_hours=6.0)
            p_raw = gen(x)
            Praw = torch.fft.rfft2(p_raw, norm="ortho")
            p_new = torch.fft.irfft2(Praw * kmask, s=p_raw.shape[-2:], norm="ortho")
            pert = p_new if pert is None else args.pert_rho * pert + math.sqrt(1 - args.pert_rho ** 2) * p_new
            total = pert
            if args.slow_rho > 0:
                p_slow_new = torch.fft.irfft2(Praw * kmask * slow_mask, s=p_raw.shape[-2:], norm="ortho")
                r2 = args.slow_rho
                pert_slow = (p_slow_new if pert_slow is None
                             else r2 * pert_slow + math.sqrt(1 - r2 * r2) * p_slow_new)
                f = args.slow_frac
                # rescale the slow component to the fast component's amplitude, then
                # mix as independent parts so the total variance is unchanged
                s_f = pert.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
                s_s = pert_slow.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
                total = math.sqrt(1 - f) * pert + math.sqrt(f) * pert_slow * (s_f / s_s)
            x = x + args.pert_scale * vscale * total
            if (t + 1) % args.save_every == 0 and si < n_save:
                xc = x.cpu().numpy()
                jz = vi["geopotential_500"]; jt = vi["2m_temperature"]
                zz = xc[:, jz] * std[jz] + mean[jz]
                if keep:
                    for vk, tag in FIELDS.items():
                        j = vi[vk]
                        store[tag][si] = xc[0, j] * std[j] + mean[j]
                    ens_mean_z[si] = zz.mean(0); ens_std_z[si] = zz.std(0)
                gm_t2m[:, si] = (xc[:, jt] * std[jt] + mean[jt]).mean(axis=(-2, -1))
                gm_z[:, si] = zz.mean(axis=(-2, -1))
                sd_z[:, si] = zz.std(axis=(-2, -1))
                nhm = (lat_grid >= 30) & (lat_grid <= 60)
                nh_z[:, si] = zz[:, nhm, :].mean(axis=(-2, -1))
                doys[si] = doy_v
                si += 1
                if si % 365 == 0:
                    print(f"  year {si//365}: Z500 mean={store['z'][si-1].mean()/9.80665/10:.0f} dam "
                          f"T2m gm={store['t2m'][si-1].mean():.1f} K", flush=True)

    out = args.out or str(PSF / "gen_climate_cache_10y.npz")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    lat = np.linspace(-90, 90, H); lon = np.linspace(0, 360, W, endpoint=False)
    payload = dict(gen_doy=doys[:si], gm_t2m=gm_t2m[:, :si], gm_z=gm_z[:, :si],
                   sd_z=sd_z[:, :si], nh_z=nh_z[:, :si], lat=lat, lon=lon,
                   n_years=args.n_years, n_members=B, ic=args.ic,
                   save_every=args.save_every, cfg=str(vars(args)))
    if keep:
        payload.update(gen_z=store["z"][:si], gen_mslp=store["mslp"][:si], gen_t2m=store["t2m"][:si],
                       ens_mean_z=ens_mean_z[:si], ens_std_z=ens_std_z[:si])
    np.savez_compressed(out, **payload)
    print(f"wrote {out} ({si} frames)", flush=True)


if __name__ == "__main__":
    main()
