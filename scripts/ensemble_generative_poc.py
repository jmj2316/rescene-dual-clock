#!/usr/bin/env python3
"""Phase-2 inference: free-running ensemble with the LEARNED GenHead (novel
generation), not analog resampling.

Backbone (frozen): trunk + deterministic slow clock, nudged to the DOY
climatology MEAN -> stable ensemble mean. Each step, each member m gets a NOVEL
learned perturbation x_m += GenHead(x_det, z_m), z_m ~ N(0,1). Reruns the same
diagnostics as the analog PoC (spread vs lead, member spectrum, per-member/truth
fields for CRPS) but with generated — not real-analog — variability.

Saves ensemble_generative.npz with the same keys as ensemble_analog_poc so the
existing plot/eval scripts work unchanged.
"""
from __future__ import annotations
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
from train_rescene_generative import GenHead, SpectralGenHead  # noqa

TRACK = {"geopotential_500": "Z500", "2m_temperature": "T2m", "mean_sea_level_pressure": "MSLP"}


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
    ap.add_argument("--n_members", type=int, default=16)
    ap.add_argument("--n_steps", type=int, default=360)
    ap.add_argument("--pert_scale", type=float, default=1.0)  # multiply learned perturbation (tune spread)
    # AR(1) temporal correlation of the perturbation (SPPT-style). Independent
    # draws every 6 h random-walk small scales upward; a correlated perturbation
    # evolves as a coherent pattern and does not accumulate grid-scale energy.
    ap.add_argument("--pert_rho", type=float, default=0.9)
    # Inject the perturbation ONLY at large/synoptic scales and let the trunk's own
    # dynamics cascade energy down to small scales (as the real atmosphere does).
    # Directly forcing small scales every 6 h piles up grid-scale energy the trunk
    # cannot dissipate. k_cut = highest radial bin index that is perturbed.
    ap.add_argument("--pert_kcut", type=int, default=0, help="0=off; else zero the spectral envelope above this bin")
    # Post-hoc per-variable amplitude calibration: "name=factor,name=factor".
    # A single learned scalar cannot calibrate every field (each has a different
    # 6-h uncertainty); these factors are set from the measured spread/skill.
    ap.add_argument("--var_scale", default="", help="e.g. '2m_temperature=0.7,mean_sea_level_pressure=2.5'")
    # Extra damping of the band just below the cutoff, where energy piles up.
    ap.add_argument("--mid_damp", type=float, default=1.0, help="<1 damps wavenumbers 8..kcut")
    ap.add_argument("--save_leads_d", type=int, nargs="+", default=[1, 3, 7, 14, 30, 60, 90])
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    # number of donor years averaged into the nudge-target climatology (4 = historical default; the
    # target then carries ~1/4 of a weather anomaly as sampling noise)
    ap.add_argument("--clim_pick", type=int, default=4)
    args = ap.parse_args()

    device = args.device
    torch.manual_seed(args.seed)
    variables = list(MODEL_VARIABLES)
    vi = {v: variables.index(v) for v in TRACK}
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
    gblob = torch.load(args.gen_ckpt, map_location="cpu", weights_only=False)
    gargs = gblob.get("args", {})
    gtype = gargs.get("gen_type", "cnn")
    if gtype == "spectral":
        gen = SpectralGenHead(len(variables), n_rad=int(gargs.get("n_rad", 24)),
                              out_scale=float(gargs.get("out_scale", 0.5))).to(device).eval()
    else:
        gen = GenHead(len(variables), n_z=int(gargs.get("n_z", 8)), out_scale=float(gargs.get("out_scale", 0.5)),
                      z_blur=int(gargs.get("z_blur", 5))).to(device).eval()
    gen.load_state_dict(gblob["gen_state_dict"])
    kcut_mask = None
    if args.pert_kcut > 0:
        # smooth spectral low-pass on the PERTURBATION: keep total wavenumbers up to
        # pert_kcut, taper over the next 4, zero above. Applied in the rollout.
        ky = torch.fft.fftfreq(120).view(120, 1) * 120.0
        kx = torch.fft.rfftfreq(240).view(1, 121) * 240.0
        ktot = torch.sqrt(ky ** 2 + kx ** 2)
        kc = float(args.pert_kcut)
        kcut_mask = (0.5 * (1.0 + torch.cos(torch.clamp((ktot - kc) / 4.0, 0, 1) * math.pi))).to(device)
        if args.mid_damp != 1.0:
            band = ((ktot >= 8) & (ktot <= kc)).to(device)
            kcut_mask = torch.where(band, kcut_mask * args.mid_damp, kcut_mask)
            print(f"[gen] mid band (k 8-{args.pert_kcut}) damped x{args.mid_damp}", flush=True)
        print(f"[gen] perturbation low-passed at total wavenumber {args.pert_kcut} (taper 4)", flush=True)
    # per-variable amplitude factors
    vscale = torch.ones(1, len(variables), 1, 1, device=device)
    if args.var_scale:
        for item in args.var_scale.split(","):
            nm, val = item.split("="); vscale[0, variables.index(nm.strip()), 0, 0] = float(val)
        print(f"[gen] per-variable scale overrides: {args.var_scale}", flush=True)
    print(f"loaded gen ({gtype}, epoch {gblob.get('epoch')}, val_ES {gblob.get('val_ES'):.3f}) "
          f"pert_scale={args.pert_scale} rho={args.pert_rho}", flush=True)

    train_index = _build_train_index(os.path.join(args.root_dir, "train"))
    p0 = os.path.join(args.root_dir, args.split, args.ic)
    fi0 = _parse_stem(args.ic)[1]
    x0 = transform(torch.tensor(get_data_given_path(p0, variables)).float()).unsqueeze(0).to(device)
    doy0 = float(_doy_from_file_idx(fi0))
    B = args.n_members
    x = x0.repeat(B, 1, 1, 1)
    lat = np.linspace(-90, 90, x.shape[-2])

    save_steps = {d * 4: d for d in args.save_leads_d}
    clim_cache: Dict[int, torch.Tensor] = {}
    ens_mean = {v: {} for v in TRACK}; ens_std = {v: {} for v in TRACK}
    members_at = {v: {} for v in TRACK}; truth_at = {v: {} for v in TRACK}
    member_z500 = {m: np.zeros((args.n_steps, x.shape[-2], x.shape[-1]), dtype=np.float32) for m in (0, 1)}
    gm_t2m = np.zeros((B, args.n_steps))

    with torch.no_grad():
        for t in range(args.n_steps):
            lead = torch.full((B,), float((t + 1) * 6), device=device)
            doy = torch.full((B,), ((doy0 - 1.0 + (t + 1) * 6.0 / 24.0) % 365.25) + 1.0, device=device)
            tgt_fi = fi0 + t + 1
            if tgt_fi not in clim_cache:
                clim_cache[tgt_fi] = _doy_clim_norm(train_index, tgt_fi, variables, transform, exclude_year=args.year, n_pick=args.clim_pick)
            clim = clim_cache[tgt_fi].to(device).unsqueeze(0).repeat(B, 1, 1, 1)
            x, _ = model.step(x, variables, doy=doy, lead_hours=lead, clim=clim,
                              analog_boundary=None, interval_hours=6.0)
            # LEARNED novel perturbation, AR(1)-correlated in time
            p_new = gen(x)
            if kcut_mask is not None:
                P = torch.fft.rfft2(p_new, norm="ortho") * kcut_mask
                p_new = torch.fft.irfft2(P, s=p_new.shape[-2:], norm="ortho")
            if t == 0 or args.pert_rho <= 0:
                pert = p_new
            else:
                r = args.pert_rho
                pert = r * pert + math.sqrt(1.0 - r * r) * p_new
            x = x + args.pert_scale * vscale * pert

            gm_t2m[:, t] = x[:, vi["2m_temperature"]].mean(dim=(-2, -1)).cpu().numpy()
            for m in (0, 1):
                member_z500[m][t] = x[m, vi["geopotential_500"]].cpu().numpy()
            if (t + 1) in save_steps:
                d = save_steps[t + 1]
                tp = os.path.join(args.root_dir, args.split, f"{args.year}_{tgt_fi:04d}.h5")
                truth_norm = transform(torch.tensor(get_data_given_path(tp, variables)).float()) if os.path.exists(tp) else None
                for v, j in vi.items():
                    ens_mean[v][d] = x[:, j].mean(0).cpu().numpy()
                    ens_std[v][d] = x[:, j].std(0).cpu().numpy()
                    members_at[v][d] = x[:, j].cpu().numpy().astype(np.float32)
                    if truth_norm is not None:
                        truth_at[v][d] = truth_norm[j].numpy().astype(np.float32)
                print(f"  lead {d}d: Z500 spread={float(x[:, vi['geopotential_500']].std(0).mean()):.3f} "
                      f"T2m gm-spread={float(gm_t2m[:, t].std()):.4f}", flush=True)

    out = args.out or str(PSF / "ensemble_generative.npz")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    save = {"lat": lat, "n_members": B, "member_years": np.array([-2] * B),
            "save_leads_d": np.array(args.save_leads_d), "gm_t2m": gm_t2m,
            "member0_z500": member_z500[0], "member1_z500": member_z500[1],
            "norm_mean": mean, "norm_std": std,
            "track_idx": np.array([variables.index(v) for v in TRACK]),
            "track_names": np.array(list(TRACK.keys()))}
    for v in TRACK:
        for d in args.save_leads_d:
            if d in ens_mean[v]:
                save[f"ensmean_{v}_{d}d"] = ens_mean[v][d]
                save[f"ensstd_{v}_{d}d"] = ens_std[v][d]
                save[f"members_{v}_{d}d"] = members_at[v][d]
                if d in truth_at[v]:
                    save[f"truth_{v}_{d}d"] = truth_at[v][d]
    np.savez_compressed(out, **save)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
