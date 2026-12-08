#!/usr/bin/env python3
"""Day-30 Z500 anomaly fields: ERA5 vs deterministic wrapper vs generative members.

Fig 2 argues from ACC/RMSESS curves that the deterministic wrapper is climatology
in disguise. That is abstract. This produces the fields themselves, from ONE
initial condition integrated to ONE lead, so the three can be shown side by side
at the same valid time:

    ERA5 truth            — real synoptic anomalies
    deterministic Rescene — anomaly amplitude collapses toward zero
    generative member     — weather-like anomalies of the right amplitude
    generative ens-mean   — smooth again, which is what a calibrated long-lead
                            ensemble mean SHOULD look like

All four are anomalies from the same day-of-year climatology, so the comparison
is exactly the quantity ACC is computed on.
"""
from __future__ import annotations
import random
import argparse, math, os
from pathlib import Path
import sys

import numpy as np
import torch
from torchvision.transforms import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import DATA_DIR, NORM_DIR, PSF, ROOT  # noqa
sys.path.insert(0, str(ROOT))
from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES  # noqa
from stormer.data.iterative_dataset import get_data_given_path  # noqa
from stormer.models.hub.rescene_longterm import ResceneSimulator  # noqa
from train_rescene_longterm import _doy_from_file_idx, _parse_stem, load_frozen_trunk  # noqa
from infer_rescene_longterm import _build_train_index, _doy_clim_norm  # noqa
from train_rescene_generative import SpectralGenHead  # noqa
from compare_stormer_acc import _load_climatology_doy  # noqa

# The anomaly reference MUST be the WeatherBench-2 evaluation climatology, the same
# one Fig 2's ACC curves use. Using the model's own train-year conditioning
# climatology instead would subtract the very field the slow clock is nudged
# toward, which inflates both the apparent anomaly and the apparent ACC.
DEFAULT_CLIM = str(ROOT / "wb2_climatology_1990_2017_1.5deg"
                   / "era5_climatology_1990_2017_240x121_dailymean.nc")


G = 9.80665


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
    ap.add_argument("--lead_days", type=int, default=30, help="lead at which the maps are saved")
    ap.add_argument("--max_lead_days", type=int, default=60)
    ap.add_argument("--stat_leads", type=int, nargs="+", default=[3, 7, 14, 30, 45, 60])
    ap.add_argument("--n_ics", type=int, default=6, help="ICs over which the amplitude statistics are averaged")
    ap.add_argument("--n_members", type=int, default=8)
    # deployed inference constants
    ap.add_argument("--pert_rho", type=float, default=0.9)
    ap.add_argument("--pert_kcut", type=int, default=20)
    ap.add_argument("--pert_scale", type=float, default=1.0)
    ap.add_argument("--mid_damp", type=float, default=0.54)
    ap.add_argument("--var_scale", default="2m_temperature=0.70,mean_sea_level_pressure=2.8")
    ap.add_argument("--climatology", default=DEFAULT_CLIM)
    ap.add_argument("--out", default=str(PSF / "fig2_day30_fields.npz"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device
    torch.manual_seed(0)
    random.seed(0)           # _doy_clim_norm shuffles donor years with the global RNG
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
    kmask = (0.5 * (1 + torch.cos(torch.clamp((ktot - args.pert_kcut) / 4.0, 0, 1) * math.pi))).to(device)
    band = ((ktot >= 8) & (ktot <= args.pert_kcut)).to(device)
    kmask = torch.where(band, kmask * args.mid_damp, kmask)
    vscale = torch.ones(1, len(variables), 1, 1, device=device)
    for it in filter(None, args.var_scale.split(",")):
        nm, val = it.split("="); vscale[0, variables.index(nm.strip()), 0, 0] = float(val)

    train_index = _build_train_index(os.path.join(args.root_dir, "train"))
    lat = np.linspace(-90, 90, H); lon = np.linspace(0, 360, W, endpoint=False)
    wlat = np.cos(np.deg2rad(lat))[:, None]; wlat = wlat / wlat.mean()
    clim_lut = _load_climatology_doy(args.climatology, ["geopotential_500"])["geopotential_500"]
    to_dam = lambda z: (z * std[jz] + mean[jz]) / (10 * G)

    def rms(a):
        return float(np.sqrt((a ** 2 * wlat).mean()))

    def band_rms(a, lo, hi):
        f = a * np.sqrt(wlat)
        F = np.fft.rfft2(f, norm="ortho")
        kyy = np.fft.fftfreq(H)[:, None] * H
        kxx = np.fft.rfftfreq(W)[None, :] * W
        k = np.sqrt(kyy ** 2 + kxx ** 2)
        return float(np.sqrt((np.abs(F) ** 2 * ((k >= lo) & (k <= hi))).sum()))

    # ICs spread through the verification year, each needing max_lead_days of truth
    from glob import glob
    paths = sorted(glob(os.path.join(args.root_dir, args.split, f"{args.year}_*.h5")))
    by_idx = {_parse_stem(pp)[1]: pp for pp in paths}
    need = args.max_lead_days * 4
    ok = [fi for fi in sorted(by_idx) if (fi + need) in by_idx]
    step_ic = max(1, len(ok) // args.n_ics)
    ics = ok[::step_ic][: args.n_ics]
    print(f"[fig2] {len(ics)} ICs {ics}, {args.n_members} members, to day {args.max_lead_days}", flush=True)

    BANDS = [(1, 7), (8, 19), (20, 60)]
    KEYS = ["det", "mem", "ens"]
    amp = {k: np.full((len(ics), len(args.stat_leads)), np.nan) for k in KEYS}
    bnd = {k: np.full((len(ics), len(BANDS)), np.nan) for k in KEYS}   # at args.lead_days
    maps = {}

    for ci, fi0 in enumerate(ics):
        torch.manual_seed(100 + ci)
        x0 = transform(torch.tensor(get_data_given_path(by_idx[fi0], variables)).float()).unsqueeze(0).to(device)
        doy0 = float(_doy_from_file_idx(fi0))
        B = args.n_members
        xd = x0.clone(); xg = x0.repeat(B, 1, 1, 1); pert = None
        want = {d * 4: d for d in set(args.stat_leads) | {args.lead_days}}
        with torch.no_grad():
            for t in range(args.max_lead_days * 4):
                lead = float((t + 1) * 6)
                doy_v = ((doy0 - 1.0 + (t + 1) * 0.25) % 365.25) + 1.0
                cl = _doy_clim_norm(train_index, fi0 + t + 1, variables, transform,
                                    exclude_year=args.year).to(device)
                xd, _ = model.step(xd, variables, doy=torch.full((1,), doy_v, device=device),
                                   lead_hours=torch.full((1,), lead, device=device),
                                   clim=cl.unsqueeze(0), interval_hours=6.0)
                x_slow, _ = model.step(xg, variables, doy=torch.full((B,), doy_v, device=device),
                                       lead_hours=torch.full((B,), lead, device=device),
                                       clim=cl.unsqueeze(0).repeat(B, 1, 1, 1), interval_hours=6.0)
                p_new = gen(x_slow)
                Pf = torch.fft.rfft2(p_new, norm="ortho") * kmask
                p_new = torch.fft.irfft2(Pf, s=p_new.shape[-2:], norm="ortho")
                pert = p_new if pert is None else args.pert_rho * pert + math.sqrt(1 - args.pert_rho ** 2) * p_new
                xg = x_slow + args.pert_scale * vscale * pert

                if (t + 1) in want:
                    dday = want[t + 1]
                    tgt = fi0 + t + 1
                    clim = clim_lut[min(max(int(_doy_from_file_idx(tgt)), 1), 366)] / (10 * G)
                    truth = get_data_given_path(by_idx[tgt], variables)[jz] / (10 * G)
                    a_t = truth - clim
                    a_d = to_dam(xd[0, jz].cpu().numpy()) - clim
                    mm = np.stack([to_dam(xg[i, jz].cpu().numpy()) for i in range(B)]) - clim[None]
                    a_m, a_e = mm[0], mm.mean(0)
                    if dday in args.stat_leads:
                        li = args.stat_leads.index(dday)
                        r0 = rms(a_t)
                        for k, aa in zip(KEYS, (a_d, a_m, a_e)):
                            amp[k][ci, li] = 100 * rms(aa) / r0
                    if dday == args.lead_days:
                        for k, aa in zip(KEYS, (a_d, a_m, a_e)):
                            for bi, (lo_, hi_) in enumerate(BANDS):
                                bnd[k][ci, bi] = 100 * band_rms(aa, lo_, hi_) / band_rms(a_t, lo_, hi_)
                        if ci == 0:      # keep the fields of the first IC for the maps
                            maps = dict(a_truth=a_t, a_det=a_d, a_mem=mm, a_ens=a_e, clim=clim)
        print(f"  IC {ci+1}/{len(ics)} ({fi0}) done — day{args.lead_days} amplitude "
              f"det {amp['det'][ci, args.stat_leads.index(args.lead_days)]:.0f}% "
              f"mem {amp['mem'][ci, args.stat_leads.index(args.lead_days)]:.0f}%", flush=True)

    np.savez_compressed(args.out, lat=lat, lon=lon, lead_days=args.lead_days, ics=np.array(ics),
                        stat_leads=np.array(args.stat_leads), bands=np.array(BANDS),
                        **maps, **{f"amp_{k}": amp[k] for k in KEYS},
                        **{f"bnd_{k}": bnd[k] for k in KEYS})
    print(f"\nZ500 anomaly amplitude, % of ERA5 (mean over {len(ics)} ICs)")
    print("  lead(d) " + " ".join(f"{d:>7d}" for d in args.stat_leads))
    for k, nm in [("det", "determ."), ("mem", "member"), ("ens", "ens-mean")]:
        print(f"  {nm:8s}" + " ".join(f"{np.nanmean(amp[k][:, i]):7.0f}" for i in range(len(args.stat_leads))))
    print(f"\nby scale at day {args.lead_days} (% of ERA5): k1-7 / k8-19 / k>=20")
    for k, nm in [("det", "determ."), ("mem", "member"), ("ens", "ens-mean")]:
        print(f"  {nm:8s} " + " / ".join(f"{np.nanmean(bnd[k][:, i]):5.0f}" for i in range(len(BANDS))))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
