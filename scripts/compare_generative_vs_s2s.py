#!/usr/bin/env python3
"""S2S verification of the GENERATIVE ensemble, same protocol as the
deterministic Rescene-vs-IFS comparison (many ICs, leads 25-45 d, ECMWF IFS S2S and
climatology as references).

Per IC and lead we score:
  ens-mean RMSE  (comparable to the deterministic Rescene and to IFS)
  member RMSE    (a single realisation — the honest "one forecast" number)
  CRPS           (probabilistic; ensemble vs climatology distribution)
  spread/skill

Ensemble members share the batch dimension; the generative head is applied every
6 h with AR(1) correlation, spectral low-pass and per-variable calibration —
identical to the tuned inference configuration.
"""
from __future__ import annotations
import argparse, json, math, os
from glob import glob
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torchvision.transforms import transforms

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_DIR, NORM_DIR, S2S_JSON  # noqa
from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES  # noqa
from stormer.data.iterative_dataset import get_data_given_path  # noqa
from stormer.models.hub.rescene_longterm import ResceneSimulator  # noqa
from stormer.utils.ifs_s2s_support import npz_path_for_init_lead  # noqa
from train_rescene_longterm import _doy_from_file_idx, _parse_stem, load_frozen_trunk  # noqa
from infer_rescene_longterm import _build_train_index, _doy_clim_norm  # noqa
from train_rescene_generative import GenHead, SpectralGenHead  # noqa

REPORT = [("geopotential_500", "Z500", "m²/s²", 1.0),
          ("temperature_850", "T850", "K", 1.0),
          ("mean_sea_level_pressure", "MSLP", "hPa", 0.01),
          ("specific_humidity_700", "Q700", "g/kg", 1000.0)]


def latw(nlat, device=None):
    lat = np.linspace(-90, 90, nlat); w = np.cos(np.deg2rad(lat)); w /= w.mean()
    return w[:, None]


def wrmse(a, b, w, sc=1.0):
    return float(np.sqrt((((a - b) * sc) ** 2 * w).mean()))


def wacc(f, y, c, w):
    """Area-weighted anomaly correlation of forecast f vs truth y about climatology c.
    Amplitude-invariant: unlike RMSE it cannot be improved by damping the forecast."""
    fa = f - c; ya = y - c
    fa = fa - (fa * w).mean(); ya = ya - (ya * w).mean()
    num = float((w * fa * ya).mean())
    den = float(np.sqrt((w * fa * fa).mean() * (w * ya * ya).mean()))
    return num / den if den > 0 else float("nan")


def wcrps(mem, y, w, sc=1.0):
    M = mem.shape[0]
    t1 = np.mean(np.abs(mem - y[None]), 0)
    dd = np.abs(mem[:, None] - mem[None]).mean((0, 1))
    return float((((t1 - 0.5 * dd) * sc) * w).mean())


def load_ifs(npz_dir, stem, lead_h, var):
    p = npz_path_for_init_lead(npz_dir, stem, lead_h)
    if not os.path.exists(p):
        return None
    d = np.load(p)
    return d[var] if var in d else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow_ckpt", required=True)
    ap.add_argument("--gen_ckpt", required=True)
    ap.add_argument("--ema_pth", default=DEFAULT_EMA050)
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--norm_dir", default=str(NORM_DIR))
    ap.add_argument("--ifs_npz_dir", default=str(ROOT / "ifs_s2s_npz/ecmwf_2022"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--lead_days", type=int, nargs="+", default=[25, 30, 35, 40, 45])
    ap.add_argument("--n_ics", type=int, default=20)
    ap.add_argument("--n_members", type=int, default=8)
    ap.add_argument("--pert_rho", type=float, default=0.9)
    ap.add_argument("--pert_kcut", type=int, default=20)
    ap.add_argument("--pert_scale", type=float, default=1.0)
    ap.add_argument("--mid_damp", type=float, default=0.55)
    ap.add_argument("--var_scale", default="2m_temperature=0.70,mean_sea_level_pressure=2.7")
    ap.add_argument("--out", default=str(S2S_JSON),
                    help="S2S verification table (RMSE + CRPS + ACC). This single file is "
                         "read by plot_fig5_forecast.py, plot_s2s_honest.py and "
                         "plot_gen_vs_s2s.py; override the location with $RESCENE_S2S_JSON.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device
    variables = list(MODEL_VARIABLES)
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
    gen = SpectralGenHead(len(variables), n_rad=int(ga.get("n_rad", 24)), out_scale=float(ga.get("out_scale", 0.5))).to(device).eval()
    gen.load_state_dict(gb["gen_state_dict"])

    # perturbation shaping (same as tuned inference)
    ky = torch.fft.fftfreq(120).view(120, 1) * 120.0
    kx = torch.fft.rfftfreq(240).view(1, 121) * 240.0
    ktot = torch.sqrt(ky ** 2 + kx ** 2)
    kmask = (0.5 * (1 + torch.cos(torch.clamp((ktot - args.pert_kcut) / 4.0, 0, 1) * math.pi))).to(device)
    band = ((ktot >= 8) & (ktot <= args.pert_kcut)).to(device)
    kmask = torch.where(band, kmask * args.mid_damp, kmask)
    vscale = torch.ones(1, len(variables), 1, 1, device=device)
    for item in filter(None, args.var_scale.split(",")):
        nm, val = item.split("="); vscale[0, variables.index(nm.strip()), 0, 0] = float(val)

    train_index = _build_train_index(os.path.join(args.root_dir, "train"))
    paths = sorted(glob(os.path.join(args.root_dir, args.split, f"{args.year}_*.h5")))
    by_idx = {_parse_stem(p)[1]: p for p in paths}
    lead_hours = [d * 24 for d in args.lead_days]
    max_steps = max(lead_hours) // 6
    ics = [fi for fi in sorted(by_idx) if all((fi + s) in by_idx for s in range(1, max_steps + 1))]
    # keep only ICs for which the IFS S2S file exists (weekly inits), so the
    # comparison is like-for-like with the deterministic Rescene-vs-IFS study
    def has_ifs(fi):
        st = f"{args.year}{int(_doy_from_file_idx(fi)):03d}"
        return os.path.exists(npz_path_for_init_lead(args.ifs_npz_dir, st, lead_hours[0]))
    ics_ifs = [fi for fi in ics if has_ifs(fi)]
    if ics_ifs:
        ics = ics_ifs
        print(f"[gen-s2s] {len(ics)} ICs have matching IFS files", flush=True)
    step = max(1, len(ics) // args.n_ics)
    ics = ics[::step][: args.n_ics]
    print(f"[gen-s2s] {len(ics)} ICs x {args.n_members} members, leads {args.lead_days} d", flush=True)

    w = latw(120)
    vi = {n: variables.index(n) for n, *_ in REPORT}
    acc = {lh: {n: {"ens": [], "mem": [], "crps": [], "ifs": [], "clim": [], "spread": [],
                    "acc_ens": [], "acc_mem": [], "acc_ifs": [], "acc_pers": [], "pers": []}
                for n, *_ in REPORT} for lh in lead_hours}
    B = args.n_members
    for ii, fi in enumerate(ics):
        p0 = by_idx[fi]
        x0 = transform(torch.tensor(get_data_given_path(p0, variables)).float()).unsqueeze(0).to(device)
        doy0 = float(_doy_from_file_idx(fi))
        x = x0.repeat(B, 1, 1, 1); pert = None
        clim_cache: Dict[int, torch.Tensor] = {}
        # IFS npz are named <year><doy3>_l<lead5>.npz (e.g. 2022003_l00600.npz),
        # while our h5 stems are <year>_<file_idx>. Convert.
        stem = f"{args.year}{int(_doy_from_file_idx(fi)):03d}"
        with torch.no_grad():
            for t in range(max_steps):
                lead = torch.full((B,), float((t + 1) * 6), device=device)
                doy = torch.full((B,), ((doy0 - 1.0 + (t + 1) * 6.0 / 24.0) % 365.25) + 1.0, device=device)
                tgt = fi + t + 1
                if tgt not in clim_cache:
                    clim_cache[tgt] = _doy_clim_norm(train_index, tgt, variables, transform, exclude_year=args.year)
                climt = clim_cache[tgt].to(device)
                x, _ = model.step(x, variables, doy=doy, lead_hours=lead, clim=climt.unsqueeze(0).repeat(B, 1, 1, 1),
                                  interval_hours=6.0)
                p_new = gen(x)
                P = torch.fft.rfft2(p_new, norm="ortho") * kmask
                p_new = torch.fft.irfft2(P, s=p_new.shape[-2:], norm="ortho")
                pert = p_new if pert is None else args.pert_rho * pert + math.sqrt(1 - args.pert_rho ** 2) * p_new
                x = x + args.pert_scale * vscale * pert
                lh = (t + 1) * 6
                if lh not in lead_hours:
                    continue
                truth_n = transform(torch.tensor(get_data_given_path(by_idx[tgt], variables)).float()).numpy()
                x0_n = transform(torch.tensor(get_data_given_path(p0, variables)).float()).numpy()
                xm = x.cpu().numpy()
                for name, lab, unit, sc in REPORT:
                    j = vi[name]
                    truth = truth_n[j] * std[j] + mean[j]
                    mem = xm[:, j] * std[j] + mean[j]
                    em = mem.mean(0)
                    cl = climt[j].cpu().numpy() * std[j] + mean[j]
                    pers = x0_n[j] * std[j] + mean[j]      # persistence of the IC
                    a = acc[lh][name]
                    a["ens"].append(wrmse(em, truth, w, sc)); a["mem"].append(wrmse(mem[0], truth, w, sc))
                    a["crps"].append(wcrps(mem, truth, w, sc)); a["clim"].append(wrmse(cl, truth, w, sc))
                    a["spread"].append(float(np.sqrt((mem.var(0) * w).mean())) * sc)
                    a["pers"].append(wrmse(pers, truth, w, sc))
                    # amplitude-invariant skill
                    a["acc_ens"].append(wacc(em, truth, cl, w))
                    a["acc_mem"].append(wacc(mem[0], truth, cl, w))
                    a["acc_pers"].append(wacc(pers, truth, cl, w))
                    f = load_ifs(args.ifs_npz_dir, stem, lh, name)
                    if f is not None:
                        a["ifs"].append(wrmse(f, truth, w, sc))
                        a["acc_ifs"].append(wacc(f, truth, cl, w))
        print(f"  [{ii+1}/{len(ics)}] {stem} done", flush=True)

    out = {"n_ics": len(ics), "n_members": B, "lead_days": args.lead_days, "cfg": vars(args), "mean": {}}
    for lh in lead_hours:
        out["mean"][str(lh)] = {}
        for name, lab, unit, sc in REPORT:
            a = acc[lh][name]
            g = lambda k: (float(np.mean(a[k])) if a[k] else None)
            gs = lambda k: (float(np.std(a[k])) if a[k] else None)
            out["mean"][str(lh)][name] = {"label": lab, "unit": unit, "n": len(a["ens"]),
                                          "ens_rmse": g("ens"), "ens_rmse_std": gs("ens"),
                                          "member_rmse": g("mem"), "crps": g("crps"),
                                          "clim_rmse": g("clim"), "ifs_rmse": g("ifs"),
                                          "spread": g("spread"), "pers_rmse": g("pers"),
                                          "acc_ens": g("acc_ens"), "acc_ens_std": gs("acc_ens"),
                                          "acc_mem": g("acc_mem"), "acc_ifs": g("acc_ifs"),
                                          "acc_pers": g("acc_pers")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}", flush=True)
    for lh in lead_hours:
        z = out["mean"][str(lh)]["geopotential_500"]
        print(f"  {lh//24}d Z500: ens {z['ens_rmse']:.0f}  member {z['member_rmse']:.0f}  "
              f"IFS {z['ifs_rmse'] if z['ifs_rmse'] is None else round(z['ifs_rmse'])}  clim {z['clim_rmse']:.0f}", flush=True)


if __name__ == "__main__":
    main()
