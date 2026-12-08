#!/usr/bin/env python3
"""Calibration diagnostics for ensembles written by ensemble_generative_poc.py.

Same definitions as plot_phase2_figures.py (area-weighted spread / ens-mean RMSE;
Z500 45N power by band vs a reference spectrum), but:
  * pooled over several ICs of ONE year,
  * the ERA5 reference spectrum is taken from that same year's files (so tuning on a
    TRAIN year never touches test data),
  * the table also carries physical-unit ens-mean RMSE and climatology RMSE.

usage: tune2019_eval.py --tags A_deployed B_amp1 --ics 0 360 720 1080 [--year 2019 --split train]
"""
from __future__ import annotations
import argparse, json, math, os, random, sys
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import DATA_DIR, NORM_DIR, RESULTS_DIR, ROOT  # noqa
sys.path.insert(0, str(ROOT))
from analog_lrf.config import MODEL_VARIABLES  # noqa
from stormer.data.iterative_dataset import get_data_given_path  # noqa
from infer_rescene_longterm import _build_train_index, _doy_clim_norm  # noqa

G = 9.80665
VARS = {"geopotential_500": ("Z500", "dam", 1 / (10 * G)),
        "2m_temperature": ("T2m", "K", 1.0),
        "mean_sea_level_pressure": ("MSLP", "hPa", 0.01)}
LEADS = [7, 14, 30, 60, 90]
OUT = RESULTS_DIR / "rescene_longterm" / "tune2019"


def zspec(row):
    return np.abs(np.fft.rfft(row - row.mean())) ** 2


def band_masks(n):
    k = np.arange(n)
    return (k >= 1) & (k < 8), (k >= 8) & (k < 20), k >= 20


_KY = np.fft.fftfreq(120).reshape(120, 1) * 120
_KX = np.fft.rfftfreq(240).reshape(1, 121) * 240
_BIN = np.clip(np.rint(np.sqrt(_KY ** 2 + _KX ** 2)).astype(int), 0, 60)
_W = np.sqrt(np.clip(np.cos(np.deg2rad(np.linspace(-90, 90, 120))), 0, None)).reshape(120, 1)
ABANDS = {"k1-7": (1, 7), "k8-19": (8, 19), "k20-39": (20, 39), "k40-60": (40, 60)}


def anom_bandpow(f):
    """Total-wavenumber band power of an anomaly field (...,H,W); offset-free (clim already removed)."""
    F = np.fft.rfft2(f * _W, norm="ortho"); P = F.real ** 2 + F.imag ** 2
    return {b: (P * ((_BIN >= lo) & (_BIN <= hi))).sum((-2, -1)) for b, (lo, hi) in ABANDS.items()}


def get_norm(variables):
    nd = NORM_DIR
    mean = np.concatenate([np.load(nd / "normalize_mean.npz")[v] for v in variables]).astype(np.float32)
    std = np.concatenate([np.load(nd / "normalize_std.npz")[v] for v in variables]).astype(np.float32)
    return mean, std


def clim_for(year, split, ic, variables, transform, train_index, n_pick=16):
    """Calendar climatology (normalized, tracked channels) at each saved lead, excluding `year`."""
    cf = OUT / f"clim_cache_{year}_ic{ic}{'_clean' if os.environ.get('CLEAN_CLIM_FILE') else ''}.npz"
    if cf.exists():
        z = np.load(cf)
        return {k: z[k] for k in z.files}
    random.seed(0)
    vi = {v: variables.index(v) for v in VARS}
    out = {}
    for d in [1, 3, 7, 14, 30, 60, 90]:
        c = _doy_clim_norm(train_index, ic + 4 * d, variables, transform, exclude_year=year, n_pick=n_pick)
        for v, j in vi.items():
            out[f"{v}_{d}"] = c[j].numpy().astype(np.float32)
    np.savez_compressed(cf, **out)
    return out


def era_spectrum(year, split, root, variables, step=20):
    """Annual-mean 45N Z500 zonal power of the verification year itself (dam^2)."""
    cf = OUT / f"era_spec_{year}.npy"
    if cf.exists():
        return np.load(cf)
    j = variables.index("geopotential_500")
    lat = np.linspace(-90, 90, 120); jl = int(np.argmin(np.abs(lat - 45)))
    P = []
    for fi in range(0, 1460, step):
        p = os.path.join(root, split, f"{year}_{fi:04d}.h5")
        if not os.path.exists(p):
            continue
        z = get_data_given_path(p, variables)[j] / (10 * G)
        P.append(zspec(z[jl].astype(np.float64)))
    P = np.mean(P, 0); np.save(cf, P)
    return P


def evaluate(tag, ics, year, split, root, variables, mean, std, Pe, transform, train_index):
    zmean = float(np.mean(mean[variables.index("geopotential_500")]))
    zstd = float(np.mean(std[variables.index("geopotential_500")]))
    to_dam = lambda zn: (zn * zstd + zmean) / (10 * G)
    lo, mid, hi = band_masks(Pe.size)
    lat = np.linspace(-90, 90, 120)
    w = np.cos(np.deg2rad(lat)); w /= w.mean(); w = w[:, None]
    jl = int(np.argmin(np.abs(lat - 45)))
    res = {"tag": tag, "ics": ics, "per_var": {}, "bands": {}}
    acc = {v: {L: dict(var=[], mse=[], cmse=[]) for L in LEADS} for v in VARS}
    bands = {L: dict(lo=[], mid=[], hi=[]) for L in LEADS}
    bands_m = {L: dict(lo=[], mid=[], hi=[]) for L in LEADS}      # vs ERA5 of the SAME dates
    jz = variables.index("geopotential_500")
    amp = {b: [0.0, 0.0] for b in ABANDS}                          # anomaly power: members, truth
    used = []
    for ic in ics:
        f = OUT / f"{tag}_ic{ic}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        cl = clim_for(year, split, ic, variables, transform, train_index)
        used.append(ic)
        vz = "geopotential_500"
        for L in LEADS:
            if f"members_{vz}_{L}d" in d.files and f"truth_{vz}_{L}d" in d.files:
                pm = anom_bandpow(d[f"members_{vz}_{L}d"].astype(np.float64) - cl[f"{vz}_{L}"].astype(np.float64))
                pt = anom_bandpow(d[f"truth_{vz}_{L}d"].astype(np.float64) - cl[f"{vz}_{L}"].astype(np.float64))
                for b in ABANDS:
                    amp[b][0] += float(pm[b].mean()); amp[b][1] += float(pt[b])
        for v, (lab, unit, uf) in VARS.items():
            for L in LEADS:
                if f"truth_{v}_{L}d" not in d.files:
                    continue
                mem = d[f"members_{v}_{L}d"].astype(np.float64); tru = d[f"truth_{v}_{L}d"].astype(np.float64)
                em = mem.mean(0)
                acc[v][L]["var"].append((mem.var(0) * w).mean())
                acc[v][L]["mse"].append((((em - tru) ** 2) * w).mean())
                acc[v][L]["cmse"].append((((cl[f"{v}_{L}"].astype(np.float64) - tru) ** 2) * w).mean())
        for L in LEADS:
            s = min(L * 4 - 1, d["member1_z500"].shape[0] - 1)
            Ps = []
            for m in ("member0_z500", "member1_z500"):
                mm = d[m]
                Ps += [zspec(to_dam(mm[x, jl].astype(np.float64))) for x in range(max(0, s - 20), min(mm.shape[0], s + 20), 2)]
            P = np.mean(Ps, 0)
            Pm = []
            for x in range(max(0, s - 20), min(d["member1_z500"].shape[0], s + 20), 2):
                tp = os.path.join(root, split, f"{year}_{ic + x + 1:04d}.h5")
                if os.path.exists(tp):
                    Pm.append(zspec((get_data_given_path(tp, variables)[jz][jl] / (10 * G)).astype(np.float64)))
            Pm = np.mean(Pm, 0)
            for nm, msk in (("lo", lo), ("mid", mid), ("hi", hi)):
                bands[L][nm].append(P[msk].sum() / Pe[msk].sum())
                bands_m[L][nm].append(P[msk].sum() / Pm[msk].sum())
    res["ics_used"] = used
    res["anom_amp"] = {b: (float(np.sqrt(a[0] / a[1])) if a[1] > 0 else float("nan")) for b, a in amp.items()}
    for v, (lab, unit, uf) in VARS.items():
        conv = float(np.mean(std[variables.index(v)])) * uf
        rows = {}
        for L in LEADS:
            a = acc[v][L]
            if not a["var"]:
                continue
            sp = math.sqrt(np.mean(a["var"])); sk = math.sqrt(np.mean(a["mse"])); ck = math.sqrt(np.mean(a["cmse"]))
            rows[L] = dict(ss=sp / sk, spread=sp * conv, rmse=sk * conv, clim_rmse=ck * conv, unit=unit)
        res["per_var"][lab] = rows
    for L in LEADS:
        if bands[L]["lo"]:
            res["bands"][L] = {k: float(np.mean(x)) for k, x in bands[L].items()}
    res["bands_matched"] = {L: {k: float(np.mean(x)) for k, x in bands_m[L].items()} for L in LEADS if bands_m[L]["lo"]}
    return res


def summarize(res):
    out = {}
    for lab, rows in res["per_var"].items():
        ss = [r["ss"] for r in rows.values()]
        out[f"ss_{lab}"] = float(np.mean(ss)) if ss else float("nan")
    for nm in ("lo", "mid", "hi"):
        x = [b[nm] for b in res["bands"].values()]
        out[f"band_{nm}"] = float(np.mean(x)) if x else float("nan")
    xm = [b[nm] for b in res["bands_matched"].values() for nm in ("lo",)] if False else None
    for b, v in res["anom_amp"].items():
        out[f"amp_{b}"] = v
    for nm in ("lo", "mid", "hi"):
        x = [b[nm] for b in res["bands_matched"].values()]
        out[f"bandM_{nm}"] = float(np.mean(x)) if x else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--ics", type=int, nargs="+", default=[0])
    ap.add_argument("--year", type=int, default=2019)
    ap.add_argument("--split", default="train")
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--prefetch", action="store_true", help="only build the ERA5 spectrum + climatology caches")
    args = ap.parse_args()
    variables = list(MODEL_VARIABLES)
    mean, std = get_norm(variables)
    transform = transforms.Normalize(mean, std)
    train_index = _build_train_index(os.path.join(args.root_dir, "train"))
    Pe = era_spectrum(args.year, args.split, args.root_dir, variables)
    if args.prefetch:
        for ic in args.ics:
            clim_for(args.year, args.split, ic, variables, transform, train_index)
            print(f"clim cache ready for IC {ic}", flush=True)
        return
    allres = {}
    print(f"year={args.year} split={args.split} ICs={args.ics}   (summary = mean over leads {LEADS})")
    print(f"{'tag':22s} {'n':>2s} | ss Z500  T2m  MSLP | band lo  mid  hi (annual ref) | season-matched ref lo mid hi")
    for tag in args.tags:
        r = evaluate(tag, args.ics, args.year, args.split, args.root_dir, variables, mean, std, Pe, transform, train_index)
        allres[tag] = r
        if not r["ics_used"]:
            print(f"{tag:22s}  0 | (no files)"); continue
        s = summarize(r)
        print(f"{tag:22s} {len(r['ics_used']):2d} |     {s['ss_Z500']:.2f}  {s['ss_T2m']:.2f}  {s['ss_MSLP']:.2f} |"
              f"      {s['band_lo']:.2f}  {s['band_mid']:.2f}  {s['band_hi']:.2f}  |"
              f"      {s['bandM_lo']:.2f}  {s['bandM_mid']:.2f}  {s['bandM_hi']:.2f}  | "
              f"Z500 anomaly amplitude k1-7/8-19/20-39/40-60 (% ERA5): "
              f"{100*s['amp_k1-7']:.0f} {100*s['amp_k8-19']:.0f} {100*s['amp_k20-39']:.0f} {100*s['amp_k40-60']:.0f}")
        if args.verbose:
            for lab, rows in r["per_var"].items():
                for L, x in rows.items():
                    print(f"    {lab:5s} d{L:<3d} ss={x['ss']:.2f} spread={x['spread']:.3g} "
                          f"RMSE={x['rmse']:.3g} climRMSE={x['clim_rmse']:.3g} {x['unit']}")
            for L, b in r["bands"].items():
                print(f"    bands d{L:<3d} lo={b['lo']:.2f} mid={b['mid']:.2f} hi={b['hi']:.2f}")
    (OUT / f"eval_{args.year}_{'_'.join(args.tags)[:80]}.json").write_text(json.dumps(allres, indent=1, default=float))


if __name__ == "__main__":
    main()
