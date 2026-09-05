#!/usr/bin/env python3
"""Annular-mode (NAM/SAM) diagnostics for any generative climate cache.

The single-timescale run failed this test: NAM pattern correlation -0.27 and PC
e-folding of 2 d against 9 d in ERA5 — the AR(1) memory (rho=0.9, ~2.4 d) is too
short to sustain intraseasonal modes. This script scores any number of caches
side by side so alternatives can be compared quickly.

Usage:
  python3 scripts/eval_annular_modes.py                       # all known caches
  python3 scripts/eval_annular_modes.py a.npz b.npz           # explicit caches
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import PSF  # noqa: E402

G = 9.80665
DEFAULTS = [("1-timescale (rho=0.9)", PSF / "gen_climate_cache_10y.npz"),
            ("2-timescale (+rho=0.99,k<=8)", PSF / "gen_climate_10y_2ts.npz"),
            ("16-member", PSF / "gen_climate_10y_ens16.npz")]


def deseason(x, doy, n=3):
    t = 2 * np.pi * doy / 365.25
    A = [np.ones_like(t)]
    for h in range(1, n + 1):
        A += [np.cos(h * t), np.sin(h * t)]
    A = np.stack(A, 1)
    f = x.reshape(x.shape[0], -1)
    c, *_ = np.linalg.lstsq(A, f, rcond=None)
    return (f - A @ c).reshape(x.shape)


def eof1(field, doy, lat, lon, lo, hi):
    a = deseason(field, doy)
    m = (lat >= lo) & (lat <= hi)
    w = np.sqrt(np.cos(np.deg2rad(lat[m])))[None, :, None]
    X = (a[:, m, :] * w).reshape(a.shape[0], -1)
    X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    p = Vt[0].reshape(m.sum(), lon.size)
    pc = U[:, 0] * S[0]
    ev = S[0] ** 2 / (S ** 2).sum()
    jp = 0 if lo < 0 else -1                 # polar row
    if p[jp].mean() > 0:                     # sign convention: negative over pole
        p, pc = -p, -pc
    return p, pc, ev, m


def pcorr(a, b, latsub):
    w = np.cos(np.deg2rad(latsub))[:, None]
    A = a - (a * w).sum() / (w.sum() * a.shape[1])
    B = b - (b * w).sum() / (w.sum() * b.shape[1])
    return float((w * A * B).sum() / np.sqrt((w * A * A).sum() * (w * B * B).sum()))


def efold(pc, per_day=1.0):
    pc = (pc - pc.mean()) / pc.std()
    for L in range(1, 120):
        if (pc[:-L] * pc[L:]).mean() < 1 / np.e:
            return L / per_day
    return float("nan")


def main():
    args = sys.argv[1:]
    runs = [(Path(a).stem, Path(a)) for a in args] if args else DEFAULTS
    era = np.load(PSF / "nam_sam_eof_cache_v2_10y.npz", allow_pickle=True)
    ez = era["era_z"].astype(np.float64); edoy = era["era_doy"].astype(np.float64)
    lat = era["lat"].astype(np.float64); lon = era["lon"].astype(np.float64)

    ref = {}
    for mode, lo, hi in [("NAM", 20, 90), ("SAM", -90, -20)]:
        p, pc, ev, m = eof1(ez, edoy, lat, lon, lo, hi)
        ref[mode] = (p, ev, efold(pc), m)
        print(f"ERA5 {mode}: var {ev*100:.0f}%  PC e-folding {ref[mode][2]:.0f} d", flush=True)

    print(f"\n{'run':32s} {'mode':4s} {'pattern r':>10} {'var%':>6} {'e-fold(d)':>10} {'verdict':>10}")
    for name, path in runs:
        if not path.exists():
            print(f"{name:32s}  (missing)"); continue
        d = np.load(path, allow_pickle=True)
        if "gen_z" not in d.files:
            print(f"{name:32s}  (no fields stored)"); continue
        gz = d["gen_z"].astype(np.float64) / (10 * G)
        gdoy = d["gen_doy"].astype(np.float64)
        for mode, lo, hi in [("NAM", 20, 90), ("SAM", -90, -20)]:
            pe, eve, taue, m = ref[mode]
            p, pc, ev, _ = eof1(gz, gdoy, lat, lon, lo, hi)
            r = pcorr(p / np.abs(p).max(), pe / np.abs(pe).max(), lat[m])
            tau = efold(pc)
            ok = "PASS" if (r > 0.6 and tau >= 0.5 * taue) else ("part" if r > 0.3 else "FAIL")
            print(f"{name:32s} {mode:4s} {r:+10.2f} {ev*100:6.0f} {tau:10.0f} {ok:>10}")


if __name__ == "__main__":
    main()
