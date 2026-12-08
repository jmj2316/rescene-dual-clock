#!/usr/bin/env python3
"""Causal intervention test of the frozen trunk's scale-to-scale response.

The band-energy budget in measure_spectral_flux.py reports a tendency of full-field band
energy. It cannot say which scales drive which. This script intervenes on the INPUT of the
trunk alone (no slow clock, no perturbation) with ERA5 states of a train year.

Intervention. For a band B = [k_lo, k_hi] of total wavenumber and a factor s,
    x' = x + (s - 1) * BP_B(x - clim)
i.e. the anomaly (w.r.t. a calendar climatology) inside B is multiplied by s, in ALL 69
channels at once, so inter-variable balance is kept. Outside B the input is untouched, so a
change of the trunk OUTPUT outside B is caused by the change inside B.

Transfer matrix. Source band B_src is amplified by s in {0.5, 0.75, 1.25, 1.5, 2}; the
trunk is rolled out tau steps (6 h each) next to an unperturbed control. With
d_in = x' - x and d_out(tau) = trunk^tau(x') - trunk^tau(x),
    M[tgt <- src, tau] = sum E_tgt(d_out(tau)) / sum E_src(d_in)
is the fraction of the injected PERTURBATION energy that shows up as response energy in the
target band. Squared norms of difference fields: no cross term with the background state,
and no dependence on the stationary part of the field. Pooled over states and s; bootstrap
over states. The signed energy-difference slope (E(y') - E(y) against E(x') - E(x)) is also
stored as "A_dE" but is NOT offset-free; do not use it as evidence.
  M[tgt = src]  how much of a perturbation stays in its own band
  M[tgt > src]  downscale response,   M[tgt < src]  upscale response
Linearity: M as a function of s. A restoring/limiting operator would make M fall with
|s - 1|; a tangent-linear response gives M independent of s.

(An earlier version also reported a "self-gain" d ln E_out / d ln E_in on FULL-FIELD band
energies. It was dropped: at k >= 20 those energies are 87-100 % stationary field, so the
gain is confounded by that offset.)

Energies are area-weighted band energies of Z500 and of a KE proxy (u500, v500).
"""
from __future__ import annotations
import argparse, json, os, random, sys
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import DATA_DIR, NORM_DIR, RESULTS_DIR, ROOT  # noqa
sys.path.insert(0, str(ROOT))
from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES  # noqa
from stormer.data.iterative_dataset import get_data_given_path  # noqa
from stormer.models.hub.rescene_longterm import ResceneSimulator  # noqa
from train_rescene_longterm import load_frozen_trunk  # noqa
from infer_rescene_longterm import _build_train_index, _doy_clim_norm  # noqa

BANDS = [("k1-7", 1, 7), ("k8-19", 8, 19), ("k20-39", 20, 39), ("k40-60", 40, 60)]
SRC = [0, 1, 2, 3]                       # amplified bands
S_A = [0.5, 0.75, 1.25, 1.5, 2.0]
TAUS = [1, 2, 4, 8, 20]
GROUPS = {"Z500": ["geopotential_500"], "KE500": ["u_component_of_wind_500", "v_component_of_wind_500"]}
OUT = RESULTS_DIR / "rescene_longterm" / "cascade_intervention"
H, W, NB = 120, 240, 61


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ema_pth", default=DEFAULT_EMA050)
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--norm_dir", default=str(NORM_DIR))
    ap.add_argument("--year", type=int, default=2019)
    ap.add_argument("--n_states", type=int, default=48)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--taus", type=int, nargs="+", default=TAUS)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = args.device
    torch.manual_seed(0); random.seed(0)

    variables = list(MODEL_VARIABLES)
    mean = np.concatenate([np.load(os.path.join(args.norm_dir, "normalize_mean.npz"))[v] for v in variables]).astype(np.float32)
    std = np.concatenate([np.load(os.path.join(args.norm_dir, "normalize_std.npz"))[v] for v in variables]).astype(np.float32)
    diff_std = np.concatenate([np.load(os.path.join(args.norm_dir, "normalize_diff_std_6.npz"))[v] for v in variables]).astype(np.float32)
    transform = transforms.Normalize(mean, std)
    trunk = load_frozen_trunk(args.ema_pth, variables, dev)
    model = ResceneSimulator(trunk, n_vars=len(variables), pad_mode="geo_cyclic").to(dev).eval()
    model.set_norm_stats(torch.tensor(mean, device=dev), torch.tensor(std, device=dev),
                         torch.zeros(len(variables), device=dev), torch.tensor(diff_std, device=dev))

    # ---- base states (ERA5, train year) + calendar climatology ----------------------
    train_index = _build_train_index(os.path.join(args.root_dir, "train"))
    idxs = [int(round(i)) for i in np.linspace(5, 1440, args.n_states)]
    xs, cs = [], []
    for fi in idxs:
        p = os.path.join(args.root_dir, "train", f"{args.year}_{fi:04d}.h5")
        xs.append(transform(torch.tensor(get_data_given_path(p, variables)).float()))
        cs.append(_doy_clim_norm(train_index, fi, variables, transform, exclude_year=args.year, n_pick=8))
    X = torch.stack(xs); C = torch.stack(cs)
    N = X.shape[0]
    print(f"[int] {N} base states of {args.year}, tau steps {args.taus}", flush=True)

    # ---- spectral machinery ---------------------------------------------------------
    ky = torch.fft.fftfreq(H).view(H, 1) * H
    kx = torch.fft.rfftfreq(W).view(1, W // 2 + 1) * W
    bins = torch.sqrt(ky ** 2 + kx ** 2).round().long().clamp(0, NB - 1).to(dev)
    bmask = [((bins >= lo) & (bins <= hi)).float() for _, lo, hi in BANDS]
    lat = torch.linspace(-90, 90, H, device=dev)
    wgt = torch.cos(torch.deg2rad(lat)).clamp_min(0).view(1, H, 1); wgt = wgt / wgt.mean()
    gidx = {g: [variables.index(v) for v in vs] for g, vs in GROUPS.items()}
    gstd = {g: [float(std[i]) for i in ix] for g, ix in gidx.items()}

    def energies(x):
        """(B, n_groups, n_bands) area-weighted band energies of the given (difference) field."""
        out = []
        for g, ix in gidx.items():
            tot = 0.0
            for i, s_ in zip(ix, gstd[g]):
                f = x[:, i] * s_ * torch.sqrt(wgt)
                P = torch.fft.rfft2(f, norm="ortho"); P = P.real ** 2 + P.imag ** 2
                tot = tot + torch.stack([(P * m).sum((-2, -1)) for m in bmask], 1)
            out.append(tot)
        return torch.stack(out, 1)

    def scale_band(x, c, b, s):
        """x + (s-1) * band-pass_b(x - c), all channels."""
        A = torch.fft.rfft2(x - c, norm="ortho") * bmask[b]
        return x + (s - 1.0) * torch.fft.irfft2(A, s=(H, W), norm="ortho")

    @torch.no_grad()
    def rollout_states(x, taus):
        """trunk-only rollout; returns {tau: state}"""
        res = {}
        for t in range(1, max(taus) + 1):
            x = model.trunk_step(x, variables, interval_hours=6.0)
            if t in taus:
                res[t] = x
        return res

    nT, nG, nBd = len(args.taus), len(GROUPS), len(BANDS)
    RA = np.zeros((len(SRC), len(S_A), N, nT, nG, nBd), np.float64)    # E(y') - E(y)   (not offset-free)
    RD = np.zeros_like(RA)                                             # E(y' - y)
    INJ = np.zeros((len(SRC), len(S_A), N, nG), np.float64)            # E_src(x') - E_src(x)
    IND = np.zeros_like(INJ)                                           # E_src(x' - x)

    for i0 in range(0, N, args.bs):
        sl = slice(i0, min(i0 + args.bs, N))
        x = X[sl].to(dev); c = C[sl].to(dev)
        E_in0 = energies(x)
        ctrl_st = rollout_states(x, args.taus)                # control trajectories
        ctrl = {t: energies(v) for t, v in ctrl_st.items()}
        for si, b in enumerate(SRC):
            for sj, s in enumerate(S_A):
                xp = scale_band(x, c, b, s)
                r_st = rollout_states(xp, args.taus)
                for ti, t in enumerate(args.taus):
                    RA[si, sj, sl, ti] = (energies(r_st[t]) - ctrl[t]).cpu().numpy()
                    RD[si, sj, sl, ti] = energies(r_st[t] - ctrl_st[t]).cpu().numpy()
                INJ[si, sj, sl] = (energies(xp)[:, :, b] - E_in0[:, :, b]).cpu().numpy()
                IND[si, sj, sl] = energies(xp - x)[:, :, b].cpu().numpy()
        print(f"  states {sl.stop}/{N}", flush=True)

    np.savez_compressed(OUT / f"raw_{args.tag}.npz", RA=RA, RD=RD, INJ=INJ, IND=IND,
                        taus=np.array(args.taus), s_a=np.array(S_A), idxs=np.array(idxs))

    # ---- analysis: bootstrap over states -------------------------------------------
    rng = np.random.default_rng(0)
    boots = rng.integers(0, N, size=(2000, N))

    def ratio_ci(num_i, den_i):
        est = num_i.sum() / den_i.sum()
        bs = num_i[boots].sum(1) / den_i[boots].sum(1)
        return float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    summ = {"A": {}, "A_dE": {}, "lin": {},
            "meta": {"n_states": N, "year": args.year, "taus": args.taus,
                     "bands": [b[0] for b in BANDS], "s_A": S_A}}
    for gi, g in enumerate(GROUPS):
        for ti, t in enumerate(args.taus):
            for si, b in enumerate(SRC):
                for bj in range(nBd):
                    key = f"{g}|tau{t}|{BANDS[b][0]}->{BANDS[bj][0]}"
                    summ["A"][key] = ratio_ci(RD[si, :, :, ti, gi, bj].sum(0), IND[si, :, :, gi].sum(0))
                    inj = INJ[si, :, :, gi]; resp = RA[si, :, :, ti, gi, bj]
                    summ["A_dE"][key] = ratio_ci((inj * resp).sum(0), (inj ** 2).sum(0))
                    summ["lin"][key] = [float(RD[si, sj, :, ti, gi, bj].sum() / IND[si, sj, :, gi].sum())
                                        for sj in range(len(S_A))]
    (OUT / f"summary_{args.tag}.json").write_text(json.dumps(summ, indent=1))

    for g in GROUPS:
        print(f"\n=== transfer M[target <- source] ({g}) = response energy / injected perturbation energy, 95% CI ===")
        for t in args.taus:
            print(f" tau = {t} step(s) = {6*t} h")
            print("   source \\ target " + "".join(f"{b[0]:>22s}" for b in BANDS))
            for b in SRC:
                row = ""
                for bj in range(nBd):
                    e, lo, hi = summ["A"][f"{g}|tau{t}|{BANDS[b][0]}->{BANDS[bj][0]}"]
                    row += f"  {e:+8.3f} [{lo:+.3f},{hi:+.3f}]"
                print(f"   {BANDS[b][0]:>14s} {row}")
        print(f"\n=== linearity ({g}, tau = 1 step): M by amplitude s = {S_A} ===")
        for b in SRC:
            for bj in range(nBd):
                if abs(b - bj) <= 1:
                    v = summ["lin"][f"{g}|tau1|{BANDS[b][0]}->{BANDS[bj][0]}"]
                    print(f"   {BANDS[b][0]:>7s}->{BANDS[bj][0]:<7s} " + " ".join(f"{x:7.3f}" for x in v))
    print(f"wrote {OUT}/summary_{args.tag}.json", flush=True)


if __name__ == "__main__":
    main()
