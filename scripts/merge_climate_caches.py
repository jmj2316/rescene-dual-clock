#!/usr/bin/env python3
"""Merge member-split outputs of generate_generative_climate_cache.py into one cache.

A 100-year, 8-member run is split into two 4-member runs with different --seed on two GPUs.
Same IC and same (deterministic) climatology, independent perturbation streams, so the union is
an 8-member ensemble. Per-member diagnostics (gm_t2m, gm_z, sd_z, nh_z) are concatenated along
the member axis; the 2-D fields of the FIRST file (member 0 of that run) are kept; the ensemble
mean / std of Z500 are recombined exactly (pooled variance, ddof = 0 like the originals).

usage: merge_climate_caches.py A.npz B.npz --out merged.npz
"""
import argparse
import numpy as np

PER_MEMBER = ("gm_t2m", "gm_z", "sd_z", "nh_z")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    zs = [np.load(p, allow_pickle=True) for p in args.inputs]
    ref = zs[0]
    n = [int(z["n_members"]) for z in zs]
    N = sum(n)
    for z in zs[1:]:
        assert z["gm_t2m"].shape[1] == ref["gm_t2m"].shape[1], "frame counts differ"
        assert float(z["n_years"]) == float(ref["n_years"]) and str(z["ic"]) == str(ref["ic"])
    out = {k: ref[k] for k in ref.files}
    for k in PER_MEMBER:
        out[k] = np.concatenate([z[k] for z in zs], axis=0)
    if "ens_mean_z" in ref.files:
        m = sum(ni * z["ens_mean_z"].astype(np.float64) for ni, z in zip(n, zs)) / N
        v = sum(ni * (z["ens_std_z"].astype(np.float64) ** 2 + (z["ens_mean_z"].astype(np.float64) - m) ** 2)
                for ni, z in zip(n, zs)) / N
        out["ens_mean_z"] = m.astype(np.float32)
        out["ens_std_z"] = np.sqrt(v).astype(np.float32)
    out["n_members"] = N
    out["cfg"] = "MERGED[" + " + ".join(str(z["cfg"]) for z in zs) + "]"
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out}: {N} members from {len(zs)} runs, gm_t2m {out['gm_t2m'].shape}")


if __name__ == "__main__":
    main()
