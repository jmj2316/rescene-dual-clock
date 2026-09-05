#!/usr/bin/env python3
"""ACC-recovery vs long-run-stability as a function of the climatology-blend
center (lead_center), swept at inference (no retraining).

The trained slow clock relaxes to climatology with a blend whose 50% point sits
at ~3.7 days (lead_center 4.5) — which crushes the trunk's day-3..14 anomaly
skill. Here we delay that blend (larger lead_center) and measure, per setting:
  * ACC(lead) for Z500 / T2m / MSLP  (does anomaly skill come back?)
  * RMSE(lead) to day 90              (does the free run stay stable?)

Reads leadcenter_sweep/lc*/acc_vs_lead.csv.
"""
from __future__ import annotations
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj
from paths import PSF

SWEEP = PSF / "leadcenter_sweep"
OUT = PSF

LC_VALUES = [4.5, 6.0, 6.5, 7.0, 8.0]
LC_COLORS = ["#b2182b", "#ef8a62", "#7f7f7f", "#67a9cf", "#2166ac"]
VARS = {"geopotential_500": "Z500", "2m_temperature": "T2m", "mean_sea_level_pressure": "MSLP"}


def load(lc):
    f = SWEEP / f"lc{lc}" / "acc_vs_lead.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f)))
    out = {}
    for v in VARS:
        r = [x for x in rows if x["variable"] == v]
        r.sort(key=lambda x: float(x["lead_days"]))
        out[v] = {
            "lead": np.array([float(x["lead_days"]) for x in r]),
            "acc_dual": np.array([float(x["acc_dual"]) for x in r]),
            "rmse_dual": np.array([float(x["rmse_dual"]) for x in r]),
            "rmse_clim": np.array([float(x["rmse_clim"]) for x in r]),
            "acc_raw": np.array([float(x["acc_raw"]) for x in r]),
        }
    return out


def main():
    data = {lc: load(lc) for lc in LC_VALUES}
    data = {lc: d for lc, d in data.items() if d is not None}
    if not data:
        raise SystemExit("no sweep CSVs found yet")
    lcs = list(data.keys())

    npj.use()
    fig = npj.figure(npj.DOUBLE, height_mm=112)
    axes = fig.subplots(2, 3)
    for j, (v, lab) in enumerate(VARS.items()):
        axU = axes[0, j]  # ACC
        axL = axes[1, j]  # RMSE / stability
        # climatology baselines
        any_d = data[lcs[0]][v]
        axU.axhline(0, color="0.6", lw=0.7, ls=":")
        axL.plot(any_d["lead"], any_d["rmse_clim"], "k:", lw=1.0, label="climatology", zorder=6)
        # raw-trunk ACC (upper bound before any blend), same for all lc
        axU.plot(any_d["lead"], any_d["acc_raw"], color="0.55", lw=0.9, ls="--",
                 label="raw trunk (no blend)", zorder=3)
        for lc in lcs:
            c = LC_COLORS[LC_VALUES.index(lc)]
            d = data[lc][v]
            blend50 = np.expm1(lc) / 24.0  # days
            lbl = f"lc = {lc} (50% @ {blend50:.0f} d)"
            axU.plot(d["lead"], d["acc_dual"], "-o", color=c, lw=1.0, ms=2.4, label=lbl, zorder=4)
            axL.plot(d["lead"], np.clip(d["rmse_dual"], None, any_d["rmse_clim"].max() * 6),
                     "-o", color=c, lw=1.0, ms=2.4, label=lbl, zorder=4)
        for ax in (axU, axL):
            ax.set_xscale("log"); ax.set_xticks([1, 3, 7, 14, 30, 60, 90])
            ax.set_xticklabels([1, 3, 7, 14, 30, 60, 90])
            ax.tick_params(axis="x", which="minor", bottom=False)
        npj.despine(axU, axL)
        axU.set_ylim(-0.15, 1.0)
        npj.panel(axU, "abc"[j], f"  {lab} — anomaly skill")
        axL.set_yscale("log")
        npj.panel(axL, "def"[j], f"  {lab} — stability")
        axL.set_xlabel("forecast lead (days)")
        if j == 0:
            axU.set_ylabel("ACC")
            axL.set_ylabel("RMSE (native units, log)")

    # one shared legend below the panels: never covers data
    hU, lU = axes[0, 0].get_legend_handles_labels()
    hL, lL = axes[1, 0].get_legend_handles_labels()
    handles, labels = list(hU), list(lU)
    for h, l in zip(hL, lL):
        if l not in labels:
            handles.append(h); labels.append(l)
    # the two reference curves head the list so the 4-column block stays balanced
    if "climatology" in labels:
        k = labels.index("climatology")
        handles.insert(1, handles.pop(k)); labels.insert(1, labels.pop(k))
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               fontsize=npj.FS_BODY - 0.5, bbox_to_anchor=(0.5, 0.002),
               handlelength=1.8, columnspacing=1.4, borderaxespad=0.0)
    fig.tight_layout(rect=(0, 0.075, 1, 1.0), w_pad=1.1, h_pad=1.4)
    npj.save(fig, OUT / "leadcenter_phase_diagram.png")

    # console summary: ACC@7d and stability (rmse_dual@90d / clim@90d)
    print("\nlc   | Z500 ACC@7d | T2m ACC@7d | Z500 RMSE@90d / clim | stable?", flush=True)
    for lc in lcs:
        z = data[lc]["geopotential_500"]; t = data[lc]["2m_temperature"]
        i7 = int(np.argmin(np.abs(z["lead"] - 7))); i90 = int(np.argmin(np.abs(z["lead"] - 90)))
        ratio = z["rmse_dual"][i90] / z["rmse_clim"][i90]
        print(f"{lc:<4} | {z['acc_dual'][i7]:+.2f}       | {t['acc_dual'][i7]:+.2f}      | "
              f"{z['rmse_dual'][i90]:.0f} / {z['rmse_clim'][i90]:.0f} ({ratio:.1f}x) | "
              f"{'YES' if ratio < 1.5 else 'NO (blows up)'}", flush=True)


if __name__ == "__main__":
    main()
