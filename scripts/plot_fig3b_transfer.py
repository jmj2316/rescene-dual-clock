#!/usr/bin/env python3
"""Fig 3 (intervention panels): scale-to-scale response of the frozen trunk.

Reads results/rescene_longterm/cascade_intervention/summary_<tag>.json written by
scripts/cascade_intervention.py (default tag: clean; falls back to full4).

  a-c  transfer matrix M[target <- source] (response energy / injected energy), Z500 6 h and 24 h, KE500 24 h
  d    up/down asymmetry of each adjacent band pair (log scale; 1 = symmetric)
  e    linearity: M as a function of the amplitude factor s (6 h)
  f    time dependence of the chain of adjacent-band transfers (Z500)
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as nps

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import PSF, RESULTS_DIR  # noqa
D = RESULTS_DIR / "rescene_longterm" / "cascade_intervention"

tag = sys.argv[1] if len(sys.argv) > 1 else ("clean" if (D / "summary_clean.json").exists() else "full4")
J = json.loads((D / f"summary_{tag}.json").read_text())
A, LIN = J["A"], J["lin"]
B = J["meta"]["bands"]; S = J["meta"]["s_A"]
nps.use()
GC = {"Z500": "#2166ac", "KE500": "#b2182b"}


def mat(g, tau):
    return np.array([[A[f"{g}|tau{tau}|{s}->{t}"][0] for t in B] for s in B])


def heat(ax, g, tau, letter, title):
    M = mat(g, tau)
    im = ax.imshow(M, norm=LogNorm(vmin=1e-3, vmax=10), cmap="viridis", origin="upper")
    for i in range(4):
        for j in range(4):
            v = M[i, j]
            ax.text(j, i, f"{v:.2g}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=nps.FS_SMALL,
                    color="w" if v < 0.3 else "k")
    ax.set_xticks(range(4)); ax.set_xticklabels([b.replace("k", "") for b in B], fontsize=nps.FS_SMALL)
    ax.set_yticks(range(4)); ax.set_yticklabels([b.replace("k", "") for b in B], fontsize=nps.FS_SMALL)
    ax.set_xlabel("target band (k)", labelpad=1); ax.set_ylabel("source band (k)", labelpad=1)
    nps.panel(ax, letter, title)
    return im


fig, axes = plt.subplots(2, 3, figsize=(nps.DOUBLE, 112 * nps.MM))
im = heat(axes[0, 0], "Z500", 1, "a", "Z500, 6 h")
heat(axes[0, 1], "Z500", 4, "b", "Z500, 24 h")
heat(axes[0, 2], "KE500", 4, "c", "wind energy, 24 h")

# d: asymmetry
ax = axes[1, 0]
pairs = [(0, 1), (1, 2), (2, 3)]
labels = ["1–7 /\n8–19", "8–19 /\n20–39", "20–39 /\n40–60"]
w = 0.18
for gi, g in enumerate(("Z500", "KE500")):
    for ti, (tau, a) in enumerate(((1, 0.95), (4, 0.55))):
        r = [A[f"{g}|tau{tau}|{B[j]}->{B[i]}"][0] / A[f"{g}|tau{tau}|{B[i]}->{B[j]}"][0] for i, j in pairs]
        ax.bar(np.arange(3) + (gi * 2 + ti - 1.5) * w, r, w, color=GC[g], alpha=a,
               label=f"{'Z500' if g == 'Z500' else 'wind'} {6*tau} h")
ax.axhline(1, color="k", lw=0.7, ls=":"); ax.set_yscale("log"); ax.set_ylim(0.3, 120)
ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=nps.FS_SMALL)
ax.set_ylabel("upscale / downscale", labelpad=1); ax.set_xlabel("adjacent band pair", labelpad=1)
ax.legend(fontsize=nps.FS_SMALL, ncol=2, handlelength=1.0, columnspacing=0.8, loc="upper left")
nps.panel(ax, "d", "up / down asymmetry")

# e: linearity
ax = axes[1, 1]
sel = [("k20-39->k40-60", "20–39 → 40–60 (down)", "#4d9221"), ("k20-39->k20-39", "20–39 → 20–39 (stays)", "#555555"),
       ("k20-39->k8-19", "20–39 → 8–19 (up)", "#f1a340"), ("k40-60->k1-7", "40–60 → 1–7 (up)", "#762a83")]
for key, lab, c in sel:
    v = np.array(LIN[f"Z500|tau1|{key}"]); ax.plot(S, v / v[0], "-o", color=c, lw=1.0, ms=2.6, label=lab)
ax.axhline(1, color="k", lw=0.6, ls=":")
ax.set_xlabel("amplitude factor s", labelpad=1); ax.set_ylabel("M(s) / M(0.5)", labelpad=1)
ax.legend(fontsize=nps.FS_SMALL - 0.5, handlelength=1.2, loc="upper left")
nps.panel(ax, "e", "Z500, 6 h: amplitude dependence")

# f: chain vs tau
ax = axes[1, 2]
taus = J["meta"]["taus"]
chain = [("k1-7->k8-19", "down 1–7→8–19", "#4d9221", "-"), ("k20-39->k40-60", "down 20–39→40–60", "#4d9221", "--"),
         ("k8-19->k1-7", "up 8–19→1–7", "#762a83", "-"), ("k40-60->k20-39", "up 40–60→20–39", "#762a83", "--")]
for key, lab, c, ls in chain:
    s_, t_ = key.split("->")
    ax.plot([6 * t for t in taus], [A[f"Z500|tau{t}|{s_}->{t_}"][0] for t in taus], ls, color=c, lw=1.0, marker="o", ms=2.4, label=lab)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([6, 12, 24, 48, 120]); ax.set_xticklabels(["6", "12", "24", "48", "120"])
ax.set_xlabel("lead (h)", labelpad=1); ax.set_ylabel("response / injected energy", labelpad=1)
ax.legend(fontsize=nps.FS_SMALL - 0.5, handlelength=1.6, loc="upper left")
nps.panel(ax, "f", "Z500: adjacent bands vs lead")
nps.despine(*axes[1])
fig.tight_layout(rect=(0, 0, 0.95, 1), h_pad=1.4, w_pad=1.0)
pos = axes[0, 2].get_position()
cax = fig.add_axes([pos.x1 + 0.012, pos.y0, 0.011, pos.height])
cb = fig.colorbar(im, cax=cax)
cb.set_label("response / injected energy", fontsize=nps.FS_SMALL, labelpad=2); cb.ax.tick_params(labelsize=nps.FS_SMALL, length=1.5)
nps.save(fig, PSF / "gen_fig3b_transfer.png")
print(f"wrote {PSF / 'gen_fig3b_transfer.png'} from summary_{tag}.json")
