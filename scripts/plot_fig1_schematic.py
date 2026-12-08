#!/usr/bin/env python3
"""Figure 1 — the Rescene method schematic, drawn from real fields.

Every state in the flow is a thumbnail of an actual array produced by the
deployed model on a real ERA5 initial condition, not an abstract box:

    x_t          ERA5 Z500 at 2022-01-01 00 UTC
    LP, HP       the model's own separable box blur (k = 9) applied to the
                 frozen backbone's 6 h output, and the residual
    y_LP + HP'   the slow clock's deterministic update, i.e. ResceneSimulator.step
    z            the white-noise draw handed to the generative head
    p_t          SpectralGenHead(z), band-limited exactly as at inference
    y_{t+1}      the sum, one ensemble member

Panels b and c carry the two things the perturbation is defined by, both
measured rather than drawn: the radial amplitude envelope A_v(k) held in the
checkpoint (fixed to ERA5's anomaly spectrum, never learned) and the band-limit
gain applied at every step.

The fields are computed once and cached; --rebuild forces recomputation. The
backbone is run on CPU by substituting torch SDPA for xformers' CUDA-only
memory-efficient attention, so the figure can be regenerated without a GPU.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/ (paths.py)
from paths import DATA_DIR, GEN_AR_CKPT, NORM_DIR, PSF, ROOT, RUN_DIR  # noqa
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import npj_style as npj  # noqa: E402
import ham_diagram as hd  # noqa: E402


CACHE = PSF / "fig1_schematic_fields.npz"
SLOW_CKPT = RUN_DIR / "best.pt"
GEN_CKPT = GEN_AR_CKPT
G = 9.80665

# ---------------------------------------------------------------- palette ---
# One accent, used only for the two learned components and their parameter
# counts. Everything frozen or structural is neutral. Nothing is filled with a
# saturated color; the only saturated pixels in the figure are the data.
INK = "#1a1a1a"      # primary text
GRAY = "#5f6368"     # secondary text, frozen components
HAIR = "#9aa0a6"     # hairline outlines and connectors
FAINT = "#c8ccd0"    # rules, shading edges
TINT = "#f4f5f6"     # 3 % neutral fill
ACC = npj.GEN        # generative head (this work)
ACC_TINT = "#FDF1E8"  # light vermilion fill
DETC, DET_TINT = npj.DET, "#EAF2F9"     # slow clock = deterministic wrapper
RAWC, RAW_TINT = npj.RAW, "#EEF6FC"     # frozen trunk
VAR_SHADES = ("#A63A00", "#D55E00", "#F4A582")   # Z500, T2m, MSLP (as in Fig. 5)

FS_MAIN = npj.FS_BODY - 0.5    # 6.5  in-box label
FS_SUB = npj.FS_SMALL - 0.5    # 5.5  secondary annotation
FS_EQ = npj.FS_BODY            # 7.0  display mathematics

LW_HAIR = 0.45
LW_RULE = 0.35
MS_ARR = 4.0

FIG_W_MM = 183.0
FIG_H_MM = 142.0

# ------------------------------------------------------------ cache build ---
PERT_KCUT, PERT_TAPER, MID_LO, MID_DAMP = 20, 4.0, 8, 0.54
AR_RHO = 0.9
VAR_SCALE = {"2m_temperature": 0.70, "mean_sea_level_pressure": 2.8}


def band_gain(ktot, kcut=PERT_KCUT, taper=PERT_TAPER, mid_lo=MID_LO, mid=MID_DAMP):
    """The inference-time spectral gain, exactly as measure_spectral_flux applies it."""
    g = 0.5 * (1.0 + np.cos(np.clip((ktot - kcut) / taper, 0.0, 1.0) * np.pi))
    return np.where((ktot >= mid_lo) & (ktot <= kcut), g * mid, g)


def build_fields(ic: str, root_dir: Path, norm_dir: Path, seed: int) -> dict:
    """One real 6 h step of the deployed system, on CPU."""
    import torch
    from torchvision.transforms import transforms

    import stormer.models.hub.sonny_b as sb5b

    def _cpu_attn(q, k, v, attn_bias=None):            # xformers is CUDA-only
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias).transpose(1, 2)

    sb5b.memory_efficient_attention = _cpu_attn

    from analog_lrf.config import DEFAULT_EMA050, MODEL_VARIABLES
    from stormer.data.iterative_dataset import get_data_given_path
    from stormer.models.hub.rescene_longterm import ResceneSimulator, lowpass_blur
    from train_rescene_longterm import _doy_from_file_idx, _parse_stem, load_frozen_trunk
    from infer_rescene_longterm import _build_train_index, _doy_clim_norm
    from train_rescene_generative import SpectralGenHead

    torch.manual_seed(seed)
    variables = list(MODEL_VARIABLES)
    mean = np.concatenate([np.load(norm_dir / "normalize_mean.npz")[v] for v in variables]).astype(np.float32)
    std = np.concatenate([np.load(norm_dir / "normalize_std.npz")[v] for v in variables]).astype(np.float32)
    diff_std = np.concatenate([np.load(norm_dir / "normalize_diff_std_6.npz")[v] for v in variables]).astype(np.float32)
    transform = transforms.Normalize(mean, std)

    trunk = load_frozen_trunk(DEFAULT_EMA050, variables, "cpu")
    blob = torch.load(SLOW_CKPT, map_location="cpu", weights_only=False)
    pad_mode = (blob.get("args") or {}).get("pad_mode", "geo_cyclic")
    model = ResceneSimulator(trunk, n_vars=len(variables), pad_mode=pad_mode).eval()
    model.set_norm_stats(torch.tensor(mean), torch.tensor(std),
                         torch.zeros(len(mean)), torch.tensor(diff_std))
    model.slow.load_state_dict(blob["slow_state_dict"])

    gb = torch.load(GEN_CKPT, map_location="cpu", weights_only=False)
    ga = gb.get("args", {})
    gen = SpectralGenHead(len(variables), n_rad=int(ga.get("n_rad", 24)),
                          out_scale=float(ga.get("out_scale", 0.5))).eval()
    gen.load_state_dict(gb["gen_state_dict"])
    n_slow = sum(p.numel() for p in model.slow.parameters())
    n_gen = sum(p.numel() for p in gen.parameters())

    path = root_dir / "test" / ic
    x0 = transform(torch.tensor(get_data_given_path(str(path), variables)).float()).unsqueeze(0)
    fi0 = _parse_stem(ic)[1]
    clim = _doy_clim_norm(_build_train_index(str(root_dir / "train")), fi0 + 1,
                          variables, transform, exclude_year=2022).unsqueeze(0)

    H, W = x0.shape[-2:]
    with torch.no_grad():
        y_trunk = model.trunk_step(x0, variables, interval_hours=6.0)
        x_slow, _ = model.step(x0, variables,
                               doy=torch.full((1,), float(_doy_from_file_idx(fi0))),
                               lead_hours=torch.full((1,), 6.0), clim=clim,
                               interval_hours=6.0)
        z = torch.randn(1, len(variables), H, W)
        p = gen(x_slow, z=z)
        ky = torch.fft.fftfreq(H).view(H, 1) * H
        kx = torch.fft.rfftfreq(W).view(1, W // 2 + 1) * W
        ktot = torch.sqrt(ky ** 2 + kx ** 2)
        gain = torch.tensor(band_gain(ktot.numpy()), dtype=p.dtype)
        p = torch.fft.irfft2(torch.fft.rfft2(p, norm="ortho") * gain, s=(H, W), norm="ortho")
        vscale = torch.ones(1, len(variables), 1, 1)
        for name, val in VAR_SCALE.items():
            vscale[0, variables.index(name)] = val
        p = vscale * p
        y_next = x_slow + p

    jz = variables.index("geopotential_500")
    lp = lowpass_blur(y_trunk, model.slow.blur_k)
    hp = y_trunk - lp

    def phys(t, add_mean=True):                        # -> geopotential meters
        v = t[0, jz].numpy() * std[jz] + (mean[jz] if add_mean else 0.0)
        return (v / G).astype(np.float32)

    # radial envelope: bins index a normalized radius, so report each bin at the
    # mean total wavenumber of the modes it contains
    bins = gen.bins.numpy()
    kt = ktot.numpy()
    nb = gen.log_A.shape[1]
    kbin = np.array([kt[bins == i].mean() if np.any(bins == i) else np.nan for i in range(nb)])
    lat_full = np.load(root_dir / "lat.npy")
    print(f"[fig1] slow {n_slow/1e6:.4f} M   gen {n_gen/1e6:.4f} M", flush=True)
    return dict(
        x_t=phys(x0), lp=phys(lp), hp=phys(hp, False), slow=phys(x_slow),
        pert=phys(p, False), y=phys(y_next), z=z[0, jz].numpy().astype(np.float32),
        log_A=gen.log_A.numpy(), kbin=kbin,
        var_names=np.array(variables), n_slow=n_slow, n_gen=n_gen,
        lat=(lat_full[1:] if lat_full.size == 121 else lat_full),
        lon=np.load(root_dir / "lon.npy"), ic=np.array(ic),
    )


# ------------------------------------------------------------- primitives ---
def fx(x_mm):
    return x_mm / FIG_W_MM


def fy(y_mm):
    return y_mm / FIG_H_MM


def box(fig, x, y, w, h, *, ec=HAIR, fc=TINT, lw=0.6, z=2):
    """Rounded, lightly filled component box (the Ham-style schematic look)."""
    fig.add_artist(FancyBboxPatch((fx(x), fy(y)), fx(w), fy(h), transform=fig.transFigure,
                                  boxstyle=f"round,pad=0,rounding_size={fy(2.2):.4f}",
                                  facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))


def text(fig, x, y, s, *, fs=FS_MAIN, c=INK, ha="center", va="center", weight="normal",
         style="normal", z=8):
    return fig.text(fx(x), fy(y), s, fontsize=fs, color=c, ha=ha, va=va,
                    fontweight=weight, fontstyle=style, zorder=z)


def flow(fig, pts, *, c=GRAY, lw=LW_HAIR, arrow=True, ls="-", z=3):
    """Polyline in millimetres, optionally with an arrowhead on the last leg."""
    xs = [fx(p[0]) for p in pts]
    ys = [fy(p[1]) for p in pts]
    fig.add_artist(Line2D(xs, ys, transform=fig.transFigure, color=c, lw=lw, ls=ls,
                          solid_capstyle="round", solid_joinstyle="round", zorder=z))
    if arrow:
        fig.add_artist(FancyArrowPatch((xs[-2], ys[-2]), (xs[-1], ys[-1]),
                                       transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=MS_ARR, lw=lw, color=c,
                                       linestyle=ls, shrinkA=0, shrinkB=0, zorder=z))


def thumb(fig, x, y, w, data, lon, lat, *, cmap, vmin, vmax, edge=HAIR, lw=0.3):
    """Robinson thumbnail, lower-left in mm, width in mm; height follows the projection."""
    import cartopy.crs as ccrs
    from cartopy.util import add_cyclic_point

    h = w / 1.97
    d, ln = add_cyclic_point(data, coord=lon)
    ax = fig.add_axes([fx(x), fy(y), fx(w), fy(h)], projection=ccrs.Robinson())
    ax.set_global()
    ax.contourf(ln, lat, np.clip(d, vmin, vmax), levels=np.linspace(vmin, vmax, 13), cmap=cmap,
                transform=ccrs.PlateCarree())
    try:
        ax.coastlines(linewidth=0.15, color="0.1", alpha=0.7)
    except Exception:
        pass
    ax.spines["geo"].set_linewidth(lw)
    ax.spines["geo"].set_edgecolor(edge)
    ax.set_zorder(6)
    return ax, h


def cbar(fig, x, y, w, cmap, vmin, vmax, labels, *, h=1.1, fs=FS_SUB):
    """Hairline color bar with two end labels and nothing else."""
    cax = fig.add_axes([fx(x), fy(y), fx(w), fy(h)])
    cax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=cmap,
               extent=[0, 1, 0, 1])
    cax.set_xticks([]); cax.set_yticks([])
    for s in cax.spines.values():
        s.set_linewidth(0.3); s.set_edgecolor(HAIR)
    text(fig, x - 0.8, y + h / 2, labels[0], fs=fs, c=GRAY, ha="right")
    text(fig, x + w + 0.8, y + h / 2, labels[1], fs=fs, c=GRAY, ha="left")


# --------------------------------------------------------------- panel a ----
# Ham-style model diagram: data as stacked, slanted map slabs; modules as 3-D blocks; left-to-right flow.
SW, SH = 13.0, 6.5                     # slab width / height, mm
Y_LP, Y_HP, Y_MID, Y_GEN = 124.0, 108.0, 93.0, 70.0
FS_IN = 4.8                            # text inside block faces
LEARN_TXT, FIXED = "white", "0.80"


def _t(ax, x, y, s, *, fs=FS_SUB, c=INK, ha="center", va="center", weight="normal", z=9, ls=1.0):
    ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, fontweight=weight, zorder=z, linespacing=ls)


def _block(ax, x, yc, w, label, color, *, h=7.5, d=3.0, txt="white"):
    hd.cuboid(ax, x, yc - h / 2, w, h, d, color)
    _t(ax, x + w / 2, yc, label, fs=FS_IN, c=txt, ls=0.95)
    dx = d * np.cos(np.deg2rad(35.0))
    return x + w + dx, yc                # right edge of the block (incl. depth)


def _sl(cx_left, yc):
    """lower-left corner of a slab whose left edge mid-point sits at (cx_left, yc)"""
    return cx_left - SH * hd.SKEW / 2, yc - SH / 2


def panel_a(fig, d, extra):
    ax = hd.canvas(fig, FIG_W_MM, FIG_H_MM)
    lon, lat = d["lon"], d["lat"]
    skew_dx = SH * hd.SKEW
    right_mid = lambda x0: x0 + SW + skew_dx / 2          # right edge mid-point x of a slab at x0

    # --- input state: stack of variables (Z500 in front) ---------------------------------------
    stack = [(k, f, cm) for k, f, cm in extra][:3]
    x0, y0 = 3.0, Y_MID - SH / 2
    for i, (name, f, cm) in reversed(list(enumerate(stack, start=1))):
        hd.slab(ax, x0 + 1.8 * i, y0 + 1.8 * i, SW, SH, f, lon, lat, cmap=cm, coast=False, z=2 + 0.1 * (3 - i))
    hd.slab(ax, x0, y0, SW, SH, d["x_t"], lon, lat, cmap="RdYlBu_r", z=3)
    _t(ax, 14.0, Y_MID + 12.2, r"Input state $x_t$", fs=FS_MAIN, weight="bold")
    _t(ax, 11.5, Y_MID - 5.6, "69 variables, 1.5°", c=GRAY)
    hd.arrow(ax, (right_mid(x0) + 0.4, Y_MID), (29.0, Y_MID))

    # --- frozen backbone ----------------------------------------------------------------------
    hd.region(ax, 27.0, 80.0, 36.5, 26.0, RAWC)
    _t(ax, 27.0, 111.2, "Frozen backbone", fs=FS_MAIN, weight="bold", ha="left", c=hd.shade(RAWC, -0.45))
    _t(ax, 27.0, 108.0, "6-h step, not trained", ha="left", c=GRAY)
    hd.cuboid(ax, 30.0, Y_MID - 8.0, 3.0, 16.0, 4.5, hd.shade(RAWC, -0.25))
    for xb in (37.0, 42.0, 47.0, 52.0):
        hd.cuboid(ax, xb, Y_MID - 8.0, 3.0, 16.0, 4.5, RAWC)
    hd.cuboid(ax, 57.5, Y_MID - 6.0, 3.0, 12.0, 4.5, hd.shade(RAWC, -0.25))
    _t(ax, 32.2, 82.6, "Patch\nembedding", fs=FS_IN, c=GRAY, ls=0.95)
    _t(ax, 47.0, 82.6, "Transformer\nblocks", fs=FS_IN, c=GRAY, ls=0.95)
    _t(ax, 59.6, 82.6, "Head", fs=FS_IN, c=GRAY)

    # --- low/high-pass split --------------------------------------------------------------------
    hd.path(ax, [(63.6, Y_MID), (64.8, Y_MID), (64.8, Y_LP), (67.4, Y_LP)])
    hd.path(ax, [(64.8, Y_MID), (64.8, Y_HP), (67.4, Y_HP)])
    hp_m = float(np.percentile(np.abs(d["hp"]), 99.0))
    hd.slab(ax, *_sl(67.8, Y_LP), SW, SH, d["lp"], lon, lat, cmap="RdYlBu_r", z=3)
    hd.slab(ax, *_sl(67.8, Y_HP), SW, SH, d["hp"], lon, lat, cmap="RdBu_r", vmin=-hp_m, vmax=hp_m, z=3)
    _t(ax, 74.8, Y_LP + 5.6, r"Low-pass $LP$", fs=FS_MAIN)
    _t(ax, 74.2, Y_HP - 5.6, r"High-pass $HP$", fs=FS_MAIN)
    _t(ax, 74.5, (Y_LP + Y_HP) / 2, r"Blur, $k=9$", c=GRAY)

    # --- slow clock ----------------------------------------------------------------------------
    hd.region(ax, 87.0, 100.5, 53.0, 33.5, DETC)
    _t(ax, 87.0, 137.6, "Slow clock", fs=FS_MAIN, weight="bold", ha="left", c=hd.shade(DETC, -0.35))
    _t(ax, 101.0, 137.6, "0.33 M parameters, deterministic", ha="left", c=DETC)
    lp_out = _block(ax, 92.0, Y_LP, 14.0, "Climatology\nblend " + r"$\alpha(h)$", DETC)
    _t(ax, 104.0, 131.4, "Climatology, day of year, lead", c=GRAY, fs=FS_IN)
    hd.arrow(ax, (99.0, 130.5), (99.0, 129.6), lw=0.5, ms=3.5)
    hd.arrow(ax, (right_mid(67.8 - skew_dx / 2) + 0.3, Y_LP), (91.8, Y_LP))
    hd.arrow(ax, (right_mid(67.8 - skew_dx / 2) + 0.3, Y_HP), (91.8, Y_HP))
    xr = xr_prev_end = 92.0
    for w, lab in ((7.0, "FiLM"), (4.5, "1×1"), (7.0, "CNN"), (9.0, "Spectral\ndamping")):
        if xr > 92.0:
            hd.arrow(ax, (xr_prev_end + 0.2, Y_HP), (xr - 0.2, Y_HP), lw=0.5, ms=3.5)
        xr_prev_end, _ = _block(ax, xr, Y_HP, w, lab, DETC)
        xr = xr_prev_end + 2.0
    hp_out = xr_prev_end
    _t(ax, 96.0, 116.3, "Day of year, lead", c=GRAY, fs=FS_IN)
    hd.arrow(ax, (96.0, 115.2), (96.0, 113.7), lw=0.5, ms=4)
    sx, sy = 137.6, 116.0
    hd.plus(ax, sx, sy, r=1.5)
    hd.path(ax, [(lp_out[0] + 0.2, Y_LP), (sx, Y_LP), (sx, sy + 1.6)], lw=0.6)
    hd.path(ax, [(hp_out + 0.2, Y_HP), (sx, Y_HP), (sx, sy - 1.6)], lw=0.6)
    hd.arrow(ax, (sx + 1.6, sy), (141.7, sy))
    hd.slab(ax, *_sl(141.9, sy), SW, SH, d["slow"], lon, lat, cmap="RdYlBu_r", z=3)
    _t(ax, 148.8, sy + 5.6, r"$y_{LP}+HP'$", fs=FS_MAIN)

    # --- generative head -----------------------------------------------------------------------
    hd.region(ax, 87.0, 60.5, 53.0, 21.5, ACC)
    _t(ax, 87.0, 85.6, "Generative head", fs=FS_MAIN, weight="bold", ha="left", c=hd.shade(ACC, -0.35))
    _t(ax, 112.5, 85.6, "0.06 M parameters", ha="left", c=ACC)
    hd.noise_slab(ax, *_sl(67.8, Y_GEN), SW, SH, seed=3)
    _t(ax, 74.2, Y_GEN - 5.6, r"White noise $z$", fs=FS_MAIN)
    hd.arrow(ax, (right_mid(67.8 - skew_dx / 2) + 0.3, Y_GEN), (91.8, Y_GEN))
    xr = xr_prev_end = 92.0
    mask_x = 0.0
    blocks = ((8.0, "Envelope\n" + r"$A_v(k)$", FIXED, INK), (8.0, "Mask $m$,\n" + r"$a_v$", ACC, LEARN_TXT),
              (7.0, "Band\nlimit " + r"$\mathcal{B}$", FIXED, INK), (7.0, "AR(1)\n" + r"$\rho=0.9$", FIXED, INK))
    for i, (w, lab, col, tc) in enumerate(blocks):
        if i:
            hd.arrow(ax, (xr_prev_end + 0.2, Y_GEN), (xr - 0.2, Y_GEN), lw=0.5, ms=3.5)
        if i == 1:
            mask_x = xr + w / 2 + 1.2
        xr_prev_end, _ = _block(ax, xr, Y_GEN, w, lab, col, txt=tc)
        xr = xr_prev_end + 2.0
    hd.arrow(ax, (xr_prev_end + 0.2, Y_GEN), (141.6, Y_GEN))
    pt_m = float(np.percentile(np.abs(d["pert"]), 99.0))
    hd.slab(ax, *_sl(141.9, Y_GEN), SW, SH, d["pert"], lon, lat, cmap="RdBu_r", vmin=-pt_m, vmax=pt_m, z=3)
    _t(ax, 148.2, Y_GEN - 5.6, r"Perturbation $p_t$", fs=FS_MAIN)
    # learned / fixed key
    for k, (col, lab) in enumerate(((ACC, "Learned"), (FIXED, "Fixed"))):
        ax.add_patch(Rectangle((118.0 + 11.0 * k, 62.0), 2.0, 2.0, fc=col, ec=hd.shade(col, -0.35), lw=0.4, zorder=8))
        _t(ax, 120.8 + 11.0 * k, 63.0, lab, fs=FS_IN, c=GRAY, ha="left")
    # the mask depends on the state only through the slow-clock output
    hd.path(ax, [(148.0, sy - SH / 2 - 0.3), (148.0, 89.4), (mask_x, 89.4), (mask_x, 76.1)], ls=(0, (2.0, 1.4)), lw=0.5,
            color="0.4", ms=4)
    _t(ax, 131.0, 90.9, "Conditions the mask", c=GRAY, fs=FS_IN)

    # --- sum and output ------------------------------------------------------------------------
    px = 162.0
    hd.path(ax, [(right_mid(141.9 - skew_dx / 2) + 0.3, sy), (px, sy), (px, Y_MID + 2.4)])
    hd.path(ax, [(right_mid(141.9 - skew_dx / 2) + 0.3, Y_GEN), (px, Y_GEN), (px, Y_MID - 2.4)])
    hd.plus(ax, px, Y_MID, r=2.2)
    hd.arrow(ax, (px + 2.3, Y_MID), (166.9, Y_MID))
    hd.slab(ax, *_sl(167.2, Y_MID), SW, SH, d["y"], lon, lat, cmap="RdYlBu_r", z=3)
    _t(ax, 174.5, Y_MID + 6.0, r"Next state $y_{t+1}$", fs=FS_MAIN, weight="bold")
    _t(ax, 173.8, Y_MID - 5.6, "One ensemble member", c=GRAY)

    # --- autoregressive loop -------------------------------------------------------------------
    hd.path(ax, [(174.0, Y_MID - 7.6), (174.0, 57.0), (9.5, 57.0), (9.5, Y_MID - 7.0)], lw=0.5, color="0.45", ms=4)
    _t(ax, 92.0, 55.4, "Autoregressive rollout: each output is the next input (6-h step, fresh noise every step)", c=GRAY)
    return ax


# ------------------------------------------------- perturbation, in full ----
EQ_Y, NOTE_Y = 45.4, 39.4
AX_B = [fx(14.0), fy(12.6), fx(64.0), fy(20.0)]
AX_C = [fx(104.0), fy(12.6), fx(64.0), fy(20.0)]


def _tidy(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.4)
        ax.spines[s].set_color(GRAY)
    ax.tick_params(width=0.4, length=1.8, colors=GRAY, pad=1.6)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_color(INK)


def panel_b(fig, d):
    """The amplitude envelope actually stored in the checkpoint."""
    ax = fig.add_axes(AX_B)
    names = list(d["var_names"])
    k = d["kbin"]
    A = np.exp(d["log_A"])
    show = [("geopotential_500", "Z500", VAR_SHADES[0], 1.1),
            ("2m_temperature", "T2m", VAR_SHADES[1], 1.0),
            ("mean_sea_level_pressure", "MSLP", VAR_SHADES[2], 1.0)]
    ok = np.isfinite(k) & (k > 0)
    for i, (name, lab, c, lw) in enumerate(show):
        j = names.index(name)
        ax.plot(k[ok], A[j][ok], color=c, lw=lw, solid_capstyle="round")
        # colored text is the key; a framed legend would be one box too many
        ax.text(0.035, 0.30 - 0.115 * i, lab, transform=ax.transAxes,
                fontsize=FS_SUB, color=c, ha="left", va="center")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1, 60)
    ax.set_xticks([1, 3, 10, 30]); ax.set_xticklabels(["1", "3", "10", "30"])
    ax.minorticks_off()
    ax.set_xlabel("Total wavenumber $k$", labelpad=1.5)
    ax.set_ylabel(r"Envelope $A_v(k)$", labelpad=1.5)
    ax.axvline(PERT_KCUT, color=GRAY, lw=0.4, ls=(0, (1.6, 1.6)))
    _tidy(ax)


def panel_c(fig):
    """The band limit, evaluated exactly as at inference."""
    ax = fig.add_axes(AX_C)
    kk = np.linspace(0, 30, 3001)
    g = band_gain(kk)
    ax.fill_between(kk, 0, g, color=ACC, alpha=0.10, lw=0)
    ax.plot(kk, g, color=ACC, lw=1.0, solid_capstyle="round")
    ax.axvline(PERT_KCUT, color=GRAY, lw=0.4, ls=(0, (1.6, 1.6)))
    ax.set_xlim(0, 30); ax.set_ylim(0, 1.18)
    ax.set_xticks([0, 8, 20, 30])
    ax.set_yticks([0, 0.54, 1.0]); ax.set_yticklabels(["0", "0.54", "1"])
    ax.set_xlabel("Total wavenumber $k$", labelpad=1.5)
    ax.set_ylabel(r"Gain of $\mathcal{B}$", labelpad=1.5)
    ax.annotate(r"Mid-band $\times$0.54", xy=(13.8, 0.54), xytext=(13.8, 0.30),
                fontsize=FS_SUB, color=GRAY, ha="center", va="center")
    ax.annotate(r"$k\leq20$", xy=(19.2, 1.06), fontsize=FS_SUB, color=INK,
                ha="right", va="center")
    ax.annotate("Nothing forced\nabove $k=24$", xy=(24.4, 0.02), xytext=(25.4, 0.62),
                fontsize=FS_SUB, color=GRAY, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.35, color=HAIR,
                                shrinkA=1.0, shrinkB=1.0))
    _tidy(ax)


def perturbation_block(fig):
    fig.add_artist(Line2D([fx(4.0), fx(179.0)], [fy(52.5)] * 2,
                          transform=fig.transFigure, color=FAINT, lw=LW_RULE))
    text(fig, 52.0, EQ_Y,
         r"$\tilde p_t = s_v a_v\,\mathcal{B}\!\left[\,m(y_{LP}{+}HP')\;"
         r"\mathcal{F}^{-1}\!\left(A_v(k)\,\hat z\right)\right]$", fs=FS_EQ)
    text(fig, 137.0, EQ_Y,
         r"$p_t=\rho\,p_{t-1}+\sqrt{1-\rho^{2}}\;\tilde p_t,\quad \rho=0.9$", fs=FS_EQ)
    text(fig, 52.0, NOTE_Y, r"$A_v$ fixed to the measured ERA5 anomaly spectrum, "
         "not learned", fs=FS_SUB, c=GRAY)
    text(fig, 137.0, NOTE_Y, r"$a_v$ learned;    $s_v$:  $T_{2\mathrm{m}}\times0.70$,   "
         r"MSLP$\,\times2.8$", fs=FS_SUB, c=GRAY)


# ------------------------------------------------------------------ main ----
def letter(fig, x, y, s):
    fig.text(fx(x), fy(y), s, fontsize=npj.FS_PANEL, fontweight="bold", color=INK,
             ha="left", va="bottom", zorder=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", default=str(DATA_DIR))
    ap.add_argument("--norm_dir", default=str(NORM_DIR))
    ap.add_argument("--ic", default="2022_0000.h5")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--out", default=str(PSF / "gen_fig1_schematic.png"))
    args = ap.parse_args()

    if args.rebuild or not CACHE.exists():
        d = build_fields(args.ic, Path(args.root_dir), Path(args.norm_dir), args.seed)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, **d)
        print(f"wrote {CACHE}", flush=True)
    d = dict(np.load(CACHE, allow_pickle=True))

    npj.use()
    plt.rcParams.update({"mathtext.fontset": "dejavusans"})

    # other variables of the same initial state, drawn behind Z500 in the input stack
    from stormer.data.iterative_dataset import get_data_given_path
    extra = []
    try:
        names = ["2m_temperature", "mean_sea_level_pressure", "specific_humidity_700"]
        arr = get_data_given_path(str(Path(args.root_dir) / "test" / str(d["ic"])), names)
        for f, cm in zip(arr, ("RdYlBu_r", "PuOr_r", "BrBG")):
            extra.append(("", np.asarray(f, float), cm))
    except Exception as e:                             # data not available: plain slabs
        print(f"[fig1] input stack without extra variables ({e})", flush=True)
        extra = [("", np.zeros_like(d["x_t"]), "Greys")] * 3

    fig = npj.figure(npj.DOUBLE, height_mm=FIG_H_MM)
    panel_a(fig, d, extra)
    perturbation_block(fig)
    panel_b(fig, d)
    panel_c(fig)

    letter(fig, 1.5, 137.2, "a")
    letter(fig, 3.0, 34.6, "b")
    letter(fig, 93.0, 34.6, "c")

    pad = 0.02 / npj.DOUBLE
    fig.add_artist(Line2D([pad, 1.0 - pad], [0.5, 0.5], transform=fig.transFigure,
                          color="none", lw=0))
    npj.save(fig, Path(args.out))


if __name__ == "__main__":
    main()
