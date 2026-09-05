"""
Rescene Long-Term Simulator on frozen Stormbreaker5 / EMA-050.

Fast clock  : frozen EMA-050 one-step (6h) AR trunk
Slow clock  : learnable post-step corrector (season_v2)
  - lead-aware LP blend toward DOY clim (seasonal mean anchor)
  - FiLM / CNN residual only on high-pass anomaly (no free absolute bias)
  - spectral soft-damping on HP vs clim HP
  - optional analog LP prior (skipped when identical to clim)
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from stormer.models.hub.geo_padding import GeoCyclicPadding


def lat_weights(h: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    lats = torch.linspace(-89.25, 89.25, h, device=device, dtype=dtype)
    w = torch.cos(torch.deg2rad(lats)).clamp_min(0.0)
    return (w / w.mean()).view(1, 1, h, 1)


def lowpass_blur(x: torch.Tensor, k: int = 9) -> torch.Tensor:
    """Separable box blur as a cheap large-scale projector."""
    k = max(3, int(k) | 1)
    pad = k // 2
    b, c, h, w = x.shape
    kernel = torch.ones(c, 1, 1, k, device=x.device, dtype=x.dtype) / float(k)
    y = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="circular"), kernel, groups=c)
    kernel_v = torch.ones(c, 1, k, 1, device=x.device, dtype=x.dtype) / float(k)
    y = F.conv2d(F.pad(y, (0, 0, pad, pad), mode="replicate"), kernel_v, groups=c)
    return y


def radial_log_spectrum(x: torch.Tensor, n_bins: int = 16) -> torch.Tensor:
    """
    Latitude-weighted 2D power spectrum, radially binned (log).
    x: (B, V, H, W) -> (B, V, n_bins)
    """
    b, v, h, w = x.shape
    lw = lat_weights(h, x.device, x.dtype)
    xw = x * lw.sqrt()
    spec = torch.fft.rfft2(xw, norm="ortho")
    power = (spec.real.square() + spec.imag.square()).clamp_min(1e-12)
    yy = torch.fft.fftfreq(h, device=x.device).abs().view(h, 1)
    xx = torch.fft.rfftfreq(w, device=x.device).abs().view(1, w // 2 + 1)
    radius = torch.sqrt(yy.square() + xx.square())
    rmax = float(radius.max().clamp_min(1e-6))
    edges = torch.linspace(0.0, rmax, n_bins + 1, device=x.device, dtype=x.dtype)
    out = []
    flat_r = radius.reshape(-1)
    flat_p = power.reshape(b, v, -1)
    for i in range(n_bins):
        mask = (flat_r >= edges[i]) & (flat_r < edges[i + 1] if i + 1 < n_bins else flat_r <= edges[i + 1])
        if not bool(mask.any()):
            out.append(torch.full((b, v), -20.0, device=x.device, dtype=x.dtype))
            continue
        mean_p = flat_p[:, :, mask].mean(dim=-1).clamp_min(1e-12)
        out.append(mean_p.log())
    return torch.stack(out, dim=-1)


def _build_fine_residual(n_vars: int, hidden: int, pad_mode: str) -> nn.Sequential:
    """3x3 residual CNN with either zero pad or GeoCyclicPadding (lon cyclic + pole reflect)."""
    pad_mode = str(pad_mode).lower()
    if pad_mode in ("zero", "zeros", "constant"):
        return nn.Sequential(
            nn.Conv2d(n_vars, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, n_vars, kernel_size=3, padding=1),
        )
    if pad_mode in ("geo_cyclic", "geo", "geocyclic"):
        return nn.Sequential(
            GeoCyclicPadding(1),
            nn.Conv2d(n_vars, hidden, kernel_size=3, padding=0),
            nn.GELU(),
            GeoCyclicPadding(1),
            nn.Conv2d(hidden, n_vars, kernel_size=3, padding=0),
        )
    raise ValueError(f"Unknown pad_mode={pad_mode!r}; use 'zero' or 'geo_cyclic'")


def _last_conv2d(module: nn.Module) -> nn.Conv2d:
    last = None
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise RuntimeError("no Conv2d found")
    return last


class SlowClockCorrector(nn.Module):
    """Lead-aware LP clim blend + HP-only residual (season_v2)."""

    def __init__(
        self,
        n_vars: int,
        hidden: int = 128,
        blur_k: int = 9,
        n_spec_bins: int = 16,
        max_residual: float = 0.35,
        pad_mode: str = "geo_cyclic",
        a_max: float = 0.85,
        lead_center: float = 4.5,
        lead_scale: float = 0.85,
    ) -> None:
        super().__init__()
        self.n_vars = int(n_vars)
        self.blur_k = int(blur_k)
        self.n_spec_bins = int(n_spec_bins)
        self.max_residual = float(max_residual)
        self.pad_mode = str(pad_mode)
        self.a_max = float(a_max)
        self.lead_center = float(lead_center)
        self.lead_scale = float(lead_scale)

        self.doy_emb = nn.Sequential(
            nn.Linear(2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.lead_emb = nn.Sequential(
            nn.Linear(1, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, hidden),
            nn.SiLU(),
        )
        self.state_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(n_vars, hidden),
            nn.SiLU(),
        )
        # FiLM on HP anomaly only (no absolute-state beta)
        self.film = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_vars * 2),
        )
        # Small channel-wise HP residual + spatial fine residual on HP
        self.hp_channel = nn.Sequential(
            nn.Conv2d(n_vars, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, n_vars, kernel_size=1),
        )
        self.fine_residual = _build_fine_residual(n_vars, hidden, self.pad_mode)
        self.spec_logit = nn.Parameter(torch.zeros(n_vars, n_spec_bins))
        # Optional analog LP prior (kept weak; skipped if tensor is clim)
        self.analog_gate = nn.Sequential(nn.Linear(hidden * 3, n_vars), nn.Sigmoid())
        # Per-var mild modulation of lead schedule (around 1)
        self.lead_amp = nn.Sequential(nn.Linear(hidden * 3, n_vars), nn.Sigmoid())

        nn.init.zeros_(self.hp_channel[-1].weight)
        nn.init.zeros_(self.hp_channel[-1].bias)
        last_fine = _last_conv2d(self.fine_residual)
        nn.init.zeros_(last_fine.weight)
        nn.init.zeros_(last_fine.bias)
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        # Bias analog gate toward ~0 at init (logit of ~0.05)
        nn.init.constant_(self.analog_gate[-2].bias, -3.0)
        nn.init.zeros_(self.analog_gate[-2].weight)

    @staticmethod
    def _doy_feats(doy: torch.Tensor) -> torch.Tensor:
        ang = 2.0 * torch.pi * (doy.float() - 1.0) / 365.25
        return torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1)

    def lead_blend_alpha(self, lead_hours: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """a in [0, a_max]: short lead ~0, long lead -> a_max. Shape (B, V, 1, 1)."""
        b = lead_hours.shape[0]
        log_lead = torch.log1p(lead_hours.float().view(b, 1))
        base = torch.sigmoid((log_lead - self.lead_center) / self.lead_scale)  # (B,1)
        amp = 0.5 + self.lead_amp(cond)  # (B,V) in (0.5, 1.5)
        a = self.a_max * base * amp
        return a.clamp(0.0, self.a_max).view(b, self.n_vars, 1, 1)

    def forward(
        self,
        state: torch.Tensor,
        doy: torch.Tensor,
        lead_hours: torch.Tensor,
        clim: Optional[torch.Tensor] = None,
        analog_boundary: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        state/clim/analog_boundary: (B, V, H, W) normalized space
        doy: (B,)
        lead_hours: (B,) or scalar tensor
        """
        b, v, h, w = state.shape
        if lead_hours.ndim == 0:
            lead_hours = lead_hours.expand(b)
        lead_feat = self.lead_emb(torch.log1p(lead_hours.float()).view(b, 1) / 8.0)
        doy_feat = self.doy_emb(self._doy_feats(doy))
        pool_feat = self.state_pool(state)
        cond = torch.cat([doy_feat, lead_feat, pool_feat], dim=-1)

        trunk_lp = lowpass_blur(state, self.blur_k)
        trunk_hp = state - trunk_lp

        if clim is not None:
            clim_lp = lowpass_blur(clim, self.blur_k)
            clim_hp = clim - clim_lp
            a = self.lead_blend_alpha(lead_hours, cond)
            y_lp = (1.0 - a) * trunk_lp + a * clim_lp
        else:
            clim_lp = trunk_lp
            clim_hp = trunk_hp
            a = torch.zeros(b, v, 1, 1, device=state.device, dtype=state.dtype)
            y_lp = trunk_lp

        # Optional analog LP nudge only if distinct tensor from clim
        use_analog = (
            analog_boundary is not None
            and clim is not None
            and analog_boundary.data_ptr() != clim.data_ptr()
        )
        if use_analog:
            ag = 0.15 * self.analog_gate(cond).view(b, v, 1, 1)
            a_lp = lowpass_blur(analog_boundary, self.blur_k)
            y_lp = y_lp + ag * (a_lp - y_lp)

        # FiLM + residual on HP anomaly only
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        gamma = 0.1 * torch.tanh(gamma).view(b, v, 1, 1)
        beta = 0.05 * torch.tanh(beta).view(b, v, 1, 1)
        hp = trunk_hp * (1.0 + gamma) + beta
        res = self.hp_channel(hp) + 0.25 * self.fine_residual(hp)
        res = self.max_residual * torch.tanh(res)
        hp = hp + res

        # Spectral soft damping of HP toward clim HP
        mean_damp = torch.sigmoid(self.spec_logit).mean(dim=-1).view(1, v, 1, 1)
        if clim is not None:
            hp = hp - mean_damp * 0.5 * (hp - clim_hp)

        y = y_lp + hp

        info = {
            "lead_alpha_mean": a.mean().detach(),
            "gamma_abs": gamma.abs().mean().detach(),
            "beta_abs": beta.abs().mean().detach(),
            "res_abs": res.abs().mean().detach(),
            "spec_damp_mean": mean_damp.mean().detach(),
        }
        return y, info


class ResceneSimulator(nn.Module):
    """Frozen fast trunk + learnable slow clock.

    Trunk predicts a *normalized tendency*; the absolute next state is
    ``inp_norm^{-1}(x) + diff_std * pred_diff`` then re-normalized.
    Slow clock corrects the resulting normalized absolute state.
    """

    def __init__(
        self,
        trunk: nn.Module,
        n_vars: int,
        inp_mean: Optional[torch.Tensor] = None,
        inp_std: Optional[torch.Tensor] = None,
        diff_mean: Optional[torch.Tensor] = None,
        diff_std: Optional[torch.Tensor] = None,
        **slow_kwargs,
    ) -> None:
        super().__init__()
        self.trunk = trunk
        for p in self.trunk.parameters():
            p.requires_grad = False
        self.trunk.eval()
        self.slow = SlowClockCorrector(n_vars=n_vars, **slow_kwargs)
        self.n_vars = n_vars
        self._has_norm = False
        if inp_mean is not None:
            self.set_norm_stats(inp_mean, inp_std, diff_mean, diff_std)

    def set_norm_stats(
        self,
        inp_mean: torch.Tensor,
        inp_std: torch.Tensor,
        diff_mean: torch.Tensor,
        diff_std: torch.Tensor,
    ) -> None:
        t_mean = inp_mean.view(1, -1, 1, 1).float()
        t_std = inp_std.view(1, -1, 1, 1).float()
        t_dmean = diff_mean.view(1, -1, 1, 1).float()
        t_dstd = diff_std.view(1, -1, 1, 1).float()
        if not self._has_norm:
            self.register_buffer("inp_mean", t_mean, persistent=False)
            self.register_buffer("inp_std", t_std, persistent=False)
            self.register_buffer("diff_mean", t_dmean, persistent=False)
            self.register_buffer("diff_std", t_dstd, persistent=False)
            self._has_norm = True
        else:
            self.inp_mean.copy_(t_mean.to(device=self.inp_mean.device, dtype=self.inp_mean.dtype))
            self.inp_std.copy_(t_std.to(device=self.inp_std.device, dtype=self.inp_std.dtype))
            self.diff_mean.copy_(t_dmean.to(device=self.diff_mean.device, dtype=self.diff_mean.dtype))
            self.diff_std.copy_(t_dstd.to(device=self.diff_std.device, dtype=self.diff_std.dtype))

    def train(self, mode: bool = True):
        super().train(mode)
        self.trunk.eval()  # trunk always eval
        return self

    def _denorm_inp(self, x_norm: torch.Tensor) -> torch.Tensor:
        return x_norm * self.inp_std + self.inp_mean

    def _norm_inp(self, x_phys: torch.Tensor) -> torch.Tensor:
        return (x_phys - self.inp_mean) / self.inp_std.clamp_min(1e-6)

    def _denorm_diff(self, d_norm: torch.Tensor) -> torch.Tensor:
        return d_norm * self.diff_std + self.diff_mean

    @torch.no_grad()
    def trunk_step(
        self,
        x: torch.Tensor,
        variables: Sequence[str],
        interval_hours: float = 6.0,
    ) -> torch.Tensor:
        """One residual AR step → next absolute state in *input-normalized* space.

        Stormbreaker5 was trained with ``time_interval = hours / 10`` (see
        ``inference_stormbreaker5_1.5deg.rollout_ensemble``).
        """
        if not getattr(self, "_has_norm", False):
            raise RuntimeError("Call set_norm_stats(...) before trunk_step")
        # CRITICAL: model expects hours/10, not raw hours
        interval = torch.full(
            (x.shape[0],),
            float(interval_hours) / 10.0,
            device=x.device,
            dtype=x.dtype,
        )
        pred_diff_norm = self.trunk(x, list(variables), interval)
        pred_phys = self._denorm_inp(x) + self._denorm_diff(pred_diff_norm)
        return self._norm_inp(pred_phys)

    def step(
        self,
        x: torch.Tensor,
        variables: Sequence[str],
        doy: torch.Tensor,
        lead_hours: torch.Tensor,
        clim: Optional[torch.Tensor] = None,
        analog_boundary: Optional[torch.Tensor] = None,
        interval_hours: float = 6.0,
    ) -> Tuple[torch.Tensor, dict]:
        with torch.no_grad():
            y = self.trunk_step(x, variables, interval_hours=interval_hours)
        y, info = self.slow(y, doy=doy, lead_hours=lead_hours, clim=clim, analog_boundary=analog_boundary)
        return y, info

    def rollout(
        self,
        x0: torch.Tensor,
        variables: Sequence[str],
        doy0: torch.Tensor,
        n_steps: int,
        clim_seq: Optional[torch.Tensor] = None,
        analog_seq: Optional[torch.Tensor] = None,
        interval_hours: float = 6.0,
        collect_every: int = 1,
    ) -> Tuple[torch.Tensor, List[dict]]:
        """
        clim_seq/analog_seq: optional (n_steps, B, V, H, W) or (B, V, H, W) broadcast.
        Returns preds at collected steps: (T, B, V, H, W)
        """
        x = x0
        outs = []
        infos = []
        for t in range(n_steps):
            lead = torch.full((x.shape[0],), float((t + 1) * interval_hours), device=x.device)
            doy = ((doy0.float() - 1.0 + (t + 1) * interval_hours / 24.0) % 365.25) + 1.0
            clim_t = None
            if clim_seq is not None:
                clim_t = clim_seq[t] if clim_seq.ndim == 5 else clim_seq
            analog_t = None
            if analog_seq is not None:
                analog_t = analog_seq[t] if analog_seq.ndim == 5 else analog_seq
            x, info = self.step(
                x,
                variables,
                doy=doy,
                lead_hours=lead,
                clim=clim_t,
                analog_boundary=analog_t,
                interval_hours=interval_hours,
            )
            if (t + 1) % collect_every == 0:
                outs.append(x)
                infos.append(info)
        return torch.stack(outs, dim=0), infos


def spectral_lock_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    n_bins: int = 16,
) -> torch.Tensor:
    sp = radial_log_spectrum(pred, n_bins=n_bins)
    st = radial_log_spectrum(target, n_bins=n_bins)
    return F.mse_loss(sp, st)


def weighted_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    w = lat_weights(pred.shape[-2], pred.device, pred.dtype)
    return ((pred - target).square() * w).mean()
