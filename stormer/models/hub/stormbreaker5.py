"""
Stormbreaker5 — adaLN-conditioned StepsNet backbone (split-width embedding + two-stage transformers).

Checkpoint layout matches :class:`Stormbreaker5B` in ``stormbreaker5_b.py``.
YAML files may include ``use_cnn_head`` / ``cnn_head_channels``; EMA epoch-050 weights
use the linear ``FinalLayer`` only (no Conv head tensors in ``head.*``), so those flags are ignored.

Also exposes building blocks reused by ``stormbreaker5_no_adaln``.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple, Union

import torch

from .stormbreaker5_b import (
    MemEffAttention,
    Stormbreaker5B,
    TimestepEmbedder,
    VariableAwareEmbedding,
    _classify_variables,
)


class Stormbreaker5(Stormbreaker5B):
    """
    Canonical class name for configs and Hugging Face–compatible ``Sonny`` (subclass).

    Implements encoding hooks used by ``stormbreaker5_flow.Stormbreaker5FeatureExtractor``
    (``forward_encode_with_intermediates``, ``decode_from_y2``).
    """

    def __init__(
        self,
        in_img_size,
        variables,
        patch_size: int = 2,
        hidden_size: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        step_ratio: float = 0.5,
        group1_vars=None,
        group2_vars=None,
        use_cnn_head: bool = False,
        cnn_head_channels: int = 256,
        dynamic_pos_embed: bool = False,
        geo_pos_embed: bool = False,
        **kwargs,
    ):
        for _k in (
            "depth_step1",
            "gradient_checkpointing",
            "dropout_step2",
            "use_cnn_head",
            "cnn_head_channels",
        ):
            kwargs.pop(_k, None)
        # Drop Sparse-Reslim / SonnyV2-only kwargs if present in YAML
        for _k in list(kwargs.keys()):
            if str(_k).startswith("sparse_reslim"):
                kwargs.pop(_k, None)
        super().__init__(
            in_img_size=in_img_size,
            variables=variables,
            patch_size=patch_size,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            step_ratio=step_ratio,
            group1_vars=group1_vars,
            group2_vars=group2_vars,
            dynamic_pos_embed=dynamic_pos_embed,
            geo_pos_embed=geo_pos_embed,
            **kwargs,
        )

    def forward_encode_with_intermediates(
        self,
        x: torch.Tensor,
        variables: List[str],
        time_interval: torch.Tensor,
        step1_fracs: Union[Sequence[float], Tuple[float, ...]] = (0.25, 0.5),
    ):
        """Run embedding through Step 1 + Step 2; return Step 1 feats at ``depth * frac`` and final ``y2``."""
        x = self.embedding(x, variables)
        x = self.embed_norm_layer(x)
        time_interval_emb = self.t_embedder(time_interval)
        x1 = x[:, :, : self.d1]
        x2 = x[:, :, self.d1 :]
        time_emb_1 = self.time_proj_step1(time_interval_emb)
        depth_1 = len(self.step1_blocks)
        needed = set()
        for frac in step1_fracs:
            k = int(round(float(frac) * depth_1)) - 1
            k = max(0, min(depth_1 - 1, k))
            needed.add(k)
        y1 = x1
        step1_hidden = {}
        for i, block in enumerate(self.step1_blocks):
            y1 = block(y1, time_emb_1)
            if i in needed:
                step1_hidden[i] = y1.clone()
        x_step2 = torch.cat([y1, x2], dim=2)
        y2 = x_step2
        for block in self.step2_blocks:
            y2 = block(y2, time_interval_emb)
        feats_ordered = []
        for frac in step1_fracs:
            k = int(round(float(frac) * depth_1)) - 1
            k = max(0, min(depth_1 - 1, k))
            feats_ordered.append(step1_hidden[k])
        return {
            "step1_feats": feats_ordered,
            "y2": y2,
            "time_interval_emb": time_interval_emb,
        }

    def decode_from_y2(self, y2, time_interval=None, time_interval_emb=None):
        if time_interval_emb is None:
            if time_interval is None:
                raise ValueError("Provide time_interval or time_interval_emb.")
            c = self.t_embedder(time_interval)
        else:
            c = time_interval_emb
        tok = self.head(y2, c)
        return self.unpatchify(tok)


__all__ = [
    "Stormbreaker5",
    "Stormbreaker5B",
    "MemEffAttention",
    "TimestepEmbedder",
    "VariableAwareEmbedding",
    "_classify_variables",
]
