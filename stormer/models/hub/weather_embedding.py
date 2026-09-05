from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import PatchEmbed, trunc_normal_

from stormer.utils.pos_embed import (
    get_2d_sincos_pos_embed,
    get_1d_sincos_pos_embed_from_grid,
    geo_sincos_pos_embed,
)


class WeatherEmbedding(nn.Module):
    """
    Per-variable patch tokenization + optional cross-attention over variables.

    ``use_variable_attention=False``: mean-aggregate over variables (no attention).
    ``shared_patch_embed=True``: one shared ``PatchEmbed`` for all variables (lighter).
    ``geo_pos_embed=True``: use continuous lat/lon sincos PE (requires lat/lon in forward).
    """

    def __init__(
        self,
        variables,
        img_size,
        patch_size=2,
        embed_dim=1024,
        num_heads=16,
        *,
        use_variable_attention: bool = True,
        shared_patch_embed: bool = False,
        dynamic_pos_embed: bool = False,
        geo_pos_embed: bool = False,
    ):
        super().__init__()

        self.img_size = img_size
        self.patch_size = patch_size
        self.variables = variables
        self.use_variable_attention = use_variable_attention
        self.shared_patch_embed = shared_patch_embed
        self.geo_pos_embed = bool(geo_pos_embed)
        # Geo PE implies on-the-fly PE; keep dynamic flag true for checkpoint / callers.
        self.dynamic_pos_embed = bool(dynamic_pos_embed) or self.geo_pos_embed

        if shared_patch_embed:
            self.token_patch = PatchEmbed(None, patch_size, 1, embed_dim)
            self.token_embeds = None
        else:
            self.token_patch = None
            self.token_embeds = nn.ModuleList(
                [PatchEmbed(None, patch_size, 1, embed_dim) for _ in range(len(variables))]
            )

        self.num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)
        self.embed_dim = embed_dim

        self.channel_embed, self.channel_map = self.create_var_embedding(embed_dim)

        if use_variable_attention:
            self.channel_query = nn.Parameter(torch.zeros(1, 1, embed_dim), requires_grad=True)
            self.channel_agg = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        else:
            self.register_parameter("channel_query", None)
            self.channel_agg = None

        # Fixed buffer (or Parameter kept for checkpoint compat); dynamic/geo mode recomputes in forward.
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, embed_dim),
            requires_grad=not (self.dynamic_pos_embed or self.geo_pos_embed),
        )

        self.initialize_weights()

    def _sincos_pos(self, h_tokens: int, w_tokens: int, device, dtype):
        pe = get_2d_sincos_pos_embed(self.embed_dim, h_tokens, w_tokens, cls_token=False)
        return torch.tensor(pe, dtype=dtype, device=device).unsqueeze(0)

    def _geo_pos(self, lat, lon, device, dtype):
        pe = geo_sincos_pos_embed(lat, lon, self.patch_size, self.embed_dim)
        return pe.to(device=device, dtype=dtype)

    def initialize_weights(self):
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1],
            int(self.img_size[0] / self.patch_size),
            int(self.img_size[1] / self.patch_size),
            cls_token=False,
        )
        self.pos_embed.data.copy_(torch.tensor(pos_embed, dtype=torch.float32).unsqueeze(0))

        channel_embed = get_1d_sincos_pos_embed_from_grid(
            self.channel_embed.shape[-1], np.arange(len(self.variables))
        )
        self.channel_embed.data.copy_(torch.tensor(channel_embed, dtype=torch.float32).unsqueeze(0))

        if self.shared_patch_embed and self.token_patch is not None:
            w = self.token_patch.proj.weight.data
            trunc_normal_(w.view([w.shape[0], -1]), std=0.02)
        elif self.token_embeds is not None:
            for i in range(len(self.token_embeds)):
                w = self.token_embeds[i].proj.weight.data
                trunc_normal_(w.view([w.shape[0], -1]), std=0.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def create_var_embedding(self, dim):
        var_embed = nn.Parameter(torch.zeros(1, len(self.variables), dim), requires_grad=True)
        var_map = {}
        idx = 0
        for var in self.variables:
            var_map[var] = idx
            idx += 1
        return var_embed, var_map

    @lru_cache(maxsize=None)
    def get_var_ids(self, vars, device):
        ids = [int(self.channel_map[var]) for var in vars]
        out = torch.empty(len(ids), dtype=torch.long, device=device)
        for i, v in enumerate(ids):
            out[i] = v
        return out

    def get_var_emb(self, var_emb, vars):
        ids = self.get_var_ids(vars, var_emb.device)
        return var_emb[:, ids, :]

    def aggregate_variables(self, x: torch.Tensor):
        """
        x: B, V, L, D
        """
        if not self.use_variable_attention:
            return x.mean(dim=1)

        assert self.channel_agg is not None and self.channel_query is not None
        b, _, l, _ = x.shape
        x = torch.einsum("bvld->blvd", x)
        x = x.flatten(0, 1)

        var_query = self.channel_query.repeat_interleave(x.shape[0], dim=0)
        x, _ = self.channel_agg(var_query, x, x)
        x = x.squeeze()

        x = x.unflatten(dim=0, sizes=(b, l))
        return x

    def forward(self, x: torch.Tensor, variables, lat=None, lon=None):
        if isinstance(variables, list):
            variables = tuple(variables)

        H, W = x.shape[-2], x.shape[-1]
        embeds = []
        var_ids = self.get_var_ids(variables, x.device)

        for i in range(len(var_ids)):
            xi = x[:, i : i + 1]
            if self.shared_patch_embed and self.token_patch is not None:
                embed_variable = self.token_patch(xi)
            else:
                id = var_ids[i]
                embed_variable = self.token_embeds[id](xi)
            embeds.append(embed_variable)
        x = torch.stack(embeds, dim=1)  # B, V, L, D

        var_embed = self.get_var_emb(self.channel_embed, variables)
        x = x + var_embed.unsqueeze(2)

        if self.geo_pos_embed and lat is not None and lon is not None:
            if lat.numel() != H or lon.numel() != W:
                raise ValueError(
                    f"geo PE lat/lon length ({lat.numel()},{lon.numel()}) != spatial ({H},{W})"
                )
            pos = self._geo_pos(lat, lon, x.device, x.dtype)
        elif self.dynamic_pos_embed:
            pos = self._sincos_pos(
                H // self.patch_size, W // self.patch_size, x.device, x.dtype
            )
        else:
            pos = self.pos_embed
        x = x + pos.unsqueeze(1)

        x = self.aggregate_variables(x)
        return x
