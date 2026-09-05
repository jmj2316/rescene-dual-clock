import numpy as np
import torch


# --------------------------------------------------------
# 2D sine-cosine position embedding
# References:
# Transformer: https://github.com/tensorflow/models/blob/master/official/nlp/transformer/model_utils.py
# MoCo v3: https://github.com/facebookresearch/moco-v3
# --------------------------------------------------------
def get_2d_sincos_pos_embed(embed_dim, grid_size_h, grid_size_w, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size_h, dtype=np.float32)
    grid_w = np.arange(grid_size_w, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size_h, grid_size_w])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


def geo_sincos_pos_embed(lat, lon, patch_size: int, embed_dim: int):
    """
    Continuous geographic sincos PE from 1D lat/lon arrays.

    lat: (H,) degrees, lon: (W,) degrees (torch or numpy).
    Patch-center coordinates are averaged over each ``patch_size`` window, then
    encoded with the same frequency basis as index-based 2D sincos.

    Returns torch ``(1, L, D)`` on ``lat``'s device/dtype when torch inputs are used;
    otherwise float32 CPU tensor.
    """
    if not torch.is_tensor(lat):
        lat = torch.tensor(np.asarray(lat), dtype=torch.float32)
    if not torch.is_tensor(lon):
        lon = torch.tensor(np.asarray(lon), dtype=torch.float32)
    lat = lat.to(dtype=torch.float32).reshape(-1)
    lon = lon.to(dtype=torch.float32).reshape(-1)
    H, W = int(lat.numel()), int(lon.numel())
    p = int(patch_size)
    if H % p != 0 or W % p != 0:
        raise ValueError(f"lat/lon length ({H},{W}) must be divisible by patch_size={p}")

    # Patch-center lat/lon (mean over the patch window)
    lat_c = lat.view(H // p, p).mean(dim=1)  # h_tokens
    lon_c = lon.view(W // p, p).mean(dim=1)  # w_tokens
    # Normalize degrees to a similar scale as index grids (~O(1))
    lat_n = lat_c / 90.0
    lon_n = lon_c / 180.0
    grid_lat, grid_lon = torch.meshgrid(lat_n, lon_n, indexing="ij")  # (h,w)
    grid = torch.stack([grid_lon, grid_lat], dim=0).unsqueeze(1)  # (2,1,h,w) — w first like numpy helper

    assert embed_dim % 2 == 0
    half = embed_dim // 2

    def _encode(pos_2d: torch.Tensor, dim: int) -> torch.Tensor:
        # pos_2d: (h, w) -> (L, dim) with dim even
        assert dim % 2 == 0
        om = torch.arange(dim // 2, device=pos_2d.device, dtype=torch.float32)
        om = om / (dim / 2.0)
        om = 1.0 / (10000**om)
        flat = pos_2d.reshape(-1).to(dtype=torch.float32)
        out = flat[:, None] * om[None, :]
        return torch.cat([out.sin(), out.cos()], dim=1)

    emb_w = _encode(grid[0, 0], half)  # lon
    emb_h = _encode(grid[1, 0], half)  # lat
    emb = torch.cat([emb_w, emb_h], dim=1)  # (L, D)
    return emb.unsqueeze(0)


# --------------------------------------------------------
# Interpolate position embeddings for high-resolution
# References:
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------
def interpolate_pos_embed(model, checkpoint_model, new_size=(64, 128)):
    if "net.embedding.pos_embed" in checkpoint_model:
        pos_embed_checkpoint = checkpoint_model["net.embedding.pos_embed"]
        embedding_size = pos_embed_checkpoint.shape[-1]
        orig_num_patches = pos_embed_checkpoint.shape[-2]
        patch_size = model.patch_size
        w_h_ratio = 2
        orig_h = int((orig_num_patches // w_h_ratio) ** 0.5)
        orig_w = w_h_ratio * orig_h
        orig_size = (orig_h, orig_w)
        new_size = (new_size[0] // patch_size, new_size[1] // patch_size)
        # print (orig_size)
        # print (new_size)
        if orig_size[0] != new_size[0]:
            print("Interpolate PEs from %dx%d to %dx%d" % (orig_size[0], orig_size[1], new_size[0], new_size[1]))
            pos_tokens = pos_embed_checkpoint.reshape(-1, orig_size[0], orig_size[1], embedding_size).permute(
                0, 3, 1, 2
            )
            new_pos_tokens = torch.nn.functional.interpolate(
                pos_tokens, size=(new_size[0], new_size[1]), mode="bicubic", align_corners=False
            )
            new_pos_tokens = new_pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            checkpoint_model["net.embedding.pos_embed"] = new_pos_tokens


def interpolate_channel_embed(checkpoint_model, new_len):
    if "net.channel_embed" in checkpoint_model:
        channel_embed_checkpoint = checkpoint_model["net.channel_embed"]
        old_len = channel_embed_checkpoint.shape[1]
        if new_len <= old_len:
            checkpoint_model["net.channel_embed"] = channel_embed_checkpoint[:, :new_len]
