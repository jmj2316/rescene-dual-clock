import torch
import torch.nn as nn
from timm.models.vision_transformer import trunc_normal_, Mlp
from xformers.ops import memory_efficient_attention, unbind
from .weather_embedding import WeatherEmbedding  # 기존에 사용하던 모듈


class VariableAwareEmbedding(nn.Module):
    """
    Physics-Informed Variable Embedding Module
    - 변수의 물리적 특성(Group 1: Dynamics, Group 2: Thermodynamics)에 따라
    - 서로 다른 임베딩 레이어(d1, d2)를 통과시켜 채널을 분리합니다.
    """
    def __init__(self, 
        group1_vars,  # Dynamics 변수 리스트 (예: U, V, Z, P)
        group2_vars,  # Thermodynamics 변수 리스트 (예: T, Q)
        img_size, 
        patch_size, 
        d1,           # Group 1이 변환될 차원 크기 (예: 512)
        d2,           # Group 2가 변환될 차원 크기 (예: 512)
        num_heads,    # Attention head 수
        dynamic_pos_embed: bool = False,
        geo_pos_embed: bool = False,
    ):
        super().__init__()
        self.group1_vars = group1_vars
        self.group2_vars = group2_vars
        
        self.embed1 = WeatherEmbedding(
            variables=group1_vars, 
            img_size=img_size, 
            patch_size=patch_size, 
            embed_dim=d1,
            num_heads=num_heads,
            dynamic_pos_embed=dynamic_pos_embed,
            geo_pos_embed=geo_pos_embed,
        )
        
        self.embed2 = WeatherEmbedding(
            variables=group2_vars, 
            img_size=img_size, 
            patch_size=patch_size, 
            embed_dim=d2,
            num_heads=num_heads,
            dynamic_pos_embed=dynamic_pos_embed,
            geo_pos_embed=geo_pos_embed,
        )
    
    def forward(self, x, variables, lat=None, lon=None):
        """
        x: (Batch, Total_Vars, H, W)
        variables: 현재 배치에 들어온 전체 변수 이름 리스트
        """
        
        idx1 = [variables.index(v) for v in self.group1_vars if v in variables]
        idx2 = [variables.index(v) for v in self.group2_vars if v in variables]
        
        if len(idx1) != len(self.group1_vars) or len(idx2) != len(self.group2_vars):
             pass 
        x1_input = x[:, idx1, :, :]  # (B, N1, H, W)
        x2_input = x[:, idx2, :, :]  # (B, N2, H, W)
        
        emb1 = self.embed1(x1_input, self.group1_vars, lat=lat, lon=lon)
        emb2 = self.embed2(x2_input, self.group2_vars, lat=lat, lon=lon)
        
        return torch.cat([emb1, emb2], dim=2)


def modulate(x, shift, scale):
    """AdaLN modulate. ``shift``/``scale`` may be ``(B, D)`` or token-wise ``(B, L, D)``."""
    if shift.ndim == 2:
        shift = shift.unsqueeze(1)
        scale = scale.unsqueeze(1)
    return x * (1 + scale) + shift


def _gate_mul(gate, y):
    if gate.ndim == 2:
        return gate.unsqueeze(1) * y
    return gate * y


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size):
        super().__init__()
        self.mlp = nn.Linear(1, hidden_size)

    def forward(self, t):
        return self.mlp(t.unsqueeze(-1))


class MemEffAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_bias=None, extra_kv=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)

        q, k, v = unbind(qkv, 2)

        if extra_kv is not None:
            # extra_kv: (B, K, C) — project with same qkv, keep K/V only
            Bk, Ktok, _ = extra_kv.shape
            assert Bk == B
            e_qkv = self.qkv(extra_kv).reshape(B, Ktok, 3, self.num_heads, C // self.num_heads)
            _, ek, ev = unbind(e_qkv, 2)
            k = torch.cat([k, ek], dim=1)
            v = torch.cat([v, ev], dim=1)

        x = memory_efficient_attention(q, k, v, attn_bias=attn_bias)
        x = x.reshape([B, N, C])

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    """
    An transformers block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = MemEffAttention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, extra_kv=None):
        # c: (B, D) or (B, L, D)
        # extra_kv: optional (B, K, D) analog keys/values for attention prior
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + _gate_mul(gate_msa, self.attn(modulate(self.norm1(x), shift_msa, scale_msa), extra_kv=extra_kv))
        x = x + _gate_mul(gate_mlp, self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp)))
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.Identity()
        # self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


def _classify_variables(variables):
    """
    변수를 물리적 특성에 따라 두 그룹으로 분류합니다.
    - Group 1 (Dynamics): U, V, Z (wind components, geopotential), pressure
    - Group 2 (Thermodynamics): T (temperature), Q (specific humidity)
    """
    group1_vars = []  # Dynamics
    group2_vars = []  # Thermodynamics
    
    for var in variables:
        var_lower = var.lower()
        # Dynamics: wind components (u, v), geopotential (z), pressure
        if any(keyword in var_lower for keyword in ['u_component', 'v_component', 'geopotential', 'pressure', 'mslp']):
            group1_vars.append(var)
        # Thermodynamics: temperature, specific humidity
        elif any(keyword in var_lower for keyword in ['temperature', 'specific_humidity', 'humidity']):
            group2_vars.append(var)
        else:
            # 기본값: Dynamics로 분류 (보수적 접근)
            group1_vars.append(var)
    
    return group1_vars, group2_vars


class Stormbreaker5B(nn.Module):
    """
    Stormbreaker5 with ViT-Base configuration.
    StepsNet architecture with Variable-Aware Embedding.
    Splits the input into two parts (x1, x2) and processes them in two steps:
    - Step 1 (Slow Path): Process x1 with smaller network (width d1)
    - Step 2 (Fast Path): Concatenate processed y1 and x2, then process with full network
    """
    def __init__(self, 
        in_img_size,
        variables,
        patch_size=2,
        hidden_size=768,  # ViT-B: 768
        depth=12,  # ViT-B: 12
        num_heads=12,  # ViT-B: 12
        mlp_ratio=4.0,
        step_ratio=0.5,  # Step 1에 할당할 채널 비율 (보통 절반 사용)
        group1_vars=None,  # Dynamics 변수 리스트 (None이면 자동 분류)
        group2_vars=None,  # Thermodynamics 변수 리스트 (None이면 자동 분류)
        dynamic_pos_embed: bool = False,
        geo_pos_embed: bool = False,
    ):
        super().__init__()
        
        if in_img_size[0] % patch_size != 0:
            pad_size = patch_size - in_img_size[0] % patch_size
            in_img_size = (in_img_size[0] + pad_size, in_img_size[1])
        self.in_img_size = in_img_size
        self.variables = variables
        self.patch_size = patch_size
        self.geo_pos_embed = bool(geo_pos_embed)
        self.dynamic_pos_embed = bool(dynamic_pos_embed) or self.geo_pos_embed
        
        # --- StepsNet 구현 핵심 부분 ---
        
        # Step 1과 Step 2의 차원(Width) 계산
        self.d1 = int(hidden_size * step_ratio)  # Step 1 너비 (예: 384)
        self.d2 = hidden_size - self.d1           # 나머지 (예: 384)
        
        # 변수 그룹 분류
        if group1_vars is None or group2_vars is None:
            self.group1_vars, self.group2_vars = _classify_variables(variables)
        else:
            self.group1_vars = group1_vars
            self.group2_vars = group2_vars
        
        # 1. Variable-Aware Embedding
        self.embedding = VariableAwareEmbedding(
            group1_vars=self.group1_vars,
            group2_vars=self.group2_vars,
            img_size=in_img_size,
            patch_size=patch_size,
            d1=self.d1,
            d2=self.d2,
            num_heads=num_heads,
            dynamic_pos_embed=self.dynamic_pos_embed,
            geo_pos_embed=self.geo_pos_embed,
        )
        self.embed_norm_layer = nn.LayerNorm(hidden_size)
        
        # interval embedding
        self.t_embedder = TimestepEmbedder(hidden_size)
        
        # Head 개수도 너비에 맞춰 조정 (Head당 차원 유지)
        head_dim = hidden_size // num_heads
        self.num_heads_1 = max(1, self.d1 // head_dim)  # 최소 1개
        self.num_heads_2 = num_heads  # Step 2는 전체 너비를 사용하므로 원래 헤드 수
        
        # 깊이 배분 (논문에서는 깊이를 더 깊게 늘리는 것을 권장)
        # 여기서는 단순하게 반반 나눕니다 (필요시 조정 가능)
        depth_1 = depth // 2
        depth_2 = depth - depth_1
        
        # Step 1 Blocks (너비가 d1으로 작음)
        self.step1_blocks = nn.ModuleList([
            Block(self.d1, self.num_heads_1, mlp_ratio=mlp_ratio) 
            for _ in range(depth_1)
        ])
        
        # Step 2 Blocks (너비가 hidden_size로 복귀)
        self.step2_blocks = nn.ModuleList([
            Block(hidden_size, self.num_heads_2, mlp_ratio=mlp_ratio) 
            for _ in range(depth_2)
        ])
        
        # **중요**: Step 1 블록들은 d1 크기의 입력을 받는데, 
        # TimestepEmbedder는 hidden_size 크기를 뱉으므로 차원을 맞춰줘야 합니다.
        self.time_proj_step1 = nn.Linear(hidden_size, self.d1)
        
        # Prediction Head (기존과 동일)
        self.head = FinalLayer(hidden_size, patch_size, len(variables))

        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        trunc_normal_(self.t_embedder.mlp.weight, std=0.02)
        
        # adaLN 초기화 (각 Step별로 수행)
        for block in self.step1_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        for block in self.step2_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.head.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.head.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.head.linear.weight, 0)
        nn.init.constant_(self.head.linear.bias, 0)
        
        # 추가된 time projection 초기화
        trunc_normal_(self.time_proj_step1.weight, std=0.02)

    def unpatchify(self, x: torch.Tensor, h=None, w=None):
        """
        x: (B, L, V * patch_size**2)
        return imgs: (B, V, H, W)

        When ``h``/``w`` are omitted under ``dynamic_pos_embed``, infer token grid
        from ``L`` (needed for multi-res batches whose H,W differ from ``in_img_size``).
        """
        p = self.patch_size
        v = len(self.variables)
        if h is not None and w is not None:
            h_tokens, w_tokens = h // p, w // p
        elif getattr(self, "dynamic_pos_embed", False):
            L = int(x.shape[1])
            w_tokens = self.in_img_size[1] // p
            if w_tokens > 0 and L % w_tokens == 0:
                h_tokens = L // w_tokens
            else:
                h_tokens = None
                target_w = self.in_img_size[1] // p
                for wt in range(int(L**0.5), 0, -1):
                    if L % wt == 0:
                        a, b = L // wt, wt
                        if abs(b - target_w) <= abs(a - target_w):
                            h_tokens, w_tokens = a, b
                        else:
                            h_tokens, w_tokens = b, a
                        break
                if h_tokens is None:
                    raise ValueError(f"Cannot factor token length L={L} for unpatchify")
        else:
            h_tokens = self.in_img_size[0] // p
            w_tokens = self.in_img_size[1] // p
        assert h_tokens * w_tokens == x.shape[1], (h_tokens, w_tokens, x.shape[1])

        x = x.reshape(shape=(x.shape[0], h_tokens, w_tokens, p, p, v))
        x = torch.einsum("nhwpqv->nvhpwq", x)
        imgs = x.reshape(shape=(x.shape[0], v, h_tokens * p, w_tokens * p))
        return imgs

    def forward(self, x, variables, time_interval):
        H, W = x.shape[-2], x.shape[-1]
        # 1. 임베딩 (B, L, hidden_size)
        x = self.embedding(x, variables) 
        x = self.embed_norm_layer(x)
        
        # 시간 임베딩 (B, hidden_size)
        time_interval_emb = self.t_embedder(time_interval)
        
        # --- StepsNet Forward ---
        
        # 2. 채널 분할 (Split)
        x1 = x[:, :, :self.d1]  # (B, L, d1)
        x2 = x[:, :, self.d1:]  # (B, L, d2)
        
        # 3. Step 1 실행 (Slow Path)
        time_emb_1 = self.time_proj_step1(time_interval_emb)  # (B, d1)
        
        y1 = x1
        for block in self.step1_blocks:
            y1 = block(y1, time_emb_1)
            
        # 4. Step 2 준비 (Concatenate)
        x_step2 = torch.cat([y1, x2], dim=2)  # (B, L, hidden_size)
        
        # 5. Step 2 실행 (Fast Path)
        y2 = x_step2
        for block in self.step2_blocks:
            y2 = block(y2, time_interval_emb)
            
        # ------------------------
        
        x = self.head(y2, time_interval_emb)
        x = self.unpatchify(x, h=H, w=W)
        
        return x

