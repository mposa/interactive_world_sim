from functools import partial
from typing import Any, Literal, Optional

import torch
from einops import rearrange
from rotary_embedding_torch import RotaryEmbedding
from torch import nn

from interactive_world_sim.algorithms.latent_dynamics.models.cm_latent_dynamics import (
    NoiseLevelSequential,
    ResnetBlock,
)
from interactive_world_sim.algorithms.latent_dynamics.models.complementarity_latent_dynamics import (
    ComplementarityDynamicsOutput,
)
from interactive_world_sim.algorithms.models.attention import (
    SpatialAttentionBlock,
    TemporalAttentionBlock,
)
from interactive_world_sim.algorithms.models.embeddings import (
    TimestepEmbedding,
    Timesteps,
)


class ComplementarityCMLatentDynamics(nn.Module):
    """CMLatentDynamics-style attention backbone with complementarity heads."""

    supports_sequence = True

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        n_lambda: int = 16,
        dim: int = 64,
        action_emb_dim: int = 128,
        resnet_block_groups: int = 8,
        dim_mults: list[int] = [1, 2, 4, 8],  # noqa
        attn_resolutions: list[int] = [1, 2, 4, 8],  # noqa
        attn_dim_head: int = 32,
        attn_heads: int = 4,
        use_linear_attn: bool = True,
        use_init_temporal_attn: bool = True,
        init_kernel_size: int = 7,
        is_causal: bool = True,
        time_emb_type: Literal["sinusoidal", "rotary"] = "rotary",
        alpha: float = 1e-2,
        basis_scale: float = 0.1,
        q_init_bias: float = 0.0,
        predict_delta: bool = True,
        clean_noise_level: int = 15,
        dtype: torch.dtype = torch.float32,
        **_: Any,
    ) -> None:
        super().__init__()
        self.dtype = dtype
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.n_lambda = n_lambda
        self.alpha = alpha
        self.basis_scale = basis_scale
        self.q_init_bias = q_init_bias
        self.predict_delta = predict_delta
        self.clean_noise_level = clean_noise_level
        self.use_init_temporal_attn = use_init_temporal_attn
        self.is_causal = is_causal

        init_dim = dim
        channels = latent_dim
        dim_mults = list(dim_mults)
        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:], strict=False))
        mid_dim = dims[-1]

        noise_level_emb_dim = dim * 8
        self.noise_level_pos_embedding = nn.Sequential(
            Timesteps(dim, True, 0),
            TimestepEmbedding(
                in_channels=dim,
                time_embed_dim=noise_level_emb_dim // 2,
                dtype=dtype,
            ),
        )
        self.action_emd = nn.Sequential(
            nn.Linear(action_dim, 64, dtype=dtype),
            nn.ReLU(inplace=True),
            nn.Linear(64, 128, dtype=dtype),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128, dtype=dtype),
            nn.ReLU(inplace=True),
            nn.Linear(128, action_emb_dim, dtype=dtype),
        )

        self.rotary_time_pos_embedding = (
            RotaryEmbedding(dim=attn_dim_head) if time_emb_type == "rotary" else None
        )

        init_padding = init_kernel_size // 2
        self.init_conv = nn.Conv3d(
            channels,
            init_dim,
            kernel_size=(1, init_kernel_size, init_kernel_size),
            padding=(0, init_padding, init_padding),
            dtype=dtype,
        )
        self.init_temporal_attn = (
            TemporalAttentionBlock(
                dim=init_dim,
                heads=attn_heads,
                dim_head=attn_dim_head,
                is_causal=is_causal,
                rotary_emb=self.rotary_time_pos_embedding,
            )
            if use_init_temporal_attn
            else nn.Identity()
        )

        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        block_klass = partial(ResnetBlock, groups=resnet_block_groups)
        block_klass_noise = partial(
            ResnetBlock,
            groups=resnet_block_groups,
            emb_dim=noise_level_emb_dim,
            cond_dim=action_emb_dim,
        )
        spatial_attn_klass = partial(
            SpatialAttentionBlock,
            heads=attn_heads,
            dim_head=attn_dim_head,
        )
        temporal_attn_klass = partial(
            TemporalAttentionBlock,
            heads=attn_heads,
            dim_head=attn_dim_head,
            is_causal=is_causal,
            rotary_emb=self.rotary_time_pos_embedding,
        )

        curr_resolution = 1
        for idx, (dim_in, dim_out) in enumerate(in_out):
            is_last = idx == len(in_out) - 1
            use_attn = curr_resolution in attn_resolutions
            self.down_blocks.append(
                nn.ModuleList(
                    [
                        NoiseLevelSequential(
                            block_klass_noise(dim_in, dim_out),
                            block_klass_noise(dim_out, dim_out),
                            (
                                spatial_attn_klass(
                                    dim_out,
                                    use_linear=use_linear_attn and not is_last,
                                )
                                if use_attn
                                else nn.Identity()
                            ),
                            temporal_attn_klass(dim_out) if use_attn else nn.Identity(),
                        ),
                        nn.Identity(),
                    ]
                )
            )
            curr_resolution *= 2 if not is_last else 1

        self.mid_block = NoiseLevelSequential(
            block_klass_noise(mid_dim, mid_dim),
            spatial_attn_klass(mid_dim),
            temporal_attn_klass(mid_dim),
            block_klass_noise(mid_dim, mid_dim),
        )

        for idx, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = idx == len(in_out) - 1
            use_attn = curr_resolution in attn_resolutions
            self.up_blocks.append(
                NoiseLevelSequential(
                    block_klass_noise(dim_out * 2, dim_in),
                    block_klass_noise(dim_in, dim_in),
                    (
                        spatial_attn_klass(
                            dim_in,
                            use_linear=use_linear_attn and idx > 0,
                        )
                        if use_attn
                        else nn.Identity()
                    ),
                    temporal_attn_klass(dim_in) if use_attn else nn.Identity(),
                    nn.Identity(),
                )
            )
            curr_resolution //= 2 if not is_last else 1

        self.out_block = block_klass(dim * 2, dim)
        self.base_head = nn.Conv3d(dim, latent_dim, kernel_size=1, dtype=dtype)
        self.basis_head = nn.Conv3d(
            dim,
            n_lambda * latent_dim,
            kernel_size=1,
            dtype=dtype,
        )
        self.global_head = nn.Sequential(
            nn.Linear(dim, dim, dtype=dtype),
            nn.SiLU(),
            nn.Linear(dim, n_lambda * n_lambda + n_lambda, dtype=dtype),
        )

        nn.init.zeros_(self.base_head.weight)
        nn.init.zeros_(self.base_head.bias)
        nn.init.normal_(self.basis_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.basis_head.bias)
        nn.init.zeros_(self.global_head[-1].weight)
        nn.init.zeros_(self.global_head[-1].bias)
        with torch.no_grad():
            self.global_head[-1].bias[-n_lambda:].fill_(q_init_bias)
        self = self.to(dtype)

    def _forward_features(
        self,
        x: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, num_frames, _, _ = x.shape
        noise_levels = torch.full(
            (num_frames, batch_size),
            self.clean_noise_level,
            device=x.device,
            dtype=torch.long,
        )
        noise_levels_new = rearrange(noise_levels, "f b -> b f")
        noise_level_emb = self.noise_level_pos_embedding(noise_levels_new)
        noise_level_emb = torch.cat([noise_level_emb, noise_level_emb], dim=-1)
        action_emb = self.action_emd(rearrange(action, "t b d -> b t d"))

        x = self.init_conv(x)
        x = self.init_temporal_attn(x)
        h = x.clone()
        hs = []

        for block, downsample in self.down_blocks:
            h = block(h, noise_level_emb, action_emb)
            hs.append(h)
            h = downsample(h)

        h = self.mid_block(h, noise_level_emb, action_emb)

        for block in self.up_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = block(h, noise_level_emb, action_emb)

        h = torch.cat([h, x], dim=1)
        return self.out_block(h)

    def forward(
        self,
        latent: torch.Tensor,
        action: torch.Tensor,
    ) -> ComplementarityDynamicsOutput:
        """Compute complementarity parameters for one transition or a sequence."""
        is_sequence = latent.dim() == 5
        if is_sequence:
            batch_size, num_frames, _, height, width = latent.shape
            latent_in = rearrange(latent, "b t c h w -> b c t h w")
            action_in = rearrange(action, "b t a -> t b a")
        else:
            batch_size, _, height, width = latent.shape
            num_frames = 1
            latent_in = latent.unsqueeze(2)
            action_in = action.unsqueeze(0)

        features = self._forward_features(latent_in, action_in)
        delta = self.base_head(features)
        base_next = latent_in + delta if self.predict_delta else delta
        basis = self.basis_head(features)
        basis = basis.reshape(
            batch_size,
            self.n_lambda,
            self.latent_dim,
            num_frames,
            height,
            width,
        )
        basis = self.basis_scale * basis

        pooled = features.mean(dim=(-1, -2))
        pooled = rearrange(pooled, "b c t -> (b t) c")
        global_out = self.global_head(pooled)
        u_raw, q_vector = torch.split(
            global_out,
            [self.n_lambda * self.n_lambda, self.n_lambda],
            dim=-1,
        )
        u_matrix = u_raw.reshape(batch_size * num_frames, self.n_lambda, self.n_lambda)
        identity = torch.eye(
            self.n_lambda,
            device=latent.device,
            dtype=latent.dtype,
        ).expand(batch_size * num_frames, -1, -1)
        m_matrix = torch.bmm(u_matrix, u_matrix.transpose(1, 2)) + self.alpha * identity

        base_next = rearrange(base_next, "b c t h w -> (b t) c h w")
        basis = rearrange(basis, "b n c t h w -> (b t) n c h w")
        q_vector = q_vector.reshape(batch_size * num_frames, self.n_lambda)

        if not is_sequence:
            base_next = base_next[:batch_size]
            basis = basis[:batch_size]
            u_matrix = u_matrix[:batch_size]
            m_matrix = m_matrix[:batch_size]
            q_vector = q_vector[:batch_size]

        return ComplementarityDynamicsOutput(
            base_next=base_next,
            basis=basis,
            u_matrix=u_matrix,
            m_matrix=m_matrix,
            q_vector=q_vector,
        )
