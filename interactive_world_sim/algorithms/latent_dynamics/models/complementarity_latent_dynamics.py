from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass
class ComplementarityDynamicsOutput:
    base_next: torch.Tensor
    basis: torch.Tensor
    u_matrix: torch.Tensor
    m_matrix: torch.Tensor
    q_vector: torch.Tensor


class ComplementarityLatentDynamics(nn.Module):
    """Action-conditioned latent dynamics with a low-dimensional LCP correction."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        n_lambda: int = 16,
        hidden_dim: int = 64,
        alpha: float = 1e-2,
        basis_scale: float = 0.1,
        q_init_bias: float = 0.0,
        predict_delta: bool = True,
        dtype: torch.dtype = torch.float32,
        **_: Any,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.n_lambda = n_lambda
        self.alpha = alpha
        self.basis_scale = basis_scale
        self.q_init_bias = q_init_bias
        self.predict_delta = predict_delta

        in_channels = latent_dim + action_dim
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, dtype=dtype),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, dtype=dtype),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, dtype=dtype),
            nn.SiLU(),
        )
        self.base_head = nn.Conv2d(
            hidden_dim, latent_dim, kernel_size=3, padding=1, dtype=dtype
        )
        self.basis_head = nn.Conv2d(
            hidden_dim,
            n_lambda * latent_dim,
            kernel_size=3,
            padding=1,
            dtype=dtype,
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, dtype=dtype),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_lambda * n_lambda + n_lambda, dtype=dtype),
        )

        nn.init.zeros_(self.base_head.weight)
        nn.init.zeros_(self.base_head.bias)
        nn.init.normal_(self.basis_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.basis_head.bias)
        nn.init.zeros_(self.global_head[-1].weight)
        nn.init.zeros_(self.global_head[-1].bias)
        with torch.no_grad():
            self.global_head[-1].bias[-n_lambda:].fill_(q_init_bias)

    def forward(
        self,
        latent: torch.Tensor,
        action: torch.Tensor,
    ) -> ComplementarityDynamicsOutput:
        """Compute complementarity dynamics parameters.

        Args:
            latent: Current latent image, shape ``(B, C, H, W)``.
            action: Normalized action, shape ``(B, A)``.

        Returns:
            A dataclass containing ``f(z)``, ``G(z)``, ``U(z)``, ``M(z)``, and ``q(z)``.
        """
        batch_size, _, height, width = latent.shape
        action_img = action[:, :, None, None].expand(-1, -1, height, width)
        features = self.trunk(torch.cat([latent, action_img], dim=1))

        delta = self.base_head(features)
        base_next = latent + delta if self.predict_delta else delta

        basis = self.basis_head(features)
        basis = basis.reshape(
            batch_size,
            self.n_lambda,
            self.latent_dim,
            height,
            width,
        )
        basis = self.basis_scale * basis

        global_features = self.global_pool(features).flatten(1)
        global_out = self.global_head(global_features)
        u_raw, q_vector = torch.split(
            global_out,
            [self.n_lambda * self.n_lambda, self.n_lambda],
            dim=-1,
        )
        u_matrix = u_raw.reshape(batch_size, self.n_lambda, self.n_lambda)
        identity = torch.eye(
            self.n_lambda,
            device=latent.device,
            dtype=latent.dtype,
        ).expand(batch_size, -1, -1)
        m_matrix = torch.bmm(u_matrix, u_matrix.transpose(1, 2)) + self.alpha * identity

        return ComplementarityDynamicsOutput(
            base_next=base_next,
            basis=basis,
            u_matrix=u_matrix,
            m_matrix=m_matrix,
            q_vector=q_vector,
        )
