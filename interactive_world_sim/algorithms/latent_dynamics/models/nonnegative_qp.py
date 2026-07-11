import math
from typing import Optional

import torch


def project_nonnegative(x: torch.Tensor) -> torch.Tensor:
    """Project onto the nonnegative orthant."""
    return torch.clamp(x, min=0.0)


def estimate_lipschitz(
    hessian: torch.Tensor,
    n_power_iter: int = 5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Estimate the largest eigenvalue of a batched symmetric Hessian."""
    batch_size, dim, _ = hessian.shape
    v = torch.randn(
        batch_size,
        dim,
        1,
        device=hessian.device,
        dtype=hessian.dtype,
    )
    for _ in range(n_power_iter):
        v = torch.bmm(hessian, v)
        v = v / torch.clamp(torch.norm(v, dim=1, keepdim=True), min=eps)

    hv = torch.bmm(hessian, v)
    rayleigh = torch.bmm(v.transpose(1, 2), hv).squeeze(-1)
    return torch.clamp(rayleigh, min=eps)


def accelerated_pgd_nonnegative_qp(
    hessian: torch.Tensor,
    linear: torch.Tensor,
    max_iter: int = 100,
    tol: float = 1e-5,
    n_power_iter: int = 5,
    init: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Solve a batched nonnegative QP with Nesterov projected gradient descent.

    The problem is

        min_x 0.5 x^T H x + c^T x
        s.t.  x >= 0.

    Args:
        hessian: Batched Hessian, shape ``(B, N, N)`` or ``(N, N)``.
        linear: Batched linear term, shape ``(B, N)`` or ``(N,)``.
        max_iter: Number of PGD iterations.
        tol: Early-stopping tolerance on the primal iterate difference.
        n_power_iter: Power iterations for the step-size estimate.
        init: Optional initial iterate with the same shape as ``linear``.

    Returns:
        The nonnegative solution estimate with the same batch convention as ``linear``.
    """
    is_batched = linear.dim() == 2
    if not is_batched:
        hessian = hessian.unsqueeze(0)
        linear = linear.unsqueeze(0)
        if init is not None:
            init = init.unsqueeze(0)

    hessian = 0.5 * (hessian + hessian.transpose(-1, -2))
    batch_size, dim = linear.shape
    if init is None:
        x = torch.zeros(batch_size, dim, device=linear.device, dtype=linear.dtype)
    else:
        x = project_nonnegative(init)
    y = x.clone()
    momentum = 1.0

    lipschitz = estimate_lipschitz(hessian, n_power_iter=n_power_iter)
    step_size = 1.0 / lipschitz

    for _ in range(max_iter):
        x_old = x
        grad = torch.bmm(hessian, y.unsqueeze(-1)).squeeze(-1) + linear
        x = project_nonnegative(y - step_size * grad)

        if tol > 0:
            residual = torch.norm(x - x_old, dim=-1)
            if torch.max(residual) < tol:
                break

        next_momentum = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * momentum * momentum))
        y = x + ((momentum - 1.0) / next_momentum) * (x - x_old)
        momentum = next_momentum

    return x if is_batched else x.squeeze(0)


def nonnegative_qp_kkt_residuals(
    hessian: torch.Tensor,
    linear: torch.Tensor,
    solution: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return simple KKT residuals for a nonnegative QP solution."""
    is_batched = linear.dim() == 2
    if not is_batched:
        hessian = hessian.unsqueeze(0)
        linear = linear.unsqueeze(0)
        solution = solution.unsqueeze(0)

    hessian = 0.5 * (hessian + hessian.transpose(-1, -2))
    grad = torch.bmm(hessian, solution.unsqueeze(-1)).squeeze(-1) + linear
    return {
        "primal_min": solution.min(dim=-1).values,
        "dual_min": grad.min(dim=-1).values,
        "complementarity": torch.abs(torch.sum(solution * grad, dim=-1)),
    }
