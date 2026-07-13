from dataclasses import replace
from typing import Any

import hydra
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from lightning.pytorch.utilities.types import STEP_OUTPUT
from omegaconf import DictConfig

from interactive_world_sim.algorithms.common.metrics import (
    FrechetInceptionDistance,
    FrechetVideoDistance,
    LearnedPerceptualImagePatchSimilarity,
)
from interactive_world_sim.algorithms.latent_dynamics.latent_world_model import (
    LatentWorldModel,
)
from interactive_world_sim.algorithms.latent_dynamics.models.complementarity_latent_dynamics import (
    ComplementarityDynamicsOutput,
)
from interactive_world_sim.algorithms.latent_dynamics.models.nonnegative_qp import (
    accelerated_pgd_nonnegative_qp,
    nonnegative_qp_kkt_residuals,
)
from interactive_world_sim.algorithms.models.cm_decoder import CMDecoder


class ComplementarityWorldModel(LatentWorldModel):
    """Latent world model with a learned complementarity correction."""

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        comp_cfg = cfg.get("complementarity", {})
        self.lcp_epsilon = float(comp_cfg.get("epsilon", 1e-2))
        self.lcp_gamma = float(comp_cfg.get("gamma", cfg.dynamics.alpha))
        self.dynamics_weight = float(comp_cfg.get("dynamics_weight", 1.0))
        self.complementarity_weight = float(
            comp_cfg.get(
                "complementarity_weight",
                comp_cfg.get("violation_weight", 1.0),
            )
        )
        self.qp_max_iter = int(comp_cfg.get("qp_max_iter", 50))
        self.qp_tol = float(comp_cfg.get("qp_tol", 1e-5))
        self.qp_power_iter = int(comp_cfg.get("qp_power_iter", 5))
        self.log_qp_kkt = bool(comp_cfg.get("log_qp_kkt", True))
        self.active_epsilon = float(comp_cfg.get("active_epsilon", 1e-6))
        if self.lcp_epsilon <= 0:
            raise ValueError("complementarity.epsilon must be positive")
        if self.lcp_gamma <= 0:
            raise ValueError("complementarity.gamma must be positive")
        if self.dynamics_weight <= 0:
            raise ValueError("complementarity.dynamics_weight must be positive")
        if self.complementarity_weight <= 0:
            raise ValueError("complementarity.complementarity_weight must be positive")

    def _build_model(self) -> None:
        self.decoder: CMDecoder = CMDecoder(
            self.cfg.x_shape,
            self.cfg.latent_dim,
            self.cfg.diffusion,
            dtype=self.dtype,
        )
        self.dynamics = hydra.utils.instantiate(self.cfg.dynamics)

        latent_ch = self.num_latent_channel
        encoder_module_ls = [nn.Conv2d(self.cfg.x_shape[0], latent_ch, 3, padding=1)]
        for _ in range(self.num_latent_downsample):
            encoder_module_ls.extend(
                [
                    nn.SiLU(),
                    nn.Conv2d(latent_ch, latent_ch, kernel_size=3, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(latent_ch, latent_ch, kernel_size=3, padding=1, stride=2),
                ]
            )
        self.encoder = nn.Sequential(*encoder_module_ls)

        if self.load_ae is not None:
            self._load_encoder_decoder_from_checkpoint(self.load_ae)

        self.validation_fid_model = (
            FrechetInceptionDistance(feature=64) if "fid" in self.metrics else None
        )
        self.validation_lpips_model = (
            LearnedPerceptualImagePatchSimilarity() if "lpips" in self.metrics else None
        )
        self.validation_fvd_model: FrechetVideoDistance = (
            FrechetVideoDistance() if "fvd" in self.metrics else None
        )

    def _load_encoder_decoder_from_checkpoint(self, ckpt_path: str) -> None:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint)
        self._load_prefixed_module_state(self.encoder, state_dict, "encoder.")
        self._load_prefixed_module_state(self.decoder, state_dict, "decoder.")

    @staticmethod
    def _load_prefixed_module_state(
        module: nn.Module,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
    ) -> None:
        module_state = {
            key[len(prefix) :]: value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
        if not module_state:
            raise ValueError(f"No checkpoint entries found for prefix '{prefix}'")
        module.load_state_dict(module_state, strict=True)

    def _detach_dynamics_output(
        self, output: ComplementarityDynamicsOutput
    ) -> ComplementarityDynamicsOutput:
        return replace(
            output,
            base_next=output.base_next.detach(),
            basis=output.basis.detach(),
            u_matrix=output.u_matrix.detach(),
            m_matrix=output.m_matrix.detach(),
            q_vector=output.q_vector.detach(),
        )

    def _apply_correction(
        self,
        base_next: torch.Tensor,
        basis: torch.Tensor,
        lambda_var: torch.Tensor,
    ) -> torch.Tensor:
        correction = torch.einsum("bn,bnchw->bchw", lambda_var, basis)
        return base_next + correction

    def _basis_matrix(self, basis: torch.Tensor) -> torch.Tensor:
        return basis.flatten(2).transpose(1, 2)

    def _build_violation_qp(
        self,
        output: ComplementarityDynamicsOutput,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        basis_matrix = self._basis_matrix(output.basis)
        residual = (output.base_next - target).flatten(1)
        m_matrix = output.m_matrix
        q_vector = output.q_vector
        batch_size, _, n_lambda = basis_matrix.shape
        eye = torch.eye(
            n_lambda,
            device=target.device,
            dtype=target.dtype,
        ).expand(batch_size, -1, -1)

        dyn_scale = 1.0 / float(residual.shape[-1])
        eps_gamma = self.lcp_epsilon * self.lcp_gamma
        gtg = torch.bmm(basis_matrix.transpose(1, 2), basis_matrix) * dyn_scale
        gtr = (
            torch.bmm(basis_matrix.transpose(1, 2), residual.unsqueeze(-1))
            .squeeze(-1)
            .mul(dyn_scale)
        )
        mtm = torch.bmm(m_matrix.transpose(1, 2), m_matrix)
        mtq = torch.bmm(m_matrix.transpose(1, 2), q_vector.unsqueeze(-1)).squeeze(-1)

        hessian = torch.zeros(
            batch_size,
            2 * n_lambda,
            2 * n_lambda,
            device=target.device,
            dtype=target.dtype,
        )
        hessian[:, :n_lambda, :n_lambda] = (
            self.dynamics_weight * gtg
            + self.complementarity_weight * mtm / eps_gamma
        )
        cross = eye / self.lcp_epsilon - m_matrix.transpose(1, 2) / eps_gamma
        hessian[:, :n_lambda, n_lambda:] = self.complementarity_weight * cross
        hessian[:, n_lambda:, :n_lambda] = (
            self.complementarity_weight * cross.transpose(1, 2)
        )
        hessian[:, n_lambda:, n_lambda:] = self.complementarity_weight * eye / eps_gamma

        linear_lambda = (
            self.dynamics_weight * gtr
            + self.complementarity_weight * mtq / eps_gamma
        )
        linear_psi = -self.complementarity_weight * q_vector / eps_gamma
        linear = torch.cat([linear_lambda, linear_psi], dim=-1)
        return hessian, linear

    def _build_lcp_qp(
        self,
        output: ComplementarityDynamicsOutput,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_matrix = output.m_matrix
        q_vector = output.q_vector
        batch_size, n_lambda, _ = m_matrix.shape
        eye = torch.eye(
            n_lambda,
            device=q_vector.device,
            dtype=q_vector.dtype,
        ).expand(batch_size, -1, -1)

        mtm = torch.bmm(m_matrix.transpose(1, 2), m_matrix)
        mtq = torch.bmm(m_matrix.transpose(1, 2), q_vector.unsqueeze(-1)).squeeze(-1)

        hessian = torch.zeros(
            batch_size,
            2 * n_lambda,
            2 * n_lambda,
            device=q_vector.device,
            dtype=q_vector.dtype,
        )
        hessian[:, :n_lambda, :n_lambda] = mtm / self.lcp_gamma
        cross = eye - m_matrix.transpose(1, 2) / self.lcp_gamma
        hessian[:, :n_lambda, n_lambda:] = cross
        hessian[:, n_lambda:, :n_lambda] = cross.transpose(1, 2)
        hessian[:, n_lambda:, n_lambda:] = eye / self.lcp_gamma

        linear_lambda = mtq / self.lcp_gamma
        linear_psi = -q_vector / self.lcp_gamma
        linear = torch.cat([linear_lambda, linear_psi], dim=-1)
        return hessian, linear

    def _solve_qp(
        self,
        hessian: torch.Tensor,
        linear: torch.Tensor,
    ) -> torch.Tensor:
        return accelerated_pgd_nonnegative_qp(
            hessian,
            linear,
            max_iter=self.qp_max_iter,
            tol=self.qp_tol,
            n_power_iter=self.qp_power_iter,
        )

    @torch.no_grad()
    def dynamics_forward(self, z_0: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Roll out deterministic complementarity dynamics."""
        total_frames = action.shape[1]
        hist_frames = z_0.shape[1]
        curr_z = z_0[:, -1]
        preds = []

        for frame_idx in range(hist_frames, total_frames):
            output = self.dynamics(curr_z, action[:, frame_idx])
            hessian, linear = self._build_lcp_qp(output)
            solution = self._solve_qp(hessian, linear)
            lambda_var = solution[:, : output.q_vector.shape[-1]]
            curr_z = self._apply_correction(
                output.base_next,
                output.basis,
                lambda_var,
            )
            preds.append(curr_z)

        if not preds:
            return z_0[:, :0]
        return torch.stack(preds, dim=1)

    def training_step(self, batch: dict, batch_idx: int) -> STEP_OUTPUT:
        if self.training_stage != 2:
            return super().training_step(batch, batch_idx)
        if batch["obs"][self.obs_keys[0]].shape[0] == 0:
            return None

        obs_ls = [self.normalizer[k].normalize(batch["obs"][k]) for k in self.obs_keys]
        obs = torch.cat(obs_ls, dim=2).float()
        action = self.normalizer["action"].normalize(batch["action"]).float()

        if obs.shape[1] < 2:
            raise ValueError("Complementarity dynamics training requires horizon >= 2")

        xs = rearrange(obs, "b t c h w -> (b t) c h w")
        with torch.no_grad():
            z = self.encoder_forward(xs)
        z = rearrange(z, "(b t) c h w -> b t c h w", b=obs.shape[0])

        z_next = z[:, 1:].reshape(-1, *z.shape[2:])
        if getattr(self.dynamics, "supports_sequence", False):
            output = self.dynamics(z[:, :-1], action[:, 1:])
        else:
            z_curr = z[:, :-1].reshape(-1, *z.shape[2:])
            action_curr = action[:, 1:].reshape(-1, action.shape[-1])
            output = self.dynamics(z_curr, action_curr)
        with torch.no_grad():
            detached_output = self._detach_dynamics_output(output)
            hessian, linear = self._build_violation_qp(detached_output, z_next)
            solution = self._solve_qp(hessian, linear)
        n_lambda = output.q_vector.shape[-1]
        lambda_var = solution[:, :n_lambda]
        psi_var = solution[:, n_lambda:]

        pred_next = self._apply_correction(
            output.base_next,
            output.basis,
            lambda_var,
        )
        lcp_residual = (
            torch.bmm(output.m_matrix, lambda_var.unsqueeze(-1)).squeeze(-1)
            + output.q_vector
            - psi_var
        )

        dyn_loss_per = 0.5 * (pred_next - z_next).flatten(1).pow(2).mean(dim=-1)
        comp_dot_per = torch.sum(lambda_var * psi_var, dim=-1) / self.lcp_epsilon
        comp_res_per = (
            0.5
            * lcp_residual.pow(2).sum(dim=-1)
            / (self.lcp_epsilon * self.lcp_gamma)
        )
        dyn_loss = dyn_loss_per.mean()
        comp_loss = (comp_dot_per + comp_res_per).mean()
        loss = self.dynamics_weight * dyn_loss + self.complementarity_weight * comp_loss

        base_dyn_loss = 0.5 * (output.base_next - z_next).flatten(1).pow(2).mean()
        correction = pred_next - output.base_next
        correction_norm = correction.flatten(1).norm(dim=-1).mean()
        target_delta_norm = (z_next - output.base_next).flatten(1).norm(dim=-1).mean()
        lambda_active_frac = (lambda_var.detach() > self.active_epsilon).float().mean()

        output_dict = {
            "loss": loss,
            "dyn_loss": dyn_loss.detach(),
            "comp_loss": comp_loss.detach(),
            "base_dyn_loss": base_dyn_loss.detach(),
            "lambda_mean": lambda_var.detach().mean(),
            "lambda_max": lambda_var.detach().max(),
            "lambda_active_frac": lambda_active_frac,
            "psi_mean": psi_var.detach().mean(),
            "q_mean": output.q_vector.detach().mean(),
            "q_min": output.q_vector.detach().min(),
            "q_max": output.q_vector.detach().max(),
            "correction_norm": correction_norm.detach(),
            "target_delta_norm": target_delta_norm.detach(),
        }
        self.log("training/loss", loss)
        self.log("training/dyn_loss", dyn_loss)
        self.log("training/comp_loss", comp_loss)
        self.log("training/base_dyn_loss", base_dyn_loss)
        self.log("training/lambda_mean", output_dict["lambda_mean"])
        self.log("training/lambda_max", output_dict["lambda_max"])
        self.log("training/lambda_active_frac", output_dict["lambda_active_frac"])
        self.log("training/psi_mean", output_dict["psi_mean"])
        self.log("training/q_mean", output_dict["q_mean"])
        self.log("training/q_min", output_dict["q_min"])
        self.log("training/q_max", output_dict["q_max"])
        self.log("training/correction_norm", output_dict["correction_norm"])
        self.log("training/target_delta_norm", output_dict["target_delta_norm"])

        if self.log_qp_kkt and batch_idx % 100 == 0:
            with torch.no_grad():
                kkt = nonnegative_qp_kkt_residuals(hessian, linear, solution)
                self.log("training/qp_primal_min", kkt["primal_min"].mean())
                self.log("training/qp_dual_min", kkt["dual_min"].mean())
                self.log(
                    "training/qp_complementarity",
                    kkt["complementarity"].mean(),
                )

        return output_dict

    def test_step(self, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        return self.validation_step(*args, **kwargs, namespace="test")  # type: ignore
