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
        self.base_complementarity_weight = float(
            comp_cfg.get(
                "complementarity_weight",
                comp_cfg.get("violation_weight", 1.0),
            )
        )
        self.complementarity_weight = self.base_complementarity_weight
        self.final_complementarity_weight = float(
            comp_cfg.get(
                "final_complementarity_weight",
                self.base_complementarity_weight,
            )
        )
        self.complementarity_warmup_steps = int(
            comp_cfg.get("complementarity_warmup_steps", 0)
        )
        self.complementarity_ramp_steps = int(
            comp_cfg.get("complementarity_ramp_steps", 0)
        )
        self.qp_max_iter = int(comp_cfg.get("qp_max_iter", 50))
        self.qp_tol = float(comp_cfg.get("qp_tol", 1e-5))
        self.qp_power_iter = int(comp_cfg.get("qp_power_iter", 5))
        self.log_qp_kkt = bool(comp_cfg.get("log_qp_kkt", True))
        self.active_epsilon = float(comp_cfg.get("active_epsilon", 1e-6))
        self.q_activity_weight = float(comp_cfg.get("q_activity_weight", 0.0))
        self.q_activity_margin = float(comp_cfg.get("q_activity_margin", 0.0))
        if self.lcp_epsilon <= 0:
            raise ValueError("complementarity.epsilon must be positive")
        if self.lcp_gamma <= 0:
            raise ValueError("complementarity.gamma must be positive")
        if self.dynamics_weight <= 0:
            raise ValueError("complementarity.dynamics_weight must be positive")
        if self.complementarity_weight <= 0:
            raise ValueError("complementarity.complementarity_weight must be positive")
        if self.final_complementarity_weight <= 0:
            raise ValueError(
                "complementarity.final_complementarity_weight must be positive"
            )
        if self.complementarity_warmup_steps < 0:
            raise ValueError(
                "complementarity.complementarity_warmup_steps must be non-negative"
            )
        if self.complementarity_ramp_steps < 0:
            raise ValueError(
                "complementarity.complementarity_ramp_steps must be non-negative"
            )
        if self.q_activity_weight < 0:
            raise ValueError("complementarity.q_activity_weight must be non-negative")
        if self.q_activity_margin < 0:
            raise ValueError("complementarity.q_activity_margin must be non-negative")

    def _effective_complementarity_weight(self) -> float:
        if self.complementarity_ramp_steps == 0:
            return self.final_complementarity_weight
        step = int(getattr(self, "global_step", 0))
        if step <= self.complementarity_warmup_steps:
            return self.base_complementarity_weight
        ramp_step = min(
            step - self.complementarity_warmup_steps,
            self.complementarity_ramp_steps,
        )
        ramp_frac = ramp_step / float(self.complementarity_ramp_steps)
        return (
            self.base_complementarity_weight
            + ramp_frac
            * (self.final_complementarity_weight - self.base_complementarity_weight)
        )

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
        complementarity_weight = self._effective_complementarity_weight()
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
            + complementarity_weight * mtm / eps_gamma
        )
        cross = eye / self.lcp_epsilon - m_matrix.transpose(1, 2) / eps_gamma
        hessian[:, :n_lambda, n_lambda:] = complementarity_weight * cross
        hessian[:, n_lambda:, :n_lambda] = (
            complementarity_weight * cross.transpose(1, 2)
        )
        hessian[:, n_lambda:, n_lambda:] = complementarity_weight * eye / eps_gamma

        linear_lambda = (
            self.dynamics_weight * gtr
            + complementarity_weight * mtq / eps_gamma
        )
        linear_psi = -complementarity_weight * q_vector / eps_gamma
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

        output_dict = self._compute_violation_loss(batch)
        self._log_violation_loss(output_dict, "training")

        if self.log_qp_kkt and batch_idx % 100 == 0:
            kkt = output_dict["kkt"]
            self.log("training/qp_primal_min", kkt["primal_min"].mean())
            self.log("training/qp_dual_min", kkt["dual_min"].mean())
            self.log(
                "training/qp_complementarity",
                kkt["complementarity"].mean(),
            )

        return {
            "loss": output_dict["loss"],
            "dyn_loss": output_dict["dyn_loss"].detach(),
            "comp_loss": output_dict["comp_loss"].detach(),
            "base_dyn_loss": output_dict["base_dyn_loss"].detach(),
            "lambda_mean": output_dict["lambda_mean"],
            "lambda_max": output_dict["lambda_max"],
            "lambda_active_frac": output_dict["lambda_active_frac"],
            "psi_mean": output_dict["psi_mean"],
            "q_mean": output_dict["q_mean"],
            "q_min": output_dict["q_min"],
            "q_max": output_dict["q_max"],
            "correction_norm": output_dict["correction_norm"],
            "target_delta_norm": output_dict["target_delta_norm"],
        }

    def _compute_violation_loss(self, batch: dict) -> dict[str, Any]:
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
            z_curr = z[:, :-1].reshape(-1, *z.shape[2:])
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
        complementarity_weight = self._effective_complementarity_weight()
        q_activity_loss = F.relu(output.q_vector + self.q_activity_margin).pow(2).mean()
        loss = (
            self.dynamics_weight * dyn_loss
            + complementarity_weight * comp_loss
            + self.q_activity_weight * q_activity_loss
        )

        base_dyn_loss = 0.5 * (output.base_next - z_next).flatten(1).pow(2).mean()
        correction = pred_next - output.base_next
        base_delta = output.base_next - z_curr
        pred_delta = pred_next - z_curr
        target_delta = z_next - z_curr
        correction_norm = correction.flatten(1).norm(dim=-1).mean()
        base_delta_norm = base_delta.flatten(1).norm(dim=-1).mean()
        pred_delta_norm = pred_delta.flatten(1).norm(dim=-1).mean()
        target_delta_norm = target_delta.flatten(1).norm(dim=-1).mean()
        target_residual_norm = (z_next - output.base_next).flatten(1).norm(dim=-1).mean()
        correction_to_base_delta = correction_norm / base_delta_norm.clamp_min(1e-8)
        correction_to_target_delta = correction_norm / target_delta_norm.clamp_min(1e-8)
        pred_to_target_delta = pred_delta_norm / target_delta_norm.clamp_min(1e-8)
        lambda_active_frac = (lambda_var.detach() > self.active_epsilon).float().mean()

        with torch.no_grad():
            kkt = nonnegative_qp_kkt_residuals(hessian, linear, solution)

        return {
            "loss": loss,
            "dyn_loss": dyn_loss,
            "comp_loss": comp_loss,
            "q_activity_loss": q_activity_loss.detach(),
            "base_dyn_loss": base_dyn_loss,
            "lambda_mean": lambda_var.detach().mean(),
            "lambda_max": lambda_var.detach().max(),
            "lambda_active_frac": lambda_active_frac,
            "psi_mean": psi_var.detach().mean(),
            "q_mean": output.q_vector.detach().mean(),
            "q_min": output.q_vector.detach().min(),
            "q_max": output.q_vector.detach().max(),
            "correction_norm": correction_norm.detach(),
            "base_delta_norm": base_delta_norm.detach(),
            "pred_delta_norm": pred_delta_norm.detach(),
            "target_delta_norm": target_delta_norm.detach(),
            "target_residual_norm": target_residual_norm.detach(),
            "correction_to_base_delta": correction_to_base_delta.detach(),
            "correction_to_target_delta": correction_to_target_delta.detach(),
            "pred_to_target_delta": pred_to_target_delta.detach(),
            "effective_complementarity_weight": torch.as_tensor(
                complementarity_weight,
                device=z_next.device,
                dtype=z_next.dtype,
            ),
            "kkt": kkt,
        }

    def _log_violation_loss(self, output_dict: dict[str, Any], namespace: str) -> None:
        self.log(f"{namespace}/loss", output_dict["loss"])
        self.log(f"{namespace}/dyn_loss", output_dict["dyn_loss"])
        self.log(f"{namespace}/comp_loss", output_dict["comp_loss"])
        self.log(f"{namespace}/q_activity_loss", output_dict["q_activity_loss"])
        self.log(f"{namespace}/base_dyn_loss", output_dict["base_dyn_loss"])
        self.log(f"{namespace}/lambda_mean", output_dict["lambda_mean"])
        self.log(f"{namespace}/lambda_max", output_dict["lambda_max"])
        self.log(f"{namespace}/lambda_active_frac", output_dict["lambda_active_frac"])
        self.log(f"{namespace}/psi_mean", output_dict["psi_mean"])
        self.log(f"{namespace}/q_mean", output_dict["q_mean"])
        self.log(f"{namespace}/q_min", output_dict["q_min"])
        self.log(f"{namespace}/q_max", output_dict["q_max"])
        self.log(f"{namespace}/correction_norm", output_dict["correction_norm"])
        self.log(f"{namespace}/base_delta_norm", output_dict["base_delta_norm"])
        self.log(f"{namespace}/pred_delta_norm", output_dict["pred_delta_norm"])
        self.log(f"{namespace}/target_delta_norm", output_dict["target_delta_norm"])
        self.log(f"{namespace}/target_residual_norm", output_dict["target_residual_norm"])
        self.log(
            f"{namespace}/correction_to_base_delta",
            output_dict["correction_to_base_delta"],
        )
        self.log(
            f"{namespace}/correction_to_target_delta",
            output_dict["correction_to_target_delta"],
        )
        self.log(f"{namespace}/pred_to_target_delta", output_dict["pred_to_target_delta"])
        self.log(
            f"{namespace}/effective_complementarity_weight",
            output_dict["effective_complementarity_weight"],
        )

    def validation_step(
        self, batch: dict, batch_idx: int, namespace: str = "validation"
    ) -> STEP_OUTPUT:
        if self.training_stage == 2 and batch["obs"][self.obs_keys[0]].shape[0] > 0:
            with torch.no_grad():
                output_dict = self._compute_violation_loss(batch)
                self._log_violation_loss(
                    output_dict,
                    f"{namespace}/teacher_forced",
                )
                kkt = output_dict["kkt"]
                self.log(
                    f"{namespace}/teacher_forced_qp_primal_min",
                    kkt["primal_min"].mean(),
                )
                self.log(
                    f"{namespace}/teacher_forced_qp_dual_min",
                    kkt["dual_min"].mean(),
                )
                self.log(
                    f"{namespace}/teacher_forced_qp_complementarity",
                    kkt["complementarity"].mean(),
                )

        return super().validation_step(batch, batch_idx, namespace)

    def test_step(self, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        return self.validation_step(*args, **kwargs, namespace="test")  # type: ignore
