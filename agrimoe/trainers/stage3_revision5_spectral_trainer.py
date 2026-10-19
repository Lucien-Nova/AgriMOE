"""Paired spectral-anchor trainer for Stage 3 Revision 5."""

from __future__ import annotations

import logging
import random
from typing import Any

import numpy as np
import torch
from torch import nn

from agrimoe.models.language.qwen_revision5_bridge import (
    QwenRevision5VisionLanguageBridge,
)
from agrimoe.models.moe.qwen_revision5 import QwenRevision5MoEController

from .objective_aligned_vlm_trainer import objective_aligned_loss
from .stage3_objective_aligned_trainer import Stage3ObjectiveAlignedTrainer
from .stage3_revision4_safety_trainer import (
    answer_token_logit_distillation,
    compress_answer_token_distribution,
)


def pure_modality_masks(
    modality_ids: torch.Tensor, visual_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Identify pure RGB, MSI, HSI, and combined spectral samples."""

    if modality_ids.shape != visual_mask.shape or modality_ids.ndim != 2:
        raise ValueError("modality_ids and visual_mask must have shape [B, N]")
    if visual_mask.dtype != torch.bool:
        raise TypeError("visual_mask must use torch.bool")
    sample_modalities = []
    for identifiers, valid in zip(modality_ids, visual_mask):
        observed = identifiers[valid].unique()
        if observed.numel() != 1:
            raise ValueError("R5 paired training requires one pure modality per sample")
        sample_modalities.append(int(observed.item()))
    labels = torch.tensor(sample_modalities, device=modality_ids.device)
    rgb = labels == 0
    msi = labels == 1
    hsi = labels == 2
    return rgb, msi, hsi, msi | hsi


class Stage3Revision5SpectralTrainer(Stage3ObjectiveAlignedTrainer):
    """Train only R5 modality parameters against an in-place frozen R4 parent."""

    def __init__(
        self,
        *args: Any,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        token_distillation_weight: float = 0.5,
        rgb_route_distillation_weight: float = 1.0,
        spectral_anchor_weight: float = 0.25,
        distillation_top_k: int = 32,
        checkpoint_interval_steps: int = 100,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        weights = (
            token_distillation_weight,
            rgb_route_distillation_weight,
            spectral_anchor_weight,
        )
        if min(*weights, distillation_top_k, checkpoint_interval_steps) <= 0:
            raise ValueError("R5 loss weights and checkpoint settings must be positive")
        if not isinstance(self.model, QwenRevision5VisionLanguageBridge):
            raise TypeError("R5 trainer requires QwenRevision5VisionLanguageBridge")
        controller = getattr(self.model, "moe_controller", None)
        if not isinstance(controller, QwenRevision5MoEController):
            raise TypeError("R5 trainer requires QwenRevision5MoEController")
        self.scheduler = scheduler
        self.token_distillation_weight = token_distillation_weight
        self.rgb_route_distillation_weight = rgb_route_distillation_weight
        self.spectral_anchor_weight = spectral_anchor_weight
        self.distillation_top_k = distillation_top_k
        self.checkpoint_interval_steps = checkpoint_interval_steps
        self.global_optimizer_step = 0

    def _disable_frozen_dropout(self) -> None:
        # Frozen stochastic layers would create false parent/student disagreement.
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.eval()

    def _save_resumable(self, epoch: int, next_batch_index: int) -> None:
        trainable = {
            name: tensor.detach().cpu()
            for name, tensor in self.model.state_dict().items()
            if name in self.checkpoint_parameter_names
            or any(
                name.startswith(f"{prefix}.")
                for prefix in self.checkpoint_parameter_names
            )
        }
        payload = {
            "format_version": 1,
            "trainable_model": trainable,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": epoch,
            "next_batch_index": next_batch_index,
            "global_optimizer_step": self.global_optimizer_step,
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "cuda_random_state": torch.cuda.get_rng_state_all(),
        }
        path = self.output_dir / f"resumable_step_{self.global_optimizer_step:06d}.pt"
        torch.save(payload, path)
        torch.save(payload, self.output_dir / "resumable_latest.pt")

    def _train_epoch(self, loader: Any, epoch: int) -> dict[str, float]:
        self.model.train()
        self._disable_frozen_dropout()
        if hasattr(loader.batch_sampler, "set_epoch"):
            loader.batch_sampler.set_epoch(epoch)
        self.optimizer.zero_grad(set_to_none=True)
        totals = {
            "loss": 0.0,
            "answer_ce": 0.0,
            "token_logit_kd": 0.0,
            "rgb_route_kl": 0.0,
            "spectral_anchor": 0.0,
            "rgb_anchor_probability": 0.0,
            "msi_anchor_probability": 0.0,
            "hsi_anchor_probability": 0.0,
            "stage2_loss": 0.0,
            "moe_loss": 0.0,
        }
        modality_counts = {"msi": 0, "hsi": 0}
        batch_count = 0
        controller = self.model.moe_controller
        auxiliary_weight = float(self.model.auxiliary_weight)
        for batch_index, batch in enumerate(loader):
            batch = batch.to(self.device)
            rgb_mask, msi_mask, hsi_mask, spectral_mask = pure_modality_masks(
                batch.stage2.modality_ids, batch.stage2.visual_mask
            )
            if int(rgb_mask.sum()) != 2 or int(spectral_mask.sum()) != 1:
                raise ValueError("every R5 batch must contain two RGB and one spectral sample")
            controller.set_training_progress(1.0)
            with controller.parent_routing(), torch.no_grad(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.config.amp and self.device.type == "cuda",
            ):
                teacher_output = self.model.forward_with_answer_logits(batch)
            teacher_targets = compress_answer_token_distribution(
                teacher_output["answer_logits"],
                teacher_output["answer_labels"],
                top_k=self.distillation_top_k,
            )
            controller.capture_teacher_routes()
            del teacher_output

            try:
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.config.amp and self.device.type == "cuda",
                ):
                    output = self.model.forward_with_answer_logits(batch)
                    base_loss, answer_ce = objective_aligned_loss(
                        output,
                        objective=self.language_objective,
                        auxiliary_weight=auxiliary_weight,
                    )
                    token_kd, _, _ = answer_token_logit_distillation(
                        output["answer_logits"],
                        output["answer_labels"],
                        teacher_targets,
                    )
                    rgb_route_kl = controller.rgb_route_distillation_loss(rgb_mask)
                    spectral_anchor = controller.spectral_anchor_loss(spectral_mask)
                    total_loss = (
                        base_loss
                        + self.token_distillation_weight * token_kd
                        + self.rgb_route_distillation_weight * rgb_route_kl
                        + self.spectral_anchor_weight * spectral_anchor
                    )
                    scaled_loss = total_loss / self.config.accumulation_steps
            finally:
                controller.clear_teacher_routes()

            self.scaler.scale(scaled_loss).backward()
            should_step = (batch_index + 1) % self.config.accumulation_steps == 0 or (
                batch_index + 1 == len(loader)
            )
            if should_step:
                self.scaler.unscale_(self.optimizer)
                trainable = [
                    parameter
                    for parameter in self.model.parameters()
                    if parameter.requires_grad
                ]
                torch.nn.utils.clip_grad_norm_(trainable, self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.global_optimizer_step += 1
                if self.global_optimizer_step % self.checkpoint_interval_steps == 0:
                    self._save_resumable(epoch, batch_index + 1)

            rgb_probability = controller.mean_anchor_probability(rgb_mask)
            values = {
                "loss": total_loss,
                "answer_ce": answer_ce,
                "token_logit_kd": token_kd,
                "rgb_route_kl": rgb_route_kl,
                "spectral_anchor": spectral_anchor,
                "rgb_anchor_probability": rgb_probability,
                "stage2_loss": output["stage2_loss"],
                "moe_loss": output["moe_loss"],
            }
            if msi_mask.any():
                values["msi_anchor_probability"] = controller.mean_anchor_probability(
                    msi_mask
                )
                modality_counts["msi"] += 1
            if hsi_mask.any():
                values["hsi_anchor_probability"] = controller.mean_anchor_probability(
                    hsi_mask
                )
                modality_counts["hsi"] += 1
            for name, value in values.items():
                totals[name] += float(value.detach().item())
            batch_count += 1
            logging.info(
                "stage3-r5 epoch=%d batch=%d/%d loss=%.6f anchor=%.6f rgb_kl=%.6f",
                epoch,
                batch_index + 1,
                len(loader),
                total_loss.item(),
                spectral_anchor.item(),
                rgb_route_kl.item(),
            )
            del output, teacher_targets
        metrics = {
            name: value / batch_count
            for name, value in totals.items()
            if name not in {"msi_anchor_probability", "hsi_anchor_probability"}
        }
        for modality in ("msi", "hsi"):
            count = modality_counts[modality]
            if count == 0:
                raise ValueError(f"R5 epoch contains no {modality.upper()} batch")
            metrics[f"{modality}_anchor_probability"] = (
                totals[f"{modality}_anchor_probability"] / count
            )
        return metrics


__all__ = ["Stage3Revision5SpectralTrainer", "pure_modality_masks"]
