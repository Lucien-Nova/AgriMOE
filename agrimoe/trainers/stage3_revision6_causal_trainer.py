"""Two-phase causal expert-binding trainer for Stage 3 Revision 6."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from agrimoe.models.language.qwen_revision5_bridge import (
    QwenRevision5VisionLanguageBridge,
)
from agrimoe.models.moe.qwen_revision5 import QwenRevision5MoEController

from .stage3_objective_aligned_trainer import Stage3ObjectiveAlignedTrainer
from .stage3_revision4_safety_trainer import (
    answer_token_logit_distillation,
    compress_answer_token_distribution,
)
from .stage3_revision5_spectral_trainer import pure_modality_masks


def causal_expert_losses(
    baseline_loss: torch.Tensor,
    zero_expert_loss: torch.Tensor,
    rgb_mask: torch.Tensor,
    spectral_mask: torch.Tensor,
    *,
    causal_margin: float,
    specificity_margin: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return causal and specificity hinges without allowing RGB degradation shortcuts."""

    if baseline_loss.ndim != 1 or zero_expert_loss.shape != baseline_loss.shape:
        raise ValueError("counterfactual losses must be equal per-sample vectors")
    if rgb_mask.shape != baseline_loss.shape or spectral_mask.shape != baseline_loss.shape:
        raise ValueError("counterfactual masks must match the loss vector")
    if not rgb_mask.any() or not spectral_mask.any():
        raise ValueError("counterfactual batch requires RGB and spectral samples")
    spectral_effect = (
        zero_expert_loss[spectral_mask].detach() - baseline_loss[spectral_mask]
    ).mean()
    # Detaching the full RGB effect prevents the optimizer from satisfying specificity by
    # deliberately increasing baseline RGB loss.
    rgb_effect = (
        zero_expert_loss[rgb_mask].detach() - baseline_loss[rgb_mask].detach()
    ).mean()
    causal = torch.relu(baseline_loss.new_tensor(causal_margin) - spectral_effect)
    specificity = torch.relu(
        baseline_loss.new_tensor(specificity_margin)
        - (spectral_effect - rgb_effect)
    )
    return causal, specificity, spectral_effect, rgb_effect


class Stage3Revision6CausalTrainer(Stage3ObjectiveAlignedTrainer):
    """Bind E3 function first, then calibrate only its modality-conditioned Router."""

    def __init__(
        self,
        *args: Any,
        phase_a_epochs: int,
        phase_b_epochs: int,
        phase_a_learning_rate: float,
        phase_b_learning_rate: float,
        weight_decay: float,
        warmup_ratio: float,
        distillation_top_k: int,
        rgb_token_distillation_weight: float,
        rgb_route_distillation_weight: float,
        causal_margin: float,
        causal_margin_weight: float,
        specificity_margin: float,
        specificity_margin_weight: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not isinstance(self.model, QwenRevision5VisionLanguageBridge):
            raise TypeError("R6 trainer requires the corrected R5 language bridge")
        controller = self.model.moe_controller
        if not isinstance(controller, QwenRevision5MoEController):
            raise TypeError("R6 trainer requires the R5 modality-aware controller")
        positive = (
            phase_a_epochs,
            phase_b_epochs,
            phase_a_learning_rate,
            phase_b_learning_rate,
            weight_decay,
            warmup_ratio,
            distillation_top_k,
            rgb_token_distillation_weight,
            rgb_route_distillation_weight,
            causal_margin,
            causal_margin_weight,
            specificity_margin,
            specificity_margin_weight,
        )
        if min(positive) <= 0 or warmup_ratio >= 1:
            raise ValueError("R6 epochs, margins, weights, and rates must be positive")
        self.phase_epochs = {"expert_binding": phase_a_epochs, "router_calibration": phase_b_epochs}
        self.phase_learning_rates = {
            "expert_binding": phase_a_learning_rate,
            "router_calibration": phase_b_learning_rate,
        }
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.distillation_top_k = distillation_top_k
        self.rgb_token_distillation_weight = rgb_token_distillation_weight
        self.rgb_route_distillation_weight = rgb_route_distillation_weight
        self.causal_margin = causal_margin
        self.causal_margin_weight = causal_margin_weight
        self.specificity_margin = specificity_margin
        self.specificity_margin_weight = specificity_margin_weight
        self.phase_gradient_verified = {"expert_binding": False, "router_calibration": False}

    def _disable_frozen_dropout(self) -> None:
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.eval()

    def _configure_phase(self, phase: str, loader_length: int) -> None:
        controller = self.model.moe_controller
        if phase == "expert_binding":
            controller.configure_revision6_expert_binding()
        elif phase == "router_calibration":
            controller.configure_revision6_router_calibration()
        else:
            raise ValueError(f"unknown R6 phase: {phase}")
        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if not trainable:
            raise RuntimeError(f"R6 phase {phase} has no trainable parameters")
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=self.phase_learning_rates[phase],
            weight_decay=self.weight_decay,
        )
        total_steps = math.ceil(loader_length / self.config.accumulation_steps) * self.phase_epochs[phase]
        warmup_steps = max(1, math.ceil(total_steps * self.warmup_ratio))

        def factor(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, factor)

    def fit_two_phase(self, train_loader: Any) -> list[dict[str, Any]]:
        """Run the fixed 3+2 schedule without touching Development data."""

        history = []
        global_epoch = 0
        for phase in ("expert_binding", "router_calibration"):
            self._configure_phase(phase, len(train_loader))
            for local_epoch in range(self.phase_epochs[phase]):
                train_metrics = self._train_phase_epoch(
                    train_loader, global_epoch, phase
                )
                record = {
                    "epoch": global_epoch,
                    "phase": phase,
                    "phase_epoch": local_epoch,
                    "train": train_metrics,
                    "val": {"deferred_until_all_seeds_complete": True},
                }
                history.append(record)
                with (self.output_dir / "history.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                self.save_trainable_checkpoint(global_epoch + 1)
                global_epoch += 1
        return history

    def _train_phase_epoch(
        self, loader: Any, global_epoch: int, phase: str
    ) -> dict[str, float]:
        self.model.train()
        self._disable_frozen_dropout()
        if hasattr(loader.batch_sampler, "set_epoch"):
            loader.batch_sampler.set_epoch(global_epoch)
        self.optimizer.zero_grad(set_to_none=True)
        totals = {
            "loss": 0.0,
            "answer_ce": 0.0,
            "rgb_token_kd": 0.0,
            "rgb_route_kl": 0.0,
            "causal_margin_loss": 0.0,
            "specificity_margin_loss": 0.0,
            "spectral_e3_effect": 0.0,
            "rgb_e3_effect": 0.0,
            "stage2_loss": 0.0,
            "moe_loss": 0.0,
        }
        controller = self.model.moe_controller
        batch_count = 0
        for batch_index, batch in enumerate(loader):
            batch = batch.to(self.device)
            rgb_mask, _, _, spectral_mask = pure_modality_masks(
                batch.stage2.modality_ids, batch.stage2.visual_mask
            )
            if int(rgb_mask.sum()) != 2 or int(spectral_mask.sum()) != 1:
                raise ValueError("every R6 batch must contain two RGB and one spectral sample")
            controller.set_training_progress(1.0)
            with controller.revision5_parent_parameters(), torch.no_grad(), torch.autocast(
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

            with controller.zero_specialist_routes({3}), torch.no_grad(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.config.amp and self.device.type == "cuda",
            ):
                zero_output = self.model.forward_with_answer_logits(batch)
                zero_per_sample = zero_output["per_sample_language_loss"].detach()
            del zero_output

            try:
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.config.amp and self.device.type == "cuda",
                ):
                    output = self.model.forward_with_answer_logits(batch)
                    per_sample = output["per_sample_language_loss"]
                    answer_ce = per_sample.mean()
                    _, per_sample_kd, _ = answer_token_logit_distillation(
                        output["answer_logits"], output["answer_labels"], teacher_targets
                    )
                    rgb_token_kd = per_sample_kd[rgb_mask].mean()
                    causal, specificity, spectral_effect, rgb_effect = causal_expert_losses(
                        per_sample,
                        zero_per_sample,
                        rgb_mask,
                        spectral_mask,
                        causal_margin=self.causal_margin,
                        specificity_margin=self.specificity_margin,
                    )
                    if phase == "router_calibration":
                        rgb_route_kl = controller.rgb_route_distillation_loss(rgb_mask)
                        base_loss = (
                            answer_ce
                            + float(self.model.auxiliary_weight) * output["stage2_loss"]
                            + output["moe_loss"]
                        )
                    else:
                        rgb_route_kl = answer_ce * 0.0
                        base_loss = answer_ce
                    total_loss = (
                        base_loss
                        + self.rgb_token_distillation_weight * rgb_token_kd
                        + self.rgb_route_distillation_weight * rgb_route_kl
                        + self.causal_margin_weight * causal
                        + self.specificity_margin_weight * specificity
                    )
                    scaled_loss = total_loss / self.config.accumulation_steps
            finally:
                controller.clear_teacher_routes()

            self.scaler.scale(scaled_loss).backward()
            trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
            finite_gradients = [
                parameter.grad
                for parameter in trainable
                if parameter.grad is not None and torch.isfinite(parameter.grad).all()
            ]
            if finite_gradients and any(float(gradient.abs().sum()) > 0 for gradient in finite_gradients):
                self.phase_gradient_verified[phase] = True
            should_step = (batch_index + 1) % self.config.accumulation_steps == 0 or (
                batch_index + 1 == len(loader)
            )
            if should_step:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()

            values = {
                "loss": total_loss,
                "answer_ce": answer_ce,
                "rgb_token_kd": rgb_token_kd,
                "rgb_route_kl": rgb_route_kl,
                "causal_margin_loss": causal,
                "specificity_margin_loss": specificity,
                "spectral_e3_effect": spectral_effect,
                "rgb_e3_effect": rgb_effect,
                "stage2_loss": output["stage2_loss"],
                "moe_loss": output["moe_loss"],
            }
            for name, value in values.items():
                totals[name] += float(value.detach().item())
            batch_count += 1
            logging.info(
                "stage3-r6 phase=%s epoch=%d batch=%d/%d loss=%.6f effect=%.6f",
                phase,
                global_epoch,
                batch_index + 1,
                len(loader),
                total_loss.item(),
                spectral_effect.item(),
            )
            del output, teacher_targets
        return {name: value / batch_count for name, value in totals.items()}


__all__ = ["Stage3Revision6CausalTrainer", "causal_expert_losses"]
