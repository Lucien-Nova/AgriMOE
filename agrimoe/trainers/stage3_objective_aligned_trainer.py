"""Objective-aligned Stage 3 trainer with Semantic-MoE schedule support."""

from __future__ import annotations

import logging
from typing import Any

import torch

from .objective_aligned_vlm_trainer import LANGUAGE_OBJECTIVES, objective_aligned_loss
from .vision_language_trainer import VisionLanguageTrainer


class Stage3ObjectiveAlignedTrainer(VisionLanguageTrainer):
    """Preserve the accepted sample-balanced objective while training Stage 3 variants."""

    def __init__(self, *args: Any, language_objective: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if language_objective not in LANGUAGE_OBJECTIVES:
            raise ValueError(f"unsupported language objective: {language_objective}")
        self.language_objective = language_objective

    def _train_epoch(self, loader: Any, epoch: int) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        totals = {
            "loss": 0.0,
            "objective_language_loss": 0.0,
            "token_mean_language_loss": 0.0,
            "stage2_loss": 0.0,
            "moe_loss": 0.0,
        }
        batch_count = 0
        auxiliary_weight = float(self.model.auxiliary_weight)
        for batch_index, batch in enumerate(loader):
            batch = batch.to(self.device)
            controller = getattr(self.model, "moe_controller", None)
            if controller is not None:
                total_steps = self.config.epochs * len(loader)
                current_step = epoch * len(loader) + batch_index
                controller.set_training_progress(current_step / max(total_steps - 1, 1))
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.config.amp and self.device.type == "cuda",
            ):
                output = self.model(batch)
                total_loss, objective_language_loss = objective_aligned_loss(
                    output,
                    objective=self.language_objective,
                    auxiliary_weight=auxiliary_weight,
                )
                scaled_loss = total_loss / self.config.accumulation_steps
            self.scaler.scale(scaled_loss).backward()
            should_step = (batch_index + 1) % self.config.accumulation_steps == 0 or (
                batch_index + 1 == len(loader)
            )
            if should_step:
                self.scaler.unscale_(self.optimizer)
                trainable = [
                    parameter for parameter in self.model.parameters() if parameter.requires_grad
                ]
                torch.nn.utils.clip_grad_norm_(trainable, self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            values = {
                "loss": total_loss,
                "objective_language_loss": objective_language_loss,
                "token_mean_language_loss": output["language_loss"],
                "stage2_loss": output["stage2_loss"],
                "moe_loss": output["moe_loss"],
            }
            for name, value in values.items():
                totals[name] += float(value.detach().item())
            batch_count += 1
            logging.info(
                "stage3 epoch=%d batch=%d/%d loss=%.6f objective=%s",
                epoch,
                batch_index + 1,
                len(loader),
                total_loss.item(),
                self.language_objective,
            )
        return {name: value / batch_count for name, value in totals.items()}
