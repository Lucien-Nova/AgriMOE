"""Stage 2B trainer supporting token-mean and sample-balanced language objectives."""

from __future__ import annotations

import logging
from typing import Any

import torch

from .vision_language_trainer import VisionLanguageTrainer

LANGUAGE_OBJECTIVES = ("standard", "sample-balanced")


def objective_aligned_loss(
    output: dict[str, Any],
    *,
    objective: str,
    auxiliary_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the optimization loss and its selected language component."""

    if objective not in LANGUAGE_OBJECTIVES:
        raise ValueError(f"unsupported language objective: {objective}")
    if auxiliary_weight < 0:
        raise ValueError("auxiliary weight must be non-negative")
    if objective == "standard":
        language_loss = output["language_loss"]
    else:
        per_sample = output["per_sample_language_loss"]
        if per_sample.ndim != 1 or not torch.isfinite(per_sample).all():
            raise ValueError("per-sample language losses must be a finite vector")
        language_loss = per_sample.mean()
    total = (
        language_loss
        + auxiliary_weight * output["stage2_loss"]
        + output["moe_loss"]
    )
    return total, language_loss


class ObjectiveAlignedVisionLanguageTrainer(VisionLanguageTrainer):
    """Optimize a pre-registered language objective without changing evaluation metrics."""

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
        auxiliary_weight = float(self.model.bridge.auxiliary_weight)
        for batch_index, batch in enumerate(loader):
            batch = batch.to(self.device)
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
                    parameter
                    for parameter in self.model.parameters()
                    if parameter.requires_grad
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
                "vlm-r3 epoch=%d batch=%d/%d loss=%.6f objective=%s",
                epoch,
                batch_index + 1,
                len(loader),
                total_loss.item(),
                self.language_objective,
            )
        return {name: value / batch_count for name, value in totals.items()}
