"""Vision-language trainer with deterministic low-frequency spectral replay."""

from __future__ import annotations

import logging
from typing import Any

import torch

from .vision_language_trainer import VisionLanguageTrainer


class RetentionVisionLanguageTrainer(VisionLanguageTrainer):
    """Inject frozen-teacher MSI/HSI retention without sending replay through Qwen."""

    def __init__(
        self,
        *args: Any,
        retention_loader: Any | None,
        retention_interval: int,
        retention_weight: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if retention_interval <= 0 or retention_weight < 0:
            raise ValueError("retention interval must be positive and weight non-negative")
        if retention_loader is None and retention_weight > 0:
            raise ValueError("positive retention weight requires a replay loader")
        self.retention_loader = retention_loader
        self.retention_interval = retention_interval
        self.retention_weight = retention_weight

    def _next_retention_batch(self, iterator: Any) -> tuple[Any, Any]:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(self.retention_loader)
            batch = next(iterator)
        return batch.to(self.device), iterator

    def _train_epoch(self, loader: Any, epoch: int) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        totals = {
            "loss": 0.0,
            "language_loss": 0.0,
            "stage2_loss": 0.0,
            "moe_loss": 0.0,
        }
        retention_sum = 0.0
        retention_steps = 0
        retention_iterator = iter(self.retention_loader) if self.retention_loader else None
        batch_count = 0
        for batch_index, batch in enumerate(loader):
            batch = batch.to(self.device)
            controller = getattr(self.model, "moe_controller", None)
            if controller is not None:
                total_steps = self.config.epochs * len(loader)
                current_step = epoch * len(loader) + batch_index
                controller.set_training_progress(current_step / max(total_steps - 1, 1))

            use_retention = (
                retention_iterator is not None
                and (batch_index + 1) % self.retention_interval == 0
            )
            retention_batch = None
            if use_retention:
                retention_batch, retention_iterator = self._next_retention_batch(
                    retention_iterator
                )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.config.amp and self.device.type == "cuda",
            ):
                output = self.model(batch)
                retention_loss = (
                    self.model.spectral_retention_loss(retention_batch)
                    if retention_batch is not None
                    else output["loss"].float() * 0.0
                )
                total_loss = output["loss"] + self.retention_weight * retention_loss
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

            output_values = {
                "loss": total_loss,
                "language_loss": output["language_loss"],
                "stage2_loss": output["stage2_loss"],
                "moe_loss": output["moe_loss"],
            }
            for name, value in output_values.items():
                totals[name] += float(value.detach().item())
            if retention_batch is not None:
                retention_sum += float(retention_loss.detach().item())
                retention_steps += 1
            batch_count += 1
            logging.info(
                "vlm-r2 epoch=%d batch=%d/%d loss=%.6f retention=%.6f active=%d",
                epoch,
                batch_index + 1,
                len(loader),
                total_loss.item(),
                retention_loss.item(),
                int(retention_batch is not None),
            )
        metrics = {name: value / batch_count for name, value in totals.items()}
        metrics.update(
            {
                "retention_loss_per_replay_step": retention_sum / max(retention_steps, 1),
                "retention_weighted_loss_per_training_step": (
                    self.retention_weight * retention_sum / batch_count
                ),
                "retention_steps": retention_steps,
            }
        )
        return metrics

