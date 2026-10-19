"""Non-regression trainer for Stage 3 Revision 3 semantic candidates."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import torch
from torch import nn

from agrimoe.models.moe.qwen_revision3 import QwenRevision3MoEController

from .objective_aligned_vlm_trainer import objective_aligned_loss
from .stage3_objective_aligned_trainer import Stage3ObjectiveAlignedTrainer


def sample_nonregression_loss(
    student_nll: torch.Tensor, teacher_nll: torch.Tensor
) -> torch.Tensor:
    """Penalize only samples whose Student answer NLL exceeds the frozen Teacher."""

    if student_nll.shape != teacher_nll.shape or student_nll.ndim != 1:
        raise ValueError("student and teacher NLL must have matching shape [B]")
    return torch.relu(student_nll - teacher_nll.detach()).mean()


class Stage3Revision3NonRegressionTrainer(Stage3ObjectiveAlignedTrainer):
    """Train R3 semantics with sequential Teacher and Student forwards in one Qwen."""

    def __init__(
        self,
        *args: Any,
        nonregression_weight: float,
        **kwargs: Any,
    ) -> None:
        if nonregression_weight < 0:
            raise ValueError("nonregression_weight must be non-negative")
        super().__init__(*args, **kwargs)
        self.nonregression_weight = nonregression_weight
        controller = getattr(self.model, "moe_controller", None)
        if not isinstance(controller, QwenRevision3MoEController):
            raise TypeError("Revision 3 trainer requires QwenRevision3MoEController")

    def _disable_frozen_dropout(self) -> None:
        # Teacher and Student share frozen upstream features. Disabling frozen dropout prevents
        # stochastic differences from being misclassified as semantic regression.
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.eval()

    def _train_epoch(self, loader: Any, epoch: int) -> dict[str, float]:
        self.model.train()
        self._disable_frozen_dropout()
        self.optimizer.zero_grad(set_to_none=True)
        totals = {
            "loss": 0.0,
            "objective_language_loss": 0.0,
            "token_mean_language_loss": 0.0,
            "teacher_sample_nll": 0.0,
            "student_sample_nll": 0.0,
            "nonregression_loss": 0.0,
            "stage2_loss": 0.0,
            "moe_loss": 0.0,
            "router_kl": 0.0,
        }
        batch_count = 0
        controller = self.model.moe_controller
        auxiliary_weight = float(self.model.auxiliary_weight)
        for batch_index, batch in enumerate(loader):
            batch = batch.to(self.device)
            total_steps = self.config.epochs * len(loader)
            current_step = epoch * len(loader) + batch_index
            controller.set_training_progress(current_step / max(total_steps - 1, 1))

            # The no-grad Teacher call releases vocabulary logits inside bridge.forward and keeps
            # only per-sample NLL plus four compact Router probability tensors for distillation.
            with controller.teacher_routing(), torch.no_grad(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.config.amp and self.device.type == "cuda",
            ):
                teacher_output = self.model(batch)
            teacher_nll = teacher_output["per_sample_language_loss"].detach()
            controller.capture_teacher_routes()
            del teacher_output

            try:
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.config.amp and self.device.type == "cuda",
                ):
                    output = self.model(batch)
                    base_loss, objective_language_loss = objective_aligned_loss(
                        output,
                        objective=self.language_objective,
                        auxiliary_weight=auxiliary_weight,
                    )
                    nonregression = sample_nonregression_loss(
                        output["per_sample_language_loss"], teacher_nll
                    )
                    total_loss = base_loss + self.nonregression_weight * nonregression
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
                    parameter for parameter in self.model.parameters() if parameter.requires_grad
                ]
                torch.nn.utils.clip_grad_norm_(trainable, self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            router_kl = torch.stack(
                [layer.last_router_kl.detach().float() for layer in controller.layers]
            ).mean()
            values = {
                "loss": total_loss,
                "objective_language_loss": objective_language_loss,
                "token_mean_language_loss": output["language_loss"],
                "teacher_sample_nll": teacher_nll.mean(),
                "student_sample_nll": output["per_sample_language_loss"].mean(),
                "nonregression_loss": nonregression,
                "stage2_loss": output["stage2_loss"],
                "moe_loss": output["moe_loss"],
                "router_kl": router_kl,
            }
            for name, value in values.items():
                totals[name] += float(value.detach().item())
            batch_count += 1
            logging.info(
                "stage3-r3 epoch=%d batch=%d/%d loss=%.6f nonreg=%.6f kl=%.6f",
                epoch,
                batch_index + 1,
                len(loader),
                total_loss.item(),
                nonregression.item(),
                router_kl.item(),
            )
        return {name: value / batch_count for name, value in totals.items()}


@torch.no_grad()
def evaluate_calibration_nll(
    model: nn.Module,
    loader: Any,
    groups: list[tuple[str, int]],
    device: torch.device,
    *,
    amp: bool = True,
) -> dict[str, Any]:
    """Measure all 4,800 calibration NLLs without generating outside the frozen subset."""

    model.eval()
    sample_offset = 0
    loss_sum = 0.0
    sample_count = 0
    group_sum: Counter[str] = Counter()
    group_count: Counter[str] = Counter()
    for batch in loader:
        batch = batch.to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=amp and device.type == "cuda",
        ):
            output = model(batch)
        losses = output["per_sample_language_loss"].detach().float().cpu()
        batch_groups = groups[sample_offset : sample_offset + len(losses)]
        if len(batch_groups) != len(losses):
            raise ValueError("calibration groups do not align with the loader")
        for loss, (dataset, task_id) in zip(losses.tolist(), batch_groups):
            key = f"{dataset}::task_{task_id}"
            group_sum[key] += loss
            group_count[key] += 1
        loss_sum += float(losses.sum())
        sample_count += len(losses)
        sample_offset += len(losses)
    if sample_offset != len(groups) or sample_count == 0:
        raise ValueError("calibration loader did not consume the frozen manifest")
    return {
        "sample_count": sample_count,
        "sample_mean_nll": loss_sum / sample_count,
        "dataset_task_nll": {
            key: group_sum[key] / group_count[key] for key in sorted(group_sum)
        },
    }


__all__ = [
    "Stage3Revision3NonRegressionTrainer",
    "evaluate_calibration_nll",
    "sample_nonregression_loss",
]
