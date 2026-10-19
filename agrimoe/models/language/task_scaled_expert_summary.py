"""Task-scale calibration for a frozen rich expert visual summary."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from agrimoe.data import Stage2Batch


class TaskScaledExpertFeatureVisualSummary(nn.Module):
    """Scale only the frozen rich correction while preserving its pooled anchor."""

    def __init__(
        self,
        base_adapter: nn.Module,
        *,
        num_tasks: int,
        minimum_log_scale: float = -2.0,
        maximum_log_scale: float = 2.0,
    ) -> None:
        super().__init__()
        if num_tasks <= 0 or minimum_log_scale >= maximum_log_scale:
            raise ValueError("task-scale dimensions or bounds are invalid")
        self.base_adapter = base_adapter
        self.log_scales = nn.Parameter(torch.zeros(num_tasks))
        self.minimum_log_scale = float(minimum_log_scale)
        self.maximum_log_scale = float(maximum_log_scale)

    def scales(self) -> torch.Tensor:
        return self.log_scales.clamp(
            self.minimum_log_scale, self.maximum_log_scale
        ).exp()

    def forward(
        self, batch: Stage2Batch, predictions: dict[str, Any]
    ) -> torch.Tensor:
        rich = self.base_adapter(batch, predictions)
        pooled = predictions.get("pooled_query")
        if not isinstance(pooled, torch.Tensor) or pooled.shape != rich.shape:
            raise ValueError("task-scaled summary requires an aligned pooled query")
        if batch.task_ids.shape != (len(rich),) or batch.task_mask.shape != (
            len(rich),
        ):
            raise ValueError("task IDs do not align with the expert summary")
        task_ids = batch.task_ids.clamp(min=0, max=len(self.log_scales) - 1)
        scale_delta = self.scales()[task_ids] - 1.0
        scale_delta = scale_delta * batch.task_mask.to(scale_delta.dtype)
        return rich + scale_delta[:, None].to(rich.dtype) * (rich - pooled)


__all__ = ["TaskScaledExpertFeatureVisualSummary"]
