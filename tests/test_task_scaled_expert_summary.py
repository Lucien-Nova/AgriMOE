from types import SimpleNamespace

import pytest
import torch
from torch import nn

from agrimoe.models.language.task_scaled_expert_summary import (
    TaskScaledExpertFeatureVisualSummary,
)


class FixedRichSummary(nn.Module):
    def forward(self, batch, predictions):
        del batch
        return predictions["pooled_query"] + predictions["rich_correction"]


def batch(task_ids: torch.Tensor, task_mask: torch.Tensor):
    return SimpleNamespace(task_ids=task_ids, task_mask=task_mask)


def test_zero_log_scales_preserve_frozen_summary_exactly_and_receive_gradient() -> None:
    module = TaskScaledExpertFeatureVisualSummary(FixedRichSummary(), num_tasks=3)
    predictions = {
        "pooled_query": torch.randn(2, 4),
        "rich_correction": torch.randn(2, 4),
    }
    sample = batch(torch.tensor([0, 2]), torch.tensor([True, True]))
    parent = module.base_adapter(sample, predictions)

    candidate = module(sample, predictions)
    assert torch.equal(candidate, parent)
    candidate.sum().backward()
    assert module.log_scales.grad is not None
    assert module.log_scales.grad[[0, 2]].abs().sum() > 0
    assert module.log_scales.grad[1] == 0


def test_task_scales_change_only_valid_selected_tasks() -> None:
    module = TaskScaledExpertFeatureVisualSummary(FixedRichSummary(), num_tasks=3)
    predictions = {
        "pooled_query": torch.zeros(3, 2),
        "rich_correction": torch.ones(3, 2),
    }
    sample = batch(
        torch.tensor([0, 1, 2]), torch.tensor([True, False, True])
    )
    with torch.no_grad():
        module.log_scales.copy_(torch.tensor([0.0, 1.0, -1.0]))

    output = module(sample, predictions)
    assert torch.equal(output[0], torch.ones(2))
    assert torch.equal(output[1], torch.ones(2))
    assert torch.allclose(output[2], torch.full((2,), torch.exp(torch.tensor(-1.0))))


def test_task_scale_rejects_misaligned_context() -> None:
    module = TaskScaledExpertFeatureVisualSummary(FixedRichSummary(), num_tasks=3)
    predictions = {
        "pooled_query": torch.zeros(2, 4),
        "rich_correction": torch.ones(2, 4),
    }
    sample = batch(torch.tensor([0]), torch.tensor([True]))

    with pytest.raises(ValueError, match="task IDs"):
        module(sample, predictions)
