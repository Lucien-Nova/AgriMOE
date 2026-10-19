import pytest
import torch
from torch import nn

from agrimoe.models.language.task_scaled_expert_summary import (
    TaskScaledExpertFeatureVisualSummary,
)
from scripts import train_uft_r2s_w25_expert_summary_adapter as w25
from scripts.train_uft_r2s_w27_task_scaled_w25_summary import (
    TaskScaleHandle,
    adapter_state,
    is_passing_w25_result,
    load_adapter_state,
)


def test_task_scale_state_round_trip_and_shape_guard() -> None:
    source = TaskScaleHandle(
        TaskScaledExpertFeatureVisualSummary(nn.Identity(), num_tasks=13)
    )
    target = TaskScaleHandle(
        TaskScaledExpertFeatureVisualSummary(nn.Identity(), num_tasks=13)
    )
    with torch.no_grad():
        source.adapter.log_scales.normal_()
    state = adapter_state(source)

    load_adapter_state(target, state)
    assert torch.equal(source.adapter.log_scales, target.adapter.log_scales)
    assert list(target.parameters()) == [target.adapter.log_scales]

    state["log_scales"] = torch.zeros(1)
    with pytest.raises(ValueError, match="shape differ"):
        load_adapter_state(target, state)


def test_w25_parent_status_is_stable_during_runner_monkeypatch(monkeypatch) -> None:
    result = {
        "status": "W25_RICH_EXPERT_SUMMARY_DEVELOPMENT_COMPLETED",
        "mode": "development",
        "checks": {"passed": True},
        "policy_audit": {"formal_or_test_forwards": 0},
    }
    monkeypatch.setattr(
        w25,
        "RESULT_STATUS",
        {"development": "W27_TASK_SCALED_W25_SUMMARY_DEVELOPMENT_COMPLETED"},
    )

    assert is_passing_w25_result(result)
