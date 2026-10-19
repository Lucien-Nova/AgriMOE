import pytest
import torch

from agrimoe.models.language.expert_feature_visual_summary import (
    ExpertFeatureVisualSummary,
)
from scripts.train_uft_r2s_w25_expert_summary_adapter import (
    adapter_state,
    load_adapter_state,
    select_development_indices,
    validate_boundary,
)


class Stage2:
    def __init__(self, sample_id: str) -> None:
        self.sample_id = sample_id


class Sample:
    def __init__(self, sample_id: str) -> None:
        self.stage2 = Stage2(sample_id)


def test_development_subset_is_deterministic_and_task_complete() -> None:
    samples = [Sample(f"task-{task}-{suffix}") for task in range(13) for suffix in (1, 0)]
    metadata = [{"task_id": task} for task in range(13) for _ in (1, 0)]

    selected = select_development_indices(samples, metadata, per_task=1)

    assert len(selected) == 13
    assert [samples[index].stage2.sample_id for index in selected] == [
        f"task-{task}-0" for task in range(13)
    ]


def test_adapter_state_round_trip_and_shape_guard() -> None:
    source = ExpertFeatureVisualSummary(rank=4)
    target = ExpertFeatureVisualSummary(rank=4)
    with torch.no_grad():
        source.output_projection.weight.normal_()
    state = adapter_state(source)

    load_adapter_state(target, state)
    for name, value in source.state_dict().items():
        assert torch.equal(value, target.state_dict()[name])

    state["output_projection.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="shapes differ"):
        load_adapter_state(target, state)


def test_boundary_fails_closed() -> None:
    protocol = {
        "data_boundary": {
            "allowed_partitions": ["train", "development"],
            "formal_or_test_forwards": 0,
            "formal_evaluation_authorized": False,
            "parent_parameter_updates": 0,
        }
    }
    validate_boundary(protocol)

    protocol["data_boundary"]["formal_or_test_forwards"] = 1
    with pytest.raises(PermissionError):
        validate_boundary(protocol)
