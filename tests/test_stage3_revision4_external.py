from __future__ import annotations

from scripts.aggregate_stage3_revision4_external import external_gate
from scripts.evaluate_stage3_revision4_external import (
    ExternalGroupBatchSampler,
    finite_validation,
)


def test_external_gate_accepts_noninferiority_and_one_positive_dataset() -> None:
    gate, comparison = external_gate(
        {
            "EarthVQA": [0.301, 0.302, 0.303],
            "AgroInstruct": [0.394, 0.395, 0.396],
        },
        {"EarthVQA": 0.300, "AgroInstruct": 0.400},
    )
    assert gate["passed"] is True
    assert comparison["EarthVQA"]["mean_delta"] > 0


def test_external_gate_rejects_two_nonpositive_datasets() -> None:
    gate, _ = external_gate(
        {
            "EarthVQA": [0.300, 0.300, 0.300],
            "AgroInstruct": [0.400, 0.400, 0.400],
        },
        {"EarthVQA": 0.300, "AgroInstruct": 0.400},
    )
    assert gate["passed"] is False
    assert gate["positive_transfer_on_at_least_one_dataset"] is False


def test_external_sampler_keeps_native_tasks_homogeneous() -> None:
    metadata = [
        {"native_task": "spatial", "r4_task_id": 5},
        {"native_task": "presence", "r4_task_id": 2},
        {"native_task": "spatial", "r4_task_id": 5},
    ]
    sampler = ExternalGroupBatchSampler(metadata, batch_size=2)
    batches = list(sampler)
    assert batches == [[1], [0, 2]]
    assert sampler.ordered_indices == [1, 0, 2]


def test_finite_validation_accepts_expert_load_vector() -> None:
    validation = {
        "loss": 1.0,
        "exact_match": 0.1,
        "token_f1": 0.2,
        "rouge_l": 0.3,
        "macro_dataset_task_token_f1": 0.2,
        "macro_dataset_task_loss": 1.0,
        "macro_native_task_token_f1": 0.2,
        "macro_native_task_exact_match": 0.1,
        "macro_native_task_rouge_l": 0.3,
        "native_task_metrics": {
            "task": {"token_f1": 0.2, "exact_match": 0.1, "rouge_l": 0.3}
        },
        "routing": {"expert_load": [0.25] * 4, "normalized_entropy": 1.0},
    }
    assert finite_validation(validation) is True
