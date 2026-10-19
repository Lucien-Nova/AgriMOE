from __future__ import annotations

import pytest
import torch

from scripts.train_qwen25_vl7b_rgb_pilot import (
    ARM_SPECS,
    learning_rate_scale,
    parameter_role,
    task_expert_mutual_information,
)


def test_registered_arms_change_one_architectural_factor_at_a_time() -> None:
    assert ARM_SPECS == {
        "a0_native": {
            "agricultural_branch": False,
            "num_experts": 0,
            "top_k": 0,
            "answer_mode_gate": False,
        },
        "a1_dense_bridge": {
            "agricultural_branch": True,
            "num_experts": 1,
            "top_k": 1,
            "answer_mode_gate": False,
        },
        "a2_semantic_moe": {
            "agricultural_branch": True,
            "num_experts": 4,
            "top_k": 2,
            "answer_mode_gate": True,
        },
        "a3_no_answer_gate": {
            "agricultural_branch": True,
            "num_experts": 4,
            "top_k": 2,
            "answer_mode_gate": False,
        },
    }


def test_warmup_cosine_schedule_reaches_peak_then_zero() -> None:
    values = [learning_rate_scale(index, total=8, warmup=2) for index in range(8)]

    assert values[:2] == [0.5, 1.0]
    assert values[2] == 1.0
    assert values[-1] == pytest.approx(0.0)
    assert all(first >= second for first, second in zip(values[2:], values[3:]))


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("language_model.layer.q_proj.lora_A.default.weight", "lora"),
        ("stage2_model.query_model.text_projection.weight", "query"),
        ("language_model.model.visual.merger.bridge.router.1.weight", "bridge"),
        ("visual_tokenizer.visual_encoder.weight", None),
    ],
)
def test_parameter_roles_are_explicit(name: str, expected: str | None) -> None:
    assert parameter_role(name) == expected


def test_task_expert_mutual_information_detects_specialization() -> None:
    independent = torch.ones(2, 2)
    specialized = torch.tensor([[10.0, 0.0], [0.0, 10.0]])

    assert task_expert_mutual_information(independent) == pytest.approx(0.0)
    assert task_expert_mutual_information(specialized) == pytest.approx(
        torch.log(torch.tensor(2.0)).item()
    )
