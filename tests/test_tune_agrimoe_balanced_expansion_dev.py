from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.tune_agrimoe_balanced_expansion_dev import micro_indices, tensor_bytes, validate


def test_disjoint_complete_global_schedule():
    combined = []
    for update in range(1, 33):
        ranks = [
            [index for micro in range(32) for index in micro_indices(update, micro, rank)]
            for rank in range(2)
        ]
        assert len(ranks[0]) == len(ranks[1]) == 64
        assert not set(ranks[0]) & set(ranks[1])
        assert sorted(ranks[0] + ranks[1]) == list(range((update - 1) * 128, update * 128))
        combined.extend(ranks[0] + ranks[1])
    assert sorted(combined) == list(range(4096))


def test_registration_budget():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/development/agrimoe_balanced_expansion_pilot_20261012_v1.json").read_text())
    validate(config)
    config["training"]["gradient_accumulation"] = 64
    with pytest.raises(ValueError):
        validate(config)


def test_invalid_coordinates():
    with pytest.raises(ValueError):
        micro_indices(0, 0, 0)
    with pytest.raises(ValueError):
        micro_indices(1, 32, 0)
    with pytest.raises(ValueError):
        micro_indices(1, 0, 2)


def test_parameter_fingerprint_handles_scalars_and_bfloat16():
    import torch

    for dtype in (torch.float32, torch.bfloat16):
        scalar = torch.tensor(1.0, dtype=dtype)
        assert tensor_bytes(scalar) == tensor_bytes(scalar.reshape(1))
        assert len(tensor_bytes(scalar)) == scalar.element_size()


def test_missing_task_compatibility_preserves_inputs():
    from dataclasses import dataclass
    from scripts.tune_agrimoe_balanced_expansion_dev import compatible_task_sample

    @dataclass(frozen=True)
    class Semantics:
        task_id: int | None

    @dataclass(frozen=True)
    class Stage:
        semantics: Semantics

    @dataclass(frozen=True)
    class Sample:
        stage2: Stage
        question: str
        answer: str

    sample = Sample(Stage(Semantics(12)), "question", "answer")
    repaired = compatible_task_sample(sample)
    assert repaired.stage2.semantics.task_id is None
    assert sample.stage2.semantics.task_id == 12
    assert repaired.question == sample.question and repaired.answer == sample.answer
    supported = Sample(Stage(Semantics(5)), "question", "answer")
    assert compatible_task_sample(supported) is supported
