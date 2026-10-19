from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts import run_uft_r2s_w24_v7_formal_preflight as preflight


def test_select_registered_positions_uses_exact_registered_order() -> None:
    selection = [{"sample_id": "third"}, {"sample_id": "first"}]
    assert preflight.select_registered_positions(
        ["first", "second", "third"], selection
    ) == [2, 0]
    with pytest.raises(ValueError, match="missing"):
        preflight.select_registered_positions(["first"], [{"sample_id": "absent"}])
    with pytest.raises(ValueError, match="duplicate"):
        preflight.select_registered_positions(
            ["first"], [{"sample_id": "first"}, {"sample_id": "first"}]
        )


def test_formal_source_enforces_registered_development_contract() -> None:
    stage2 = SimpleNamespace(sample_id="sample")
    sample = SimpleNamespace(stage2=stage2, answer="reference")
    item = {"dataset": "EarthVQA", "task_id": 7}
    contract = SimpleNamespace(
        question="How many?",
        answer_mode="numeric_range",
        options=(),
        valid_letters=(),
    )
    registered = {
        "dataset": "EarthVQA",
        "task_id": 7,
        "answer_mode": "numeric_range",
        "formal_task_category": "Basic Counting",
    }
    source = preflight.formal_source(sample, item, contract, registered)
    assert source.split == "development"
    assert source.task_category == "Basic Counting"
    assert source.answer == "reference"
    with pytest.raises(ValueError, match="contract changed"):
        preflight.formal_source(
            sample, {"dataset": "EarthVQA", "task_id": 9}, contract, registered
        )


def test_progress_identity_binds_decoder_plan_and_v7_artifacts() -> None:
    sources = [
        SimpleNamespace(
            sample_id="one",
            question="Describe the image.",
            answer_mode="generation",
            options=(),
            valid_letters=(),
        ),
        SimpleNamespace(
            sample_id="two",
            question="How many?",
            answer_mode="numeric",
            options=(),
            valid_letters=(),
        ),
    ]
    identity = preflight.progress_identity(
        protocol_sha256="protocol",
        checkpoint_sha256="checkpoint",
        development_result_sha256="development",
        candidate_audit_sha256="candidates",
        sources=sources,
        plans=[("greedy_generation", None), ("train_candidate_likelihood", "group")],
        batch_size=1,
    )
    changed = preflight.progress_identity(
        protocol_sha256="protocol",
        checkpoint_sha256="checkpoint",
        development_result_sha256="development",
        candidate_audit_sha256="candidates",
        sources=sources,
        plans=[("greedy_generation", None), ("greedy_generation", None)],
        batch_size=1,
    )
    assert identity["sample_count"] == 2
    assert identity["batch_size"] == 1
    assert identity["sample_order_sha256"] != changed["sample_order_sha256"]
