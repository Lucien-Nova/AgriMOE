from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.evaluate_uft_r2s_w24_development_answer_modes import AnswerContract
from scripts.train_uft_r2s_w24_structured_calibration_v5 import (
    ANSWER_MODES,
    _mode_quotas,
    answer_mode_balanced_order,
    build_v5_schedule,
    prompt_partition,
    resolve_partition_contracts,
    structured_target,
)


WEIGHTS = {
    "choice": 0.12,
    "generation": 0.25,
    "numeric": 0.18,
    "numeric_range": 0.20,
    "short": 0.25,
}


def metadata() -> list[dict]:
    rows = []
    for mode_index, mode in enumerate(ANSWER_MODES):
        for task_offset in range(2):
            rows.append(
                {
                    "dataset": f"dataset_{mode_index}_{task_offset}",
                    "task_id": (mode_index + task_offset) % 13,
                    "modality_ids": [mode_index % 3],
                    "answer_mode": mode,
                }
            )
    return rows


def test_mode_quotas_are_exact_and_reject_incomplete_contracts() -> None:
    quotas = _mode_quotas(100, WEIGHTS)

    assert quotas == {
        "choice": 12,
        "generation": 25,
        "numeric": 18,
        "numeric_range": 20,
        "short": 25,
    }
    with pytest.raises(ValueError, match="cover every frozen answer mode"):
        _mode_quotas(100, {"choice": 1.0})


def test_answer_mode_sampler_is_deterministic_and_router_batches_are_multitask() -> None:
    first, audit = answer_mode_balanced_order(
        metadata(),
        160,
        17,
        3,
        WEIGHTS,
        micro_batch_size=4,
        require_multitask_batches=True,
    )
    second, second_audit = answer_mode_balanced_order(
        metadata(),
        160,
        17,
        3,
        WEIGHTS,
        micro_batch_size=4,
        require_multitask_batches=True,
    )

    assert first == second
    assert audit == second_audit
    assert audit["answer_mode_counts"] == audit["answer_mode_quotas"]
    assert audit["task_mi_eligible_batch_rate"] >= 0.5


def test_choice_prompt_uses_formal_contract_and_uppercase_target() -> None:
    sample = SimpleNamespace(
        stage2=SimpleNamespace(sample_id="choice-1"),
        question="Select one: a) wheat, b) rice",
        answer="b",
    )
    contract = AnswerContract(
        question="Select one",
        answer_mode="choice",
        task_category="task_8",
        options=("wheat", "rice"),
        valid_letters=("A", "B"),
    )

    prompted, enriched = prompt_partition(
        [sample],
        [{"dataset": "synthetic", "task_id": 8, "modality_ids": [1]}],
        [contract],
    )

    assert prompted[0].answer == "B"
    assert "A. wheat" in prompted[0].question
    assert "Answer with only one uppercase option letter." in prompted[0].question
    assert enriched[0]["answer_mode"] == "choice"
    assert len(enriched[0]["formal_prompt_sha256"]) == 64
    with pytest.raises(ValueError, match="not a valid option"):
        structured_target("c", contract)


def test_schedule_enforces_batch_one_except_router() -> None:
    base = {
        "epochs": 1,
        "epoch_size": 16,
        "accumulation_steps": 16,
        "checkpoint_interval": 1,
        "smoke_micro_batch_size": 1,
        "smoke_accumulation_steps": 1,
        "smoke_checkpoint_interval": 1,
        "sampling_policy": "source_resolved_answer_mode_balanced",
        "answer_mode_weights": WEIGHTS,
    }
    protocol = {
        "training": {
            "phases": [
                {**base, "name": "adapter", "micro_batch_size": 1, "train_roles": ["bridge"]},
                {
                    **base,
                    "name": "router",
                    "micro_batch_size": 4,
                    "accumulation_steps": 4,
                    "smoke_micro_batch_size": 4,
                    "train_roles": ["router"],
                },
            ]
        }
    }

    schedule = build_v5_schedule(protocol, "development")

    assert [item["micro_batch_size"] for item in schedule] == [1, 4]
    bad = {"training": {"phases": [{**base, "name": "bad", "micro_batch_size": 2, "train_roles": ["bridge"]}]}}
    with pytest.raises(ValueError, match="micro_batch_size=1"):
        build_v5_schedule(bad, "development")


def test_subset_resolution_does_not_claim_full_development(monkeypatch) -> None:
    sample = SimpleNamespace(stage2=SimpleNamespace(sample_id="selected"), question="q", answer="a")
    contract = AnswerContract("q", "generation", "task_0")
    monkeypatch.setattr(
        "scripts.train_uft_r2s_w24_structured_calibration_v5._visual_contracts",
        lambda path, partition: {"selected": contract, "not-selected": contract},
    )
    item = {"dataset": "CDDM", "task_id": 0, "modality_ids": [0]}

    assert resolve_partition_contracts(
        [sample], [item], SimpleNamespace(), "development", require_complete=False
    ) == [contract]
    with pytest.raises(ValueError, match="full Development"):
        resolve_partition_contracts(
            [sample], [item], SimpleNamespace(), "development", require_complete=True
        )
