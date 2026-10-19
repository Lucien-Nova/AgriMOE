from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts import run_uft_r2s_w28_formal_preflight as preflight


def test_registered_positions_preserve_protocol_order() -> None:
    assert preflight.select_registered_positions(
        ["first", "second", "third"],
        [{"sample_id": "third"}, {"sample_id": "first"}],
    ) == [2, 0]
    with pytest.raises(ValueError, match="missing"):
        preflight.select_registered_positions(
            ["first"], [{"sample_id": "missing"}]
        )


def test_progress_identity_binds_w25_w28_and_selector() -> None:
    rows = [
        {
            "sample_id": "one",
            "decoder": "train_candidate_likelihood",
            "candidate_group": "group",
            "prior_weight_label": "0.5",
        }
    ]
    first = preflight.progress_identity(
        protocol_sha256="protocol",
        parent_checkpoint_sha256="parent",
        w25_checkpoint_sha256="w25",
        w28_result_sha256="w28",
        rows=rows,
    )
    changed_rows = deepcopy(rows)
    changed_rows[0]["prior_weight_label"] = "majority"
    changed = preflight.progress_identity(
        protocol_sha256="protocol",
        parent_checkpoint_sha256="parent",
        w25_checkpoint_sha256="w25",
        w28_result_sha256="w28",
        rows=changed_rows,
    )

    assert first["w25_checkpoint_sha256"] == "w25"
    assert first["w28_result_sha256"] == "w28"
    assert first["sequence_sha256"] != changed["sequence_sha256"]


def test_formal_source_rejects_candidate_group_drift() -> None:
    sample = SimpleNamespace(stage2=SimpleNamespace(sample_id="sample"), answer="yes")
    item = {"dataset": "EarthVQA", "task_id": 7}
    contract = SimpleNamespace(
        answer_mode="short", question="Question?", options=(), valid_letters=()
    )
    registered = {
        "dataset": "EarthVQA",
        "task_id": 7,
        "answer_mode": "short",
        "formal_task_category": "Basic Counting",
        "candidate_group": "EarthVQA::7::short",
    }
    source = preflight.formal_source(sample, item, contract, registered)
    assert source.split == "development"

    registered["candidate_group"] = "EarthVQA::8::short"
    with pytest.raises(ValueError, match="candidate group changed"):
        preflight.formal_source(sample, item, contract, registered)
