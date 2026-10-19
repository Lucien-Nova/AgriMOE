from __future__ import annotations

import copy
import inspect

import pytest
import torch

from scripts import evaluate_uft_r2s_w24_v7_development_robustness as robustness


def payload() -> dict:
    return {
        "records": [
            {
                "sample_id": "b",
                "dataset": "D",
                "task": "T",
                "image_sha256": "image-b",
            },
            {
                "sample_id": "a",
                "dataset": "D",
                "task": "T",
                "image_sha256": "image-a",
            },
            {
                "sample_id": "c",
                "dataset": "D",
                "task": "U",
                "image_sha256": "image-c",
            },
            {
                "sample_id": "d",
                "dataset": "D",
                "task": "U",
                "image_sha256": "image-d",
            },
        ],
        "partitions": {"internal_validation": [0, 1, 2, 3]},
    }


def test_selected_indices_and_donors_are_deterministic_and_content_disjoint() -> None:
    source = payload()
    indices = robustness.selected_indices(source, "internal_validation")
    assert indices == [1, 0, 2, 3]
    donors = robustness.same_dataset_task_donors(source, indices)
    assert donors == {1: 0, 0: 1, 2: 3, 3: 2}
    assert all(
        source["records"][index]["image_sha256"]
        != source["records"][donors[index]]["image_sha256"]
        for index in indices
    )
    assert len(robustness.sequence_sha256(source, indices, donors)) == 64


def test_donors_reject_a_cell_without_two_image_identities() -> None:
    source = payload()
    source["records"][1]["image_sha256"] = "image-b"
    with pytest.raises(ValueError, match="lacks two image identities"):
        robustness.same_dataset_task_donors(source, [0, 1])


def test_extract_entities_uses_normalized_complete_terms() -> None:
    terms = ("rice", "brown spot", "rust")
    assert robustness.extract_entities("Brown-spot on RICE leaves.", terms) == {
        "rice",
        "brown spot",
    }
    assert robustness.extract_entities("crust", terms) == set()


def test_intervention_diagnostics_and_prediction_metrics() -> None:
    rows = [
        {
            "reference": "rice",
            "matched_prediction": "rice",
            "matched_loss": 1.0,
            "blank_prediction": "wheat",
            "blank_loss": 2.0,
        },
        {
            "reference": "wheat",
            "matched_prediction": "barley",
            "matched_loss": 2.0,
            "blank_prediction": "barley",
            "blank_loss": 1.0,
        },
    ]
    diagnostics = robustness.intervention_diagnostics(
        rows, "blank", seed=7, repeats=20
    )
    assert diagnostics["loss_increase"]["mean"] == 0.0
    assert diagnostics["worse_fraction"] == 0.5
    assert diagnostics["generation_change_rate"] == 0.5
    metrics = robustness.prediction_metrics(rows, "matched")
    assert metrics["sample_count"] == 2
    assert metrics["exact_match"] == 0.5
    assert metrics["non_empty_rate"] == 1.0


def test_progress_validation_binds_exact_identity_and_prefix() -> None:
    identity = robustness.progress_identity(
        protocol_sha256="protocol",
        checkpoint_sha256="checkpoint",
        cache_sha256="cache",
        selected_sequence_sha256="sequence",
        conditions=robustness.CONDITIONS,
        sample_count=2,
        batch_size=1,
        max_new_tokens=8,
    )
    state = {
        "format_version": 1,
        "identity": identity,
        "next_index": 1,
        "processed_batch_count": 1,
        "resume_count": 0,
        "rows": [{"sample_id": "a"}],
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": [],
    }
    robustness.validate_progress(state, identity)
    changed = copy.deepcopy(identity)
    changed["batch_size"] = 2
    with pytest.raises(ValueError, match="identity differs"):
        robustness.validate_progress(state, changed)
    state["next_index"] = 2
    with pytest.raises(ValueError, match="exact prefix"):
        robustness.validate_progress(state, identity)


def test_forward_contract_keeps_full_semantic_sparse_specialists_active() -> None:
    source = inspect.getsource(robustness.forward_condition)
    assert "shared_dense_only" not in source
    assert "model(batch)" in source
    assert "model.generate" in source
