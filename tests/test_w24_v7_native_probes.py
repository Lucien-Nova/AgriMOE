from __future__ import annotations

import pytest
import torch

from scripts.evaluate_uft_r2s_w24_v7_native_probes import (
    ALLOWED_SPLITS,
    DATASETS,
    STATUS,
    build_label_free_query_inputs,
    empty_progress,
    extraction_identity,
    merge_protocol,
    neutral_identity,
    registered_sample_ids,
    target_tensor,
    validate_neutral_identity,
    validate_non_test_protocol,
    validate_progress,
)


def minimal_protocol() -> dict:
    splits = {
        "train": {"source_split": "train", "sample_count": 2},
        "development": {"source_split": "val", "sample_count": 1},
    }
    return {
        "format_version": 1,
        "status": STATUS,
        "data_boundary": {
            "allowed_splits": list(ALLOWED_SPLITS),
            "formal_evaluation_authorized": False,
            "formal_or_test_forwards": 0,
            "model_parameter_updates": 0,
        },
        "datasets": {name: {"splits": splits} for name in DATASETS},
        "feature_extraction": {
            "neutral_prompt": "Analyze the agricultural image.",
            "task_conditioning": "disabled",
            "concept_conditioning": "disabled",
        },
    }


def test_protocol_allows_only_train_and_development() -> None:
    validate_non_test_protocol(minimal_protocol())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("allowed_splits", ["train", "development", "test"]),
        ("formal_evaluation_authorized", True),
        ("formal_or_test_forwards", 1),
        ("model_parameter_updates", 1),
    ],
)
def test_protocol_fails_closed_on_formal_or_model_mutation(field: str, value: object) -> None:
    protocol = minimal_protocol()
    protocol["data_boundary"][field] = value
    with pytest.raises(PermissionError):
        validate_non_test_protocol(protocol)


def test_protocol_rejects_a_test_source_mapping() -> None:
    protocol = minimal_protocol()
    protocol["datasets"]["bigearthnet"]["splits"]["development"]["source_split"] = "test"
    with pytest.raises(PermissionError, match="maps to"):
        validate_non_test_protocol(protocol)


def test_engineering_retry_overlay_changes_only_registered_fields() -> None:
    base = {"execution": {"seed": 1, "output": "old"}, "frozen": {"value": 3}}
    merged = merge_protocol(base, {"execution": {"output": "new"}})
    assert merged == {
        "execution": {"seed": 1, "output": "new"},
        "frozen": {"value": 3},
    }
    assert base["execution"]["output"] == "old"


def test_retry_can_reuse_identical_parent_neutral_embedding() -> None:
    protocol = minimal_protocol()
    protocol["compatible_neutral_protocol_sha256"] = ["parent"]
    observed = neutral_identity("parent", protocol)
    validate_neutral_identity(observed, "retry", protocol)
    changed = {**observed, "prompt": "label-bearing prompt"}
    with pytest.raises(ValueError, match="identity differs"):
        validate_neutral_identity(changed, "retry", protocol)


def test_label_free_query_inputs_mask_all_task_and_concept_values() -> None:
    neutral = torch.arange(8, dtype=torch.float32)[None]
    inputs = build_label_free_query_inputs(3, 5, neutral, torch.device("cpu"))
    assert inputs["task_ids"].tolist() == [-1, -1, -1]
    assert not inputs["task_mask"].any()
    assert not inputs["concept_targets"].any()
    assert not inputs["concept_mask"].any()
    assert inputs["text_mask"].all()
    assert torch.equal(inputs["text_embeddings"], neutral.expand(3, -1))


def test_registered_ids_preserve_manifest_order_and_reject_duplicates() -> None:
    manifest = {
        "patches": [
            {"patch_id": "b", "split": "train"},
            {"patch_id": "a", "split": "train"},
            {"patch_id": "v", "split": "val"},
        ]
    }
    assert registered_sample_ids(manifest, "train", "bigearthnet") == ["b", "a"]
    manifest["patches"][1]["patch_id"] = "b"
    with pytest.raises(ValueError, match="duplicated"):
        registered_sample_ids(manifest, "train", "bigearthnet")


def test_whu_targets_use_one_based_dominant_label_without_pixels() -> None:
    batch = type(
        "Batch",
        (),
        {"metadata": ({"dominant_label": 4}, {"dominant_label": 1}), "targets": ()},
    )()
    assert target_tensor(batch, "whu_longkou").tolist() == [3, 0]


def test_progress_must_be_an_exact_registered_prefix() -> None:
    data = {
        "sample_count": 2,
        "sample_order_sha256": "ids",
        "manifest_sha256": "manifest",
    }
    identity = extraction_identity(
        "protocol", "bigearthnet", "train", data, {"sha256": "neutral"}, "checkpoint"
    )
    state = empty_progress(identity)
    state["next_index"] = 1
    state["features"] = [torch.zeros(1, 4)]
    state["targets"] = [torch.zeros(1, 2)]
    state["sample_ids"] = ["first"]
    validate_progress(state, identity, ["first", "second"])
    state["sample_ids"] = ["second"]
    with pytest.raises(ValueError, match="sample order"):
        validate_progress(state, identity, ["first", "second"])
