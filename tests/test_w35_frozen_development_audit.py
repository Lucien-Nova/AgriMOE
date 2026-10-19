import hashlib

import pytest

from agrimoe.evaluation.formal_vlm import build_formal_prompt
from scripts.audit_w35_frozen_development import (
    assert_same,
    inspect_runtime,
    reference_free_request,
)


def fixture_rows():
    record = {
        "sample_id": "s1", "question_id": "q1", "dataset": "CDDM",
        "partition": "development", "task": "plant_identification",
        "question": "What plant is shown?", "answer": "tomato",
        "crop": "tomato", "disease": "healthy",
        "image_container": "fixture", "image_reference": "image.png",
    }
    prompt = build_formal_prompt(record["question"], answer_mode="generation")
    frozen = {
        "sample_id": "s1", "dataset": "CDDM", "reference": "tomato",
        "task_category": "plant_identification", "answer_mode": "generation",
        "options": [], "valid_letters": [],
        "prompt_sha256": hashlib.sha256(prompt.user.encode()).hexdigest(),
        "max_new_tokens": prompt.max_new_tokens, "matched_language_loss": 0.2,
    }
    return record, frozen


def test_export_whitelists_fields_and_does_not_send_reference_or_concepts():
    record, frozen = fixture_rows()
    request = reference_free_request(record, frozen)
    assert not {"answer", "reference", "crop", "disease", "matched_language_loss"} & request.keys()
    assert "tomato" not in request["prompt"]["user"]
    assert request["prompt"]["max_new_tokens"] == frozen["max_new_tokens"]
    assert record["crop"] == "tomato"


@pytest.mark.parametrize("partition", ["train", "test", "retained", "calibration", "holdout"])
def test_export_rejects_non_development(partition):
    record, frozen = fixture_rows()
    record["partition"] = partition
    with pytest.raises(PermissionError):
        reference_free_request(record, frozen)


@pytest.mark.parametrize("field", ["sample_id", "answer", "task", "question"])
def test_export_rejects_identity_reference_or_prompt_drift(field):
    record, frozen = fixture_rows()
    record[field] = "changed"
    with pytest.raises(ValueError):
        reference_free_request(record, frozen)


def test_export_does_not_silently_extend_generation_budget():
    record, frozen = fixture_rows()
    frozen["max_new_tokens"] += 1
    with pytest.raises(ValueError, match="prompt"):
        reference_free_request(record, frozen)


def test_recursive_evidence_comparison_includes_rows_keys_and_numbers():
    value = {"rows": [{"reference": "yes", "score": 0.5}], "passed": False}
    assert_same(value, value)
    with pytest.raises(ValueError):
        assert_same(value, {"rows": [], "passed": False})
    with pytest.raises(ValueError):
        assert_same(value, {**value, "passed": True})
    with pytest.raises(ValueError):
        assert_same(0.5, 0.6)
    with pytest.raises(ValueError):
        assert_same(0.5, float("nan"))


def test_runtime_drift_is_reported_as_mismatch_without_rewriting_source(tmp_path):
    path = tmp_path / "runtime.py"
    path.write_text("current source\n")
    expected = hashlib.sha256(b"registered source\n").hexdigest()
    evidence = inspect_runtime({"path": str(path), "sha256": expected})
    assert evidence["matches_registered"] is False
    assert evidence["registered_sha256"] == expected
    assert evidence["observed_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert path.read_text() == "current source\n"
