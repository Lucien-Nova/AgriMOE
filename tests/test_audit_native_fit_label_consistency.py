import pytest

from scripts.audit_native_fit_label_consistency import compare


def test_consistency_conflict_and_unresolved_are_different():
    row = {"task_id": 1, "split": "train", "answer": "This is a tomato plant."}
    assert compare(row, {"crop": ["tomato"]})["status"] == "consistent"
    assert compare(row, {"crop": ["corn"]})["status"] == "explicit_conflict"
    assert compare({**row, "answer": "Leaf"}, {"crop": ["tomato"]})["status"] == "answer_unresolved"
    assert compare(row, {"crop": None})["status"] == "metadata_unresolved"


def test_health_and_non_train_boundaries():
    row = {"task_id": 2, "split": "train", "answer": "This leaf is healthy."}
    assert compare(row, {"disease": ["healthy"]})["status"] == "consistent"
    assert compare(row, {"disease": ["rust"]})["status"] == "explicit_conflict"
    with pytest.raises(PermissionError):
        compare({**row, "split": "test"}, {"disease": ["rust"]})


def test_explicit_healthy_question_no_conflicts_with_healthy_metadata_only():
    row = {
        "task_id": 2,
        "split": "train",
        "question": "Can this plant be classified as showing healthy development?",
        "answer": "No",
    }
    result = compare(row, {"disease": ["healthy"]})
    assert result["status"] == "explicit_conflict"
    assert result["source_answer_label"] == "negated_healthy"
    mixed = {**row, "question": "Is this leaf healthy or diseased?"}
    assert compare(mixed, {"disease": ["healthy"]})["status"] == "answer_unresolved"
