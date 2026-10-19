import copy
import json

import pytest

from agrimoe.evaluation.formal_vlm import score_prediction_rows
from scripts import finalize_external_qwen_compound_cpu as runner


def rows():
    return [
        {
            "sample_id": "same-image",
            "dataset": dataset,
            "split": "test",
            "question_id": str(i),
            "task_category": "count",
            "answer_mode": "numeric",
            "reference": "1",
            "prediction": str(i),
            "options": [],
            "valid_letters": [],
        }
        for i, dataset in enumerate(["one", "one", "two"])
    ]


def test_mapping_audit_full_order_and_only_identity_change():
    original = rows()
    scored = runner.for_scoring_rows(original)
    result = runner.identity_audit(original, scored, 3)
    assert result["compound_unique_count"] == 3
    assert result["source_sample_id_unique_count"] == 1
    assert result["source_order_preserved"] is True
    assert len(result["identity_mapping_sha256"]) == 64
    with pytest.raises(ValueError, match="complete"):
        runner.identity_audit(original[:2], scored[:2], 3)
    with pytest.raises(ValueError, match="non-identity"):
        runner.identity_audit(original, list(reversed(scored)), 3)
    scored[0]["prediction"] = "changed"
    with pytest.raises(ValueError, match="non-identity"):
        runner.identity_audit(original, scored, 3)


def test_arbitrary_or_duplicate_scoring_identity_rejected():
    original = rows()
    scored = runner.for_scoring_rows(original)
    scored[1]["sample_id"] = scored[0]["sample_id"]
    with pytest.raises(ValueError, match="Duplicate"):
        runner.identity_audit(original, scored, 3)
    scored[1]["sample_id"] = "arbitrary"
    with pytest.raises(ValueError, match="tuple encoding"):
        runner.identity_audit(original, scored, 3)


def test_summary_uses_same_scorer_and_dataset_groups_no_row_loss():
    original = rows()
    before = copy.deepcopy(original)
    scored = runner.for_scoring_rows(original)
    result = runner.score_complete(scored, score_prediction_rows)
    assert "per_sample" not in result
    assert result["sample_count"] == 3
    assert result["micro"]["task_correct"] == 1 / 3
    assert {k: v["sample_count"] for k, v in result["by_dataset"].items()} == {"one": 2, "two": 1}
    assert all("per_sample" not in v for v in result["by_dataset"].values())
    assert original == before


def test_atomic_summary_creation_never_overwrites(tmp_path):
    report = {"sample_count": 3, "fixture": True}
    runner.seal_summary(tmp_path, report)
    target = tmp_path / "formal_test_summary.json"
    before = target.read_bytes()
    assert json.loads(before) == report
    assert not (tmp_path / "formal_test_summary.compound_cpu.tmp").exists()
    with pytest.raises(FileExistsError):
        runner.seal_summary(tmp_path, {"different": True})
    assert target.read_bytes() == before


def test_partial_summary_temp_is_not_overwritten(tmp_path):
    path = tmp_path / "formal_test_summary.compound_cpu.tmp"
    path.write_bytes(b"partial")
    with pytest.raises(FileExistsError, match="Partial"):
        runner.seal_summary(tmp_path, {})
    assert path.read_bytes() == b"partial"
    assert not (tmp_path / "formal_test_summary.json").exists()


def test_visibility_and_sha_fail_before_source_work(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text("{}")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    with pytest.raises(PermissionError):
        runner.load_registration(path, "wrong")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError):
        runner.load_registration(path, "wrong")


@pytest.mark.parametrize(
    "field,value",
    [
        ("new_model_forwards", 1),
        ("parameter_updates", False),
        ("test_based_selection", True),
        ("holdout_allowed", True),
        ("sample_count", 188742),
        ("job", "qwen_20260912"),
    ],
)
def test_registered_scope_cannot_change(tmp_path, monkeypatch, field, value):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**runner.FIXED, field: value}))
    with pytest.raises(ValueError, match=field):
        runner.load_registration(path, runner.core.digest(path))
