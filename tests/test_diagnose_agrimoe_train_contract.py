from types import SimpleNamespace
import pytest
from scripts import diagnose_agrimoe_train_contract as probe


def test_numeric_summary_keeps_raw_references_out():
    rows = [
        {
            "id_sha256": "a",
            "dataset": "d",
            "task": 0,
            "answer_mode": "short",
            "token_f1": 0.5,
            "task_correct": 1,
            "parse_failure": 0,
            "prediction_words": 2,
            "prediction_sha256": "x",
        },
        {
            "id_sha256": "b",
            "dataset": "d",
            "task": 1,
            "answer_mode": "short",
            "token_f1": 1,
            "task_correct": 1,
            "parse_failure": 0,
            "prediction_words": 1,
            "prediction_sha256": "y",
        },
    ]
    s = probe.summarize(rows)
    assert s["macro_dataset_task_token_f1"] == 0.75
    assert s["count"] == 2
    assert "reference" not in str(s)


def test_oracle_is_never_deployable_or_promoted(monkeypatch):
    monkeypatch.setattr(probe, "checked", lambda spec: pytest.fail("Artifact read before contract"))
    with pytest.raises(PermissionError):
        probe.validate_probe({"oracle_condition_deployable": True})
    assert len(probe.CONDITIONS) == 6
    assert probe.CONDITIONS[-1].startswith("oracle_train_only")


def test_completed_receipts_validate_all96_ids_and_fingerprints(tmp_path):
    import json

    rows = [
        {
            "id_sha256": str(i),
            "dataset": "d",
            "task": i % 12,
            "answer_mode": "short",
            "token_f1": 0.5,
            "task_correct": 0,
            "parse_failure": 0,
            "prediction_words": 2,
            "prediction_sha256": "pred",
        }
        for i in range(96)
    ]
    c = {
        "probe_id_sha256": [str(i) for i in range(96)],
        "checkpoints": {"dense": {"sha256": "weights"}},
    }
    for condition in probe.CONDITIONS:
        value = {
            "scope": "TRAIN_ONLY_FROZEN_CONTRACT_DIAGNOSTIC",
            "oracle_annotations": condition.startswith("oracle_"),
            "oracle_condition_deployable": False,
            "weight_fingerprint_sha256": "a" * 64,
            "records": rows,
            "summary": probe.summarize(rows),
        }
        (tmp_path / f"dense_{condition}.json").write_text(json.dumps(value))
    result = probe.completed_arm(c, "dense", tmp_path)
    assert (
        result["optimizer_updates"] == 0
        and result["batch_mismatch_fraction_vs_single"]["raw_left_batch4"] == 0
    )
    p = tmp_path / "dense_raw_left_batch4.json"
    v = json.loads(p.read_text())
    v["weight_fingerprint_sha256"] = "b" * 64
    p.write_text(json.dumps(v))
    with pytest.raises(ValueError, match="fingerprint"):
        probe.completed_arm(c, "dense", tmp_path)
