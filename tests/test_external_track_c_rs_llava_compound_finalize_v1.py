import json

import pytest

from scripts import finalize_external_track_c_rs_llava_compound_cpu_v1 as runner


def rows():
    return [
        {
            "sample_id": "same-image",
            "dataset": "EarthVQA",
            "split": "val",
            "question_id": str(index),
            "prediction": "one",
        }
        for index in range(runner.TOTAL)
    ]


def test_identity_audit_changes_only_temporary_sample_id():
    source = rows()
    scored = runner.for_scoring_rows(source)
    audit = runner.identity_audit(source, scored)
    assert audit["sample_count"] == runner.TOTAL
    assert audit["compound_unique_count"] == runner.TOTAL
    assert audit["source_sample_id_unique_count"] == 1
    scored[0]["prediction"] = "changed"
    with pytest.raises(ValueError, match="non-identity"):
        runner.identity_audit(source, scored)


def test_aggregate_summaries_uses_sample_standard_deviation():
    summaries = []
    for value in (0.1, 0.2, 0.3):
        summaries.append(
            {
                "metrics": {
                    "macro_task": {"task_correct": value},
                    "micro": {"token_f1": value},
                    "bbox": {"sample_count": 620, "mean_iou": value},
                }
            }
        )
    result = runner.aggregate_summaries(summaries)
    assert result["macro_task"]["task_correct"]["mean"] == pytest.approx(0.2)
    assert result["macro_task"]["task_correct"]["sample_std"] == pytest.approx(0.1)
    assert "sample_count" not in result["bbox"]


def test_atomic_new_json_never_overwrites(tmp_path):
    path = tmp_path / "summary.json"
    runner.atomic_new_json(path, {"complete": True})
    assert json.loads(path.read_text()) == {"complete": True}
    with pytest.raises(FileExistsError):
        runner.atomic_new_json(path, {"complete": False})


def test_registration_rejects_gpu_visibility_before_file_work(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text("{}")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    with pytest.raises(PermissionError, match="CPU-only"):
        runner.load_registration(path, "wrong")


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_id", "other"),
        ("formal_seeds", [20260911]),
        ("sample_count_per_seed", runner.TOTAL - 1),
        ("new_model_forwards", 1),
        ("parameter_updates", False),
        ("holdout_allowed", True),
        ("test_based_selection", True),
    ],
)
def test_fixed_scope_drift_is_rejected(tmp_path, monkeypatch, field, value):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**runner.FIXED, field: value}))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises((ValueError, FileNotFoundError), match=field):
        runner.load_registration(path, runner.digest(path))
