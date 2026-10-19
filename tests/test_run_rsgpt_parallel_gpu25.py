
import pytest

from scripts.run_rsgpt_parallel_gpu25 import validate_range_rows


def records(n=5):
    return [{"dataset": "d", "split": "s", "question_id": str(i)} for i in range(n)]


def rows(start, end, checkpoint="ckpt"):
    return [
        {
            "dataset": "d",
            "split": "s",
            "question_id": str(i),
            "model_id": "rsgpt_reproduction_track_b",
            "checkpoint_sha256": checkpoint,
            "prediction": "x",
        }
        for i in range(start, end)
    ]


def test_disjoint_range_validation_accepts_exact_suffix():
    validate_range_rows(rows(2, 5), records(), 2, "ckpt")


def test_range_identity_checkpoint_and_reference_drift_fail_closed():
    value = rows(2, 5)
    value[0]["question_id"] = "wrong"
    with pytest.raises(ValueError, match="identity"):
        validate_range_rows(value, records(), 2, "ckpt")
    value = rows(2, 5)
    value[0]["checkpoint_sha256"] = "other"
    with pytest.raises(ValueError, match="checkpoint"):
        validate_range_rows(value, records(), 2, "ckpt")
    value = rows(2, 5)
    value[0]["answer"] = "secret"
    with pytest.raises(PermissionError, match="reference"):
        validate_range_rows(value, records(), 2, "ckpt")


def test_out_of_bounds_range_is_rejected():
    with pytest.raises(ValueError, match="exceeds"):
        validate_range_rows(rows(3, 6), records(), 3, "ckpt")
