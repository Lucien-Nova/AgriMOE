"""CPU-only checks for the fixed Train-only pilot contract."""

import pytest

from scripts.run_track_b_label_free_pilot_gpu5 import paired_delta, paired_delta_for_mode


def _metric_rows():
    return [
        {"sample_id": "g1", "answer_mode": "generation", "token_f1": 0.7, "task_correct": 1.0},
        {"sample_id": "g2", "answer_mode": "generation", "token_f1": 0.3, "task_correct": 0.0},
        {"sample_id": "s1", "answer_mode": "short", "token_f1": 1.0, "task_correct": 1.0},
    ]


def test_paired_deltas_are_identity_aligned():
    parent = {"per_sample": _metric_rows()}
    candidate = {
        "per_sample": [
            {**row, "token_f1": row["token_f1"] + 0.1, "task_correct": row["task_correct"]}
            for row in _metric_rows()
        ]
    }
    assert paired_delta(candidate, parent, "token_f1") == pytest.approx(0.1)
    assert paired_delta_for_mode(candidate, parent, "generation", "token_f1") == pytest.approx(0.1)
    assert paired_delta_for_mode(candidate, parent, "short", "task_correct") == 0.0


def test_paired_delta_rejects_identity_drift():
    parent = {"per_sample": _metric_rows()}
    candidate = {"per_sample": _metric_rows()[:-1]}
    with pytest.raises(ValueError, match="IDs differ"):
        paired_delta(candidate, parent, "token_f1")
