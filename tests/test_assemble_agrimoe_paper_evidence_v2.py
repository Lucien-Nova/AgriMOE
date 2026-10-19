"""Tests for deterministic paired Development bootstrap assembly."""
from __future__ import annotations

import pytest

from scripts.assemble_agrimoe_paper_evidence_v2 import paired_task_bootstrap


def _rows(offset: float) -> list[dict]:
    return [
        {
            "id_sha256": f"id-{index}",
            "dataset": "d",
            "task": index % 2,
            "numeric_f1": min(1.0, index / 300 + offset),
        }
        for index in range(256)
    ]


def test_paired_bootstrap_is_deterministic_and_positive():
    first = paired_task_bootstrap(_rows(0.1), _rows(0.0), repeats=100, seed=7)
    second = paired_task_bootstrap(_rows(0.1), _rows(0.0), repeats=100, seed=7)
    assert first == second
    assert first["difference"] == pytest.approx(0.1)
    assert first["ci95_lower"] > 0


def test_paired_bootstrap_rejects_identity_drift():
    candidate = _rows(0.1)
    candidate[0]["id_sha256"] = "different"
    with pytest.raises(ValueError, match="IDs differ"):
        paired_task_bootstrap(candidate, _rows(0.0), repeats=10)
