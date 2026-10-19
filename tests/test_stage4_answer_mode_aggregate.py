from __future__ import annotations

import pytest

from scripts.aggregate_stage4_answer_mode_formal import aggregate_tree


def test_aggregate_tree_reports_sample_statistics() -> None:
    result = aggregate_tree([{"micro": {"token_f1": value}} for value in (0.2, 0.4, 0.6)])
    assert result["micro"]["token_f1"]["mean"] == pytest.approx(0.4)
    assert result["micro"]["token_f1"]["sample_std"] == pytest.approx(0.2)


def test_aggregate_tree_rejects_schema_mismatch() -> None:
    with pytest.raises(ValueError, match="schema mismatch"):
        aggregate_tree([{"micro": {"token_f1": 0.2}}, {"micro": {"accuracy": 0.3}}])
