from __future__ import annotations

import torch

from scripts import materialize_w35_accum32_horizon128_half_delta_v1 as half


def test_interpolate_states_materializes_exact_half_step() -> None:
    parent = {"a": torch.tensor([1.0, 3.0]), "b": torch.tensor([-2.0])}
    candidate = {"a": torch.tensor([5.0, -1.0]), "b": torch.tensor([4.0])}
    result = half.interpolate_states(parent, candidate, 0.5)
    torch.testing.assert_close(result["a"], torch.tensor([3.0, 1.0]), rtol=0, atol=0)
    torch.testing.assert_close(result["b"], torch.tensor([1.0]), rtol=0, atol=0)


def test_interpolate_states_rejects_non_floating_or_misaligned_roster() -> None:
    try:
        half.interpolate_states({"a": torch.tensor([1])}, {"a": torch.tensor([2])}, 0.5)
    except ValueError as error:
        assert "Incompatible" in str(error)
    else:
        raise AssertionError("integer tensors must be rejected")
    try:
        half.interpolate_states({"a": torch.tensor([1.0])}, {"b": torch.tensor([2.0])}, 0.5)
    except ValueError as error:
        assert "contract" in str(error)
    else:
        raise AssertionError("different tensor rosters must be rejected")


def test_projected_structured_decisions_uses_only_saved_score_endpoints(monkeypatch) -> None:
    rows = [
        {
            "sample_id": "x",
            "dataset": "d",
            "task_category": "t",
            "answer_mode": "numeric",
            "reference": "1",
            "prediction": "0",
            "candidates": ["0", "1"],
            "candidate_scores": [0.0, -1.0],
            "options": [],
            "valid_letters": [],
        }
    ]
    candidate = [{**rows[0], "prediction": "1", "candidate_scores": [-2.0, 0.0]}]
    result = half.projected_structured_decisions(rows, candidate, 0.5)
    assert result["candidate_score_rows"] == 1
    assert result["transition_count"] == 1
    assert result["effects"] == {"numeric::improved": 1}
