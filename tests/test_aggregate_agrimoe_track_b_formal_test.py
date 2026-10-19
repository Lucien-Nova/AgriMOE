from __future__ import annotations

import pytest

from scripts.aggregate_agrimoe_track_b_formal_test import _aggregate


def test_aggregate_rejects_different_frozen_metric_counts() -> None:
    with pytest.raises(ValueError, match="non-identical frozen count"):
        _aggregate([{"sample_count": 10}, {"sample_count": 11}])


def test_aggregate_allows_seed_dependent_routing_counts() -> None:
    aggregate = _aggregate(
        [
            {"sample_count": 10, "expert_load": [0.2, 0.8]},
            {"sample_count": 12, "expert_load": [0.4, 0.6]},
        ],
        require_identical_counts=False,
    )

    assert aggregate["sample_count"] == {
        "mean": pytest.approx(11.0),
        "std": pytest.approx(2**0.5),
    }
    assert aggregate["expert_load"]["mean"] == pytest.approx([0.3, 0.7])

