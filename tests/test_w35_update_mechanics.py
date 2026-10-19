import copy

import pytest
import torch

from scripts.audit_w35_update_mechanics import analyze_updates, delta_by_role


def example():
    sample = {
        "sample_id": "one",
        "answer_mode": "short",
        "mode_weight": 1.5,
        "used_candidate_ranking": 1,
        "gold_ce": 2.0,
        "ranking_loss": 1.0,
        "stage2_contribution": 0.2,
        "moe_contribution": 0.1,
        "optimized_total": 2.7,
        "native_prefix_truncated": 0,
    }
    return [
        {
            "step": 1,
            "samples": [sample],
            "learning_rates": {"a": 0.01},
            "role_gradient_norms_before_clip": {"a": 3.0, "b": 4.0},
            "total_grad_norm_before_clip": 5.0,
            "clip_applied": True,
            "optimized_mean_loss": 2.7,
        }
    ]


def test_replays_components_and_disjoint_role_energy():
    result = analyze_updates(example(), 1, ["one"], {"a": 0.01})
    assert result["clipped_updates"] == 1
    assert result["mean_per_update_role_gradient_energy_share"] == {"a": 0.36, "b": 0.64}
    assert result["by_mode"]["short"]["mean_weighted_loss_components"] == {
        "gold": 1.5,
        "ranking": 0.75,
        "stage2": 0.30000000000000004,
        "moe": 0.15000000000000002,
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("step", 2),
        ("clip_applied", False),
        ("total_grad_norm_before_clip", 7.0),
        ("total_grad_norm_before_clip", float("nan")),
        ("optimized_mean_loss", 10.0),
        ("learning_rates", {"a": 1.0}),
    ],
)
def test_rejects_corrupt_update(field, value):
    rows = example()
    rows[0][field] = value
    with pytest.raises(ValueError):
        analyze_updates(rows, 1, ["one"], {"a": 0.01})


@pytest.mark.parametrize(
    "field,value",
    [
        ("mode_weight", 1.0),
        ("optimized_total", 3.0),
        ("used_candidate_ranking", 0),
        ("used_candidate_ranking", 2),
        ("gold_ce", float("inf")),
    ],
)
def test_rejects_corrupt_sample(field, value):
    rows = example()
    rows[0]["samples"][0][field] = value
    with pytest.raises(ValueError):
        analyze_updates(rows, 1, ["one"], {"a": 0.01})


def test_exposure_order_is_not_a_set():
    rows = example()
    other = copy.deepcopy(rows[0]["samples"][0])
    other["sample_id"] = "two"
    rows[0]["samples"].append(other)
    with pytest.raises(ValueError, match="order"):
        analyze_updates(rows, 2, ["two", "one"], {"a": 0.01})


def test_endpoint_norms_measure_actual_delta_not_gradient():
    a = {"a": torch.tensor([3.0, 4.0]), "b": torch.zeros(2)}
    b = {"a": torch.tensor([6.0, 8.0]), "b": torch.ones(2)}
    result = delta_by_role(a, b, lambda name: name)
    assert result["a"]["relative_l2_delta"] == 1.0
    assert result["b"]["relative_l2_delta"] is None
    assert result["b"]["delta_rms"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "after",
    [
        {},
        {"a": torch.ones(3)},
        {"a": torch.ones(2, dtype=torch.float64)},
        {"a": torch.full((2,), float("nan"))},
    ],
)
def test_endpoint_drift_rejected(after):
    with pytest.raises(ValueError):
        delta_by_role({"a": torch.ones(2)}, after, lambda name: name)
