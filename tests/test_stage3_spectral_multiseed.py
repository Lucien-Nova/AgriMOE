import numpy as np
import pytest

from scripts.aggregate_stage3_spectral_multiseed import aggregate, bootstrap_mean_ci


def _run(seed: int, expert: int, specificity: float) -> dict:
    return {
        "seed": seed,
        "router_preferred_msi_expert": expert,
        "causal_spectral_expert": expert,
        "router_matches_causal": True,
        "development_gate_passed": True,
        "formal_single_expert_gate_passed": True,
        "drop_msi_minus_rgb_delta": specificity,
        "random_msi_loss_delta": 0.2,
        "swap_msi_loss_delta": 0.1,
        "msi_routing_entropy": 0.9,
    }


def test_bootstrap_mean_ci_is_deterministic() -> None:
    values = np.asarray([0.1, 0.2, 0.3])
    first = bootstrap_mean_ci(values, samples=1_000, seed=7)
    second = bootstrap_mean_ci(values, samples=1_000, seed=7)
    assert first == second


def test_aggregate_passes_stable_positive_protocol() -> None:
    report = aggregate(
        [_run(1, 0, 0.1), _run(2, 0, 0.2), _run(3, 0, 0.3)],
        bootstrap_samples=10_000,
        bootstrap_seed=9,
    )
    assert report["identity"]["within_seed_match_rate"] == 1.0
    assert report["checks"]["spectral_specificity_ci_excludes_zero"]
    assert report["multiseed_stability_gate_passed"]


def test_aggregate_fails_when_identity_and_effect_are_unstable() -> None:
    first = _run(1, 0, 0.1)
    second = _run(2, 1, -0.1)
    second["router_matches_causal"] = False
    second["formal_single_expert_gate_passed"] = False
    second["random_msi_loss_delta"] = -0.2
    report = aggregate(
        [first, second], bootstrap_samples=10_000, bootstrap_seed=9
    )
    assert not report["identity"]["all_router_match_causal"]
    assert not report["checks"]["random_routing_increases_msi_loss_every_seed"]
    assert not report["multiseed_stability_gate_passed"]


def test_aggregate_rejects_duplicate_seed_ids() -> None:
    with pytest.raises(ValueError, match="unique"):
        aggregate([_run(1, 0, 0.1), _run(1, 0, 0.2)], 100, 1)
