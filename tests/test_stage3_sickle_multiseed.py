from scripts.aggregate_stage3_sickle_multiseed import aggregate_reports


def _report(seed: int, candidate: int = 2) -> dict:
    baseline = {
        "control_rgb": {"loss": 0.9},
        "crop_rgb": {"loss": 1.0},
        "crop_msi": {"loss": 1.0, "routing": {"normalized_entropy": 0.9}},
        "transplant_rgb": {"loss": 1.0},
        "transplant_msi": {"loss": 1.0, "routing": {"normalized_entropy": 0.9}},
    }
    drop = {
        "crop_rgb": {"loss": 1.01},
        "crop_msi": {"loss": 1.4},
        "transplant_rgb": {"loss": 1.01},
        "transplant_msi": {"loss": 1.3},
    }
    perturbation = {
        "crop_msi": {"loss": 1.2},
        "transplant_msi": {"loss": 1.2},
    }
    return {
        "seed": seed,
        "development_gate_passed": True,
        "pre_training_control_rgb": {"loss": 1.0},
        "baseline": baseline,
        "expert_identity": {
            "router_preferred_msi_expert": candidate,
            "causal_spectral_expert": candidate,
            "comparison_expert": 0,
            "specialization_score_msi_minus_rgb": [0.0, 0.0, 0.2, -0.2],
        },
        "interventions": {
            f"drop_expert_{candidate}": drop,
            "random_routing": perturbation,
            f"swap_{candidate}_0": perturbation,
        },
    }


def test_three_seed_strict_gate_passes_consistent_positive_runs() -> None:
    result = aggregate_reports([_report(1), _report(2), _report(3)], 7, 1000)

    assert result["multiseed_development_gate_passed"]
    assert result["router_candidates"] == [2, 2, 2]


def test_identity_instability_is_not_hidden_by_positive_means() -> None:
    result = aggregate_reports([_report(1), _report(2, 1), _report(3)], 7, 1000)

    assert not result["checks"]["numeric_expert_identity_stable"]
    assert not result["multiseed_development_gate_passed"]
