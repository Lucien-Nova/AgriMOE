from scripts.evaluate_stage3_whu_honghu_external_gate import build_checks, identify_experts


def synthetic_results():
    """Create four experts where Expert 2 is both routing-preferred and causally specific."""

    baseline = {
        "control_rgb": {"loss": 1.0},
        "honghu_rgb": {
            "loss": 2.0,
            "routing": {"expert_load": [0.1, 0.4, 0.3, 0.2]},
        },
        "honghu_hsi": {
            "loss": 2.0,
            "routing": {
                "expert_load": [0.1, 0.2, 0.6, 0.1],
                "normalized_entropy": 0.8,
            },
        },
    }
    rgb_damage = [0.0, 0.1, 0.1, 0.0]
    hsi_damage = [0.0, 0.1, 0.4, -0.1]
    zeroed = {
        index: {
            "honghu_rgb": {"loss": baseline["honghu_rgb"]["loss"] + rgb_damage[index]},
            "honghu_hsi": {"loss": baseline["honghu_hsi"]["loss"] + hsi_damage[index]},
        }
        for index in range(4)
    }
    return baseline, zeroed


def test_honghu_identity_keeps_router_and_causal_selection_independent():
    baseline, zeroed = synthetic_results()

    identity = identify_experts(baseline, zeroed)

    assert identity["router_candidate"] == 2
    assert identity["causal_hsi_expert"] == 2
    assert identity["comparison_expert"] == 3
    assert identity["hsi_minus_rgb_causal_specificity"][2] > 0


def test_honghu_gate_requires_every_pre_registered_intervention():
    baseline, zeroed = synthetic_results()
    identity = identify_experts(baseline, zeroed)
    random_routing = {"honghu_hsi": {"loss": 2.2}}
    swapped = {"honghu_hsi": {"loss": 2.1}}

    checks = build_checks(
        baseline,
        zeroed,
        random_routing,
        swapped,
        identity,
        pre_training_control={"loss": 1.0},
    )
    assert all(checks.values())

    # An improving random intervention must fail the strict causal gate.
    random_routing["honghu_hsi"]["loss"] = 1.9
    checks = build_checks(
        baseline,
        zeroed,
        random_routing,
        swapped,
        identity,
        pre_training_control={"loss": 1.0},
    )
    assert not checks["random_routing_increases_hsi_loss"]


def test_gate_helpers_support_a_sealed_scene_prefix():
    baseline, zeroed = synthetic_results()
    renamed_baseline = {
        key.replace("honghu", "hanchuan"): value for key, value in baseline.items()
    }
    renamed_zeroed = {
        index: {
            key.replace("honghu", "hanchuan"): value for key, value in domains.items()
        }
        for index, domains in zeroed.items()
    }

    identity = identify_experts(
        renamed_baseline, renamed_zeroed, domain_prefix="hanchuan"
    )

    assert identity["router_candidate"] == 2
    assert identity["causal_hsi_expert"] == 2
