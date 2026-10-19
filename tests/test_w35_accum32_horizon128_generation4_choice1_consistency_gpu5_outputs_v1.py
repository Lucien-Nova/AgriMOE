import copy

import pytest

from scripts import (
    w35_accum32_horizon128_generation4_choice1_consistency_gpu5_outputs_v1 as contract,
)


def evidence(best=2):
    arm = contract.ARMS[0]
    candidate = f"{arm}_exposure_{best * 32:04d}"
    checkpoint = {"path": f"/tmp/{candidate}.pt", "sha256": "a" * 64}
    training = {
        "status": "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_COMPLETED",
        "config_sha256": contract.TRAIN_SHA,
        "development_forwards": 0,
        "test_forwards": 0,
        "arms": {
            arm: {
                "best_step": best,
                "optimizer_updates": 4,
                "best_exposures": best * 32,
                "sample_exposures": 128,
                "engineering_checks_passed": True,
                "monitor_candidate_available": True,
                "snapshots": [
                    {"step": 0, "path": "/tmp/step0.pt", "sha256": "0" * 64},
                    {
                        "step": 2,
                        "path": checkpoint["path"] if best == 2 else "/tmp/step2.pt",
                        "sha256": checkpoint["sha256"] if best == 2 else "2" * 64,
                    },
                    {
                        "step": 4,
                        "path": checkpoint["path"] if best == 4 else "/tmp/step4.pt",
                        "sha256": checkpoint["sha256"] if best == 4 else "4" * 64,
                    },
                ],
                "monitor_history": [
                    {"step": 0, "exposures": 0, "parent_reference": True},
                    {
                        "step": 2,
                        "exposures": 64,
                        "improved": best == 2,
                        "global_regression": False,
                        "regressed_modes": [],
                    },
                    {
                        "step": 4,
                        "exposures": 128,
                        "improved": best == 4,
                        "global_regression": False,
                        "regressed_modes": [],
                    },
                ],
            }
        },
    }
    zero = {
        "new_model_forwards": 0,
        "parameter_updates": 0,
        "development_forwards": 0,
        "test_forwards": 0,
    }
    audit = {
        "status": (
            "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_GPU5_TERMINAL_AUDIT_PASS"
        ),
        "scope": "Train-only",
        "config_sha256": contract.TRAIN_SHA,
        "automatic_promotion": False,
        "best_step": best,
        "best_exposures": best * 32,
        "terminal_ce_candidate": candidate,
        "candidate_weight_identity": "identity",
        **zero,
    }
    proposal = {
        "status": "PROPOSED_REQUIRES_BLIND_OUTPUT_REGISTRATION",
        "scope": "Train-only",
        "automatic_promotion": False,
        "development_or_test": False,
        "cases": [
            {
                "name": "parent",
                "checkpoint": {"path": "/tmp/parent.pt", "sha256": "b" * 64},
                "aliases": ["parent"],
                "weight_identity": "parent:" + "b" * 64,
            },
            {
                "name": candidate,
                "checkpoint": checkpoint,
                "arm": arm,
                "optimizer_updates": best,
                "sample_exposures": best * 32,
                "aliases": [f"{arm}:ce_best"],
                "weight_identity": "identity",
            },
        ],
        **zero,
    }
    return proposal, audit, training


@pytest.mark.parametrize("best", [2, 4])
def test_only_real_nonparent_ce_best_is_registered(best):
    proposal, audit, training = evidence(best)
    aliases = contract.validate_cases(proposal, audit, training)
    arm = contract.ARMS[0]
    assert aliases[f"{arm}:ce_best"] == proposal["cases"][1]["name"]
    assert contract.ce_selection(arm, proposal["cases"][1]["name"], aliases, training)["eligible"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p, a, t: p["cases"][1].update(optimizer_updates=4),
        lambda p, a, t: p["cases"][1]["aliases"].append(f"{contract.ARMS[0]}:final"),
        lambda p, a, t: a.update(best_exposures=128),
        lambda p, a, t: t.update(development_forwards=1),
        lambda p, a, t: t["arms"][contract.ARMS[0]].update(best_step=0),
    ],
)
def test_non_ce_or_scope_drift_is_rejected(mutation):
    values = [copy.deepcopy(value) for value in evidence(2)]
    mutation(*values)
    with pytest.raises((KeyError, ValueError)):
        contract.validate_cases(*values)


def test_step0_has_no_output_candidate():
    proposal, audit, training = evidence(2)
    training["arms"][contract.ARMS[0]]["best_step"] = 0
    proposal["status"] = "NO_CE_CANDIDATE"
    proposal["cases"] = proposal["cases"][:1]
    audit["terminal_ce_candidate"] = None
    with pytest.raises(ValueError):
        contract.validate_cases(proposal, audit, training)


def test_output_gate_thresholds_are_identical_to_frozen_source():
    assert {
        key: value
        for key, value in contract.OUTPUT_REVIEW_POLICY.items()
        if key not in {"ce_eligibility", "case_policy", "winner_policy"}
    } == {
        key: value
        for key, value in contract.original.OUTPUT_REVIEW_POLICY.items()
        if key != "ce_eligibility"
    }
    assert contract.OUTPUT_REVIEW_POLICY["macro"] == "strictly_greater"
    assert contract.OUTPUT_REVIEW_POLICY["generation"] == "nondecreasing"
    assert contract.OUTPUT_REVIEW_POLICY["short"] == "nondecreasing"
    assert contract.OUTPUT_REVIEW_POLICY["mode_drop"] == 0.02
    assert contract.OUTPUT_REVIEW_POLICY["dataset_drop"] == 0.03
