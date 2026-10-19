import copy
import json
from pathlib import Path

import pytest

from scripts import w35_accum32_horizon128_outputs as contract


ROOT = Path(__file__).resolve().parents[1]


def evidence():
    terminal = ROOT / "outputs/w35_accum32_horizon128_terminal_audit_20260911_v1"
    training = json.loads(
        (ROOT / "outputs/w35_accum32_horizon128_gpu2_20260911_v1/result.json").read_text()
    )
    return (
        json.loads((terminal / "output_proposal.json").read_text()),
        json.loads((terminal / "audit.json").read_text()),
        training,
    )


def test_real_terminal_evidence_registers_only_parent_and_step4():
    proposal, audit, training = evidence()
    aliases = contract.validate_cases(proposal, audit, training)
    assert [case["name"] for case in proposal["cases"]] == [
        "parent",
        "accumulation_32_horizon128_exposure_0128",
    ]
    assert aliases["accumulation_32_horizon128:ce_best"] == proposal["cases"][1]["name"]
    assert aliases["accumulation_32_horizon128:final"] == proposal["cases"][1]["name"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda proposal, audit, training: proposal["cases"].pop(),
        lambda proposal, audit, training: proposal["cases"][1].update(optimizer_updates=2),
        lambda proposal, audit, training: proposal["cases"][1]["aliases"].pop(),
        lambda proposal, audit, training: audit.update(best_exposures=64),
        lambda proposal, audit, training: training.update(development_forwards=1),
        lambda proposal, audit, training: training["arms"][
            "accumulation_32_horizon128"
        ].update(best_step=2),
    ],
)
def test_invalid_terminal_candidate_topology_is_rejected(mutation):
    values = [copy.deepcopy(value) for value in evidence()]
    mutation(*values)
    with pytest.raises(ValueError):
        contract.validate_cases(*values)


def test_output_gate_thresholds_are_unchanged():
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
    assert contract.OUTPUT_REVIEW_POLICY["mode_drop"] == 0.02
    assert contract.OUTPUT_REVIEW_POLICY["dataset_drop"] == 0.03


def test_ce_selection_requires_improved_nonregressed_terminal_event():
    proposal, _, training = evidence()
    aliases = {
        "parent": "parent",
        "accumulation_32_horizon128:ce_best": proposal["cases"][1]["name"],
        "accumulation_32_horizon128:final": proposal["cases"][1]["name"],
    }
    selected = contract.ce_selection(
        "accumulation_32_horizon128", proposal["cases"][1]["name"], aliases, training
    )
    assert selected["eligible"]
    training["arms"]["accumulation_32_horizon128"]["monitor_history"][-1][
        "regressed_modes"
    ] = ["choice"]
    assert not contract.ce_selection(
        "accumulation_32_horizon128", proposal["cases"][1]["name"], aliases, training
    )["eligible"]
