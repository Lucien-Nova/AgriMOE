from __future__ import annotations

import json
from pathlib import Path

from scripts import w35_accum32_horizon128_three_eighths_outputs as contract


ROOT = Path(__file__).resolve().parents[1]


def test_actual_three_eighths_delta_proposal_has_valid_train_only_lineage() -> None:
    proposal = json.loads(
        (ROOT / "outputs/w35_accum32_horizon128_three_eighths_delta_20260911_v1/output_proposal.json").read_text()
    )
    audit = json.loads(
        (ROOT / "outputs/w35_accum32_horizon128_terminal_audit_20260911_v1/audit.json").read_text()
    )
    training = json.loads(
        (ROOT / "outputs/w35_accum32_horizon128_gpu2_20260911_v1/result.json").read_text()
    )
    aliases = contract.validate_cases(proposal, audit, training)
    assert aliases == {"parent": "parent", "three_eighths_delta_followup": contract.CASE}


def test_three_eighths_delta_policy_retains_original_numeric_gates() -> None:
    policy = contract.OUTPUT_REVIEW_POLICY
    assert policy["macro"] == "strictly_greater"
    assert policy["generation"] == "nondecreasing"
    assert policy["short"] == "nondecreasing"
    assert policy["mode_drop"] == 0.02
    assert policy["dataset_drop"] == 0.03
