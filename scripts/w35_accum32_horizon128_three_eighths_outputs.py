"""Output-screen contract for the single registered 3/8-delta follow-up."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from copy import deepcopy

from scripts import w35_accum32_horizon128_outputs as source


SCALE = 0.375
ARM = "accumulation_32_horizon128"
SOURCE_CASE = "accumulation_32_horizon128_exposure_0128"
CASE = "accumulation_32_horizon128_three_eighths_delta_exposure_0128"
OUTPUT_REVIEW_POLICY = deepcopy(source.OUTPUT_REVIEW_POLICY)
OUTPUT_REVIEW_POLICY["ce_eligibility"] = "audited_terminal_ce_best_three_eighths_delta_followup_only"
OUTPUT_REVIEW_POLICY["case_policy"] = "parent_and_single_train_monitor_selected_three_eighths_delta"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_cases(proposal, audit, training):
    require(
        audit.get("status") == "TRAIN_ACCUM32_HORIZON128_TERMINAL_AUDIT_PASS",
        "Terminal audit required",
    )
    require(
        training.get("status") == "TRAIN_ACCUM32_HORIZON128_COMPLETED",
        "Completed source training required",
    )
    require(
        proposal.get("status") == "PROPOSED_THREE_EIGHTHS_DELTA_REQUIRES_BLIND_OUTPUT_REGISTRATION",
        "Wrong 3/8-delta proposal",
    )
    require(proposal.get("scope") == "Train-only", "Train-only scope required")
    require(proposal.get("delta_scale") == SCALE, "Only the registered 3/8 delta is allowed")
    require(proposal.get("development_or_test") is False, "Development/Test source forbidden")
    for value in (proposal,):
        for key in ("model_forwards", "parameter_updates", "development_forwards", "test_forwards"):
            require(type(value.get(key)) is int and value[key] == 0, "Proposal must do zero work")
    summary = training["arms"][ARM]
    require(
        summary.get("best_step") == summary.get("optimizer_updates") == 4
        and summary.get("best_exposures") == summary.get("sample_exposures") == 128,
        "3/8 delta must descend from the audited terminal CE best",
    )
    cases = proposal.get("cases")
    require(isinstance(cases, list) and len(cases) == 2, "Exactly parent and 3/8 delta required")
    parent, candidate = cases
    require(parent.get("name") == "parent", "Parent must be first")
    require(candidate.get("name") == CASE, "Wrong 3/8-delta case")
    require(
        candidate.get("arm") == ARM
        and candidate.get("source_optimizer_updates") == 4
        and candidate.get("source_sample_exposures") == 128
        and candidate.get("delta_scale") == SCALE,
        "3/8-delta lineage differs",
    )
    identities = set()
    for case in cases:
        checkpoint = case.get("checkpoint", {})
        require(
            isinstance(checkpoint.get("path"), str)
            and bool(checkpoint["path"])
            and re.fullmatch(r"[0-9a-f]{64}", checkpoint.get("sha256", "")),
            "Every case must be SHA-bound",
        )
        require(case.get("weight_identity") not in identities, "Duplicate weight identity")
        identities.add(case["weight_identity"])
    require(
        parent["weight_identity"] == "parent:" + parent["checkpoint"]["sha256"],
        "Parent identity differs",
    )
    require(
        candidate.get("aliases") == ["three_eighths_delta_followup"],
        "3/8-delta alias differs",
    )
    return {"parent": "parent", "three_eighths_delta_followup": CASE}


def analyze_cases(metrics, proposal, audit, training):
    validate_cases(proposal, audit, training)
    names = [case["name"] for case in proposal["cases"]]
    require(set(metrics) == set(names), "Every registered case must be scored")
    rows = {name: source.original._validate_metrics(name, metrics[name]) for name in names}
    primary = {
        name: source.validate_primary_summary(metrics[name], values)
        for name, values in rows.items()
    }
    identity = [tuple(row[key] for key in source.original._IDENTITY) for row in rows["parent"]]
    require(
        all(
            [tuple(row[key] for key in source.original._IDENTITY) for row in values] == identity
            for values in rows.values()
        ),
        "Paired sample identity/order differs",
    )
    analyzed = {}
    qualified = []
    for case in proposal["cases"]:
        name = case["name"]
        difference = source.original.primary_difference(primary[name], primary["parent"])
        screen = source.original.output_screen(difference)
        eligible = name == CASE
        ready = eligible and screen["output_screen_pass"]
        analyzed[name] = {
            "identity": deepcopy(case),
            "primary": deepcopy(primary[name]),
            "vs_parent": difference,
            "paired_vs_parent": source.original.paired_scores(rows["parent"], rows[name]),
            "three_eighths_delta_selected_eligible": eligible,
            "ce_selected_eligible": eligible,
            "screen": screen,
            "candidate_ready_for_development_registration": ready,
        }
        if ready:
            qualified.append(name)
    ranking = sorted(
        qualified,
        key=lambda name: (
            -analyzed[name]["primary"]["macro_dataset_task"],
            -analyzed[name]["primary"]["answer_mode"]["short"],
            -analyzed[name]["primary"]["answer_mode"]["generation"],
        ),
    )
    return {
        "output_review_policy": deepcopy(OUTPUT_REVIEW_POLICY),
        "primary_definition": source.original.PRIMARY_DEFINITION,
        "scope": "historical_Train_monitor_not_independent",
        "sample_count": 332,
        "dataset_task_count": 22,
        "cases": analyzed,
        "qualified_candidates": qualified,
        "candidate_ranking": ranking,
        "candidates_for_development_registration": ranking[:1],
        "automatic_promotion": False,
        "automatic_training": False,
        "final_development_gate": False,
    }
