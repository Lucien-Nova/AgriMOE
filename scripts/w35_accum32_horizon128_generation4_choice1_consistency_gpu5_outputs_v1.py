"""Train-monitor output contract for the horizon-128 generation-4/choice-1-consistency treatment."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from copy import deepcopy

from scripts import w35_equal_exposure_report as original
from scripts.w35_accum32_horizon128_generation4_choice1_consistency import (
    ACCUMULATION,
    ARMS,
    CHECK_EXPOSURES,
)

TRAIN_SHA = "3945828afdb5b0fe47ddb59dc235d983d5a0f4d494157cfb7d4626ec86e90439"
OUTPUT_REVIEW_POLICY = deepcopy(original.OUTPUT_REVIEW_POLICY)
OUTPUT_REVIEW_POLICY["ce_eligibility"] = (
    "generation4_choice1_consistency_single_arm_audited_ce_best_only"
)
OUTPUT_REVIEW_POLICY["case_policy"] = "parent_and_single_generation4_choice1_consistency_ce_best"
OUTPUT_REVIEW_POLICY["winner_policy"] = "macro_dataset_task_desc,short_desc,generation_f1_desc"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_cases(proposal, audit, training):
    """Validate the audited parent plus the single terminal CE-best candidate."""

    require(
        audit.get("status")
        == "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_GPU5_TERMINAL_AUDIT_PASS",
        "Terminal audit required",
    )
    require(audit.get("config_sha256") == TRAIN_SHA, "Wrong audited training")
    require(training.get("config_sha256") == TRAIN_SHA, "Wrong training result")
    require(
        training.get("status")
        == "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_COMPLETED",
        "Training not complete",
    )
    for key in ("development_forwards", "test_forwards"):
        require(type(training.get(key)) is int and training[key] == 0, "Training scope differs")
    require(
        proposal.get("status") == "PROPOSED_REQUIRES_BLIND_OUTPUT_REGISTRATION",
        "Wrong proposal",
    )
    for value in (audit, proposal):
        require(value.get("scope") == "Train-only", "Train-only scope required")
        require(value.get("automatic_promotion") is False, "Automatic promotion forbidden")
        for key in (
            "new_model_forwards",
            "parameter_updates",
            "development_forwards",
            "test_forwards",
        ):
            require(type(value.get(key)) is int and value[key] == 0, "Audit must do zero new work")
    require(proposal.get("development_or_test") is False, "Development/Test outputs forbidden")

    arm = ARMS[0]
    summary = training["arms"][arm]
    best, final = summary["best_step"], summary["optimizer_updates"]
    accumulation = ACCUMULATION[arm]
    require(best in (2, 4) and final == 4, "Only an audited non-parent CE best is eligible")
    require(
        summary["best_exposures"] == best * accumulation
        and summary["sample_exposures"] == final * accumulation == 128,
        "Best/final exposure accounting differs",
    )
    candidate_name = f"{arm}_exposure_{best * accumulation:04d}"
    require(
        audit.get("best_step") == best
        and audit.get("best_exposures") == best * accumulation
        and audit.get("terminal_ce_candidate") == candidate_name,
        "Audited CE selection differs",
    )
    expected = {
        "parent": (None, 0),
        f"{arm}:ce_best": (arm, best),
    }
    cases = proposal.get("cases")
    require(isinstance(cases, list) and len(cases) == 2, "Exactly parent and candidate required")
    require(cases[0].get("name") == "parent", "Parent must be first")
    names, weights, aliases = set(), set(), {}
    for case in cases:
        name, identity = case["name"], case["weight_identity"]
        require(name not in names and identity not in weights, "Duplicate name or weight identity")
        names.add(name)
        weights.add(identity)
        checkpoint = case["checkpoint"]
        require(
            isinstance(checkpoint.get("path"), str)
            and bool(checkpoint["path"])
            and re.fullmatch(r"[0-9a-f]{64}", checkpoint.get("sha256", "")),
            "Checkpoint must be SHA-bound",
        )
        if name == "parent":
            require(identity == "parent:" + checkpoint["sha256"], "Parent identity differs")
        else:
            require(case.get("arm") == arm, "Candidate arm differs")
            require(
                case.get("optimizer_updates") == best
                and case.get("sample_exposures") == best * accumulation
                and name == candidate_name,
                "Only the audited CE-best case is allowed",
            )
            require(
                identity == audit["candidate_weight_identity"],
                "Candidate tensor identity differs",
            )
            snapshots = [item for item in summary["snapshots"] if item["step"] == best]
            require(
                len(snapshots) == 1
                and checkpoint == {"path": snapshots[0]["path"], "sha256": snapshots[0]["sha256"]},
                "Candidate checkpoint differs from terminal snapshot",
            )
        require(isinstance(case["aliases"], list) and case["aliases"], "Aliases required")
        for alias in case["aliases"]:
            require(alias in expected and alias not in aliases, "Unexpected or duplicate alias")
            _, alias_step = expected[alias]
            require((name == "parent") == (alias_step == 0), "Parent alias mismatch")
            aliases[alias] = name
    require(set(aliases) == set(expected), "Missing parent/CE-best alias")
    return aliases


def ce_selection(arm, name, aliases, training):
    summary = training["arms"][arm]
    step = summary["best_step"]
    matches = [item for item in summary["monitor_history"] if item.get("step") == step]
    event = matches[0] if len(matches) == 1 else {}
    criteria = {
        "non_parent": name != "parent" and step > 0,
        "ce_best_alias": aliases[f"{arm}:ce_best"] == name,
        "registered_boundary": step * ACCUMULATION[arm] in CHECK_EXPOSURES,
        "engineering_checks_passed": summary.get("engineering_checks_passed") is True,
        "monitor_candidate_available": summary.get("monitor_candidate_available") is True,
        "selected_history_exposures_match": event.get("exposures") == step * ACCUMULATION[arm],
        "selected_history_improved": event.get("improved") is True,
        "selected_history_no_regression": event.get("global_regression") is False
        and event.get("regressed_modes") == [],
    }
    return {"eligible": all(criteria.values()), "criteria": criteria, "best_step": step}


def validate_primary_summary(metrics, rows):
    grouped = {key: defaultdict(list) for key in ("dataset_task", "answer_mode", "dataset")}
    values = []
    for row in rows:
        value = row["token_f1"] if row["answer_mode"] == "generation" else row["task_correct"]
        values.append(value)
        grouped["dataset_task"][f"{row['dataset']}::{row['task_category']}"].append(value)
        grouped["answer_mode"][row["answer_mode"]].append(value)
        grouped["dataset"][row["dataset"]].append(value)
    expected = {
        key: {name: math.fsum(group) / len(group) for name, group in groups.items()}
        for key, groups in grouped.items()
    }
    expected.update(
        micro=math.fsum(values) / len(values),
        macro_dataset_task=math.fsum(expected["dataset_task"].values())
        / len(expected["dataset_task"]),
        macro_answer_mode=math.fsum(expected["answer_mode"].values())
        / len(expected["answer_mode"]),
    )
    for key, wanted in expected.items():
        actual = metrics["primary"].get(key)
        pairs = [(actual, wanted)]
        if isinstance(wanted, dict):
            require(
                isinstance(actual, dict) and set(actual) == set(wanted), "Primary groups differ"
            )
            pairs = [(actual[name], value) for name, value in wanted.items()]
        require(
            all(
                original._finite_number(actual_value)
                and math.isclose(actual_value, wanted_value, rel_tol=1e-12, abs_tol=1e-12)
                for actual_value, wanted_value in pairs
            ),
            "Primary summary does not reproduce per-sample scores",
        )
    return {**metrics["primary"], **expected}


def _winner_key(name, analyzed):
    case = analyzed[name]
    primary = case["primary"]
    identity = case["identity"]
    return (
        -primary["macro_dataset_task"],
        -primary["answer_mode"]["short"],
        -primary["answer_mode"]["generation"],
        identity["sample_exposures"],
        ARMS.index(identity["arm"]),
    )


def analyze_cases(metrics, proposal, audit, training):
    aliases = validate_cases(proposal, audit, training)
    cases = proposal["cases"]
    names = [case["name"] for case in cases]
    require(set(metrics) == set(names), "Every registered case must be scored")
    rows = {name: original._validate_metrics(name, metrics[name]) for name in names}
    primary = {
        name: validate_primary_summary(metrics[name], values) for name, values in rows.items()
    }
    identity = [tuple(row[key] for key in original._IDENTITY) for row in rows["parent"]]
    require(
        all(
            [tuple(row[key] for key in original._IDENTITY) for row in values] == identity
            for values in rows.values()
        ),
        "Paired sample identity/order differs",
    )
    analyzed, qualified = {}, []
    for case in cases:
        name = case["name"]
        difference = original.primary_difference(primary[name], primary["parent"])
        screen = original.output_screen(difference)
        selections = {arm: ce_selection(arm, name, aliases, training) for arm in ARMS}
        eligible = any(selection["eligible"] for selection in selections.values())
        ready = eligible and screen["output_screen_pass"]
        analyzed[name] = {
            "identity": deepcopy(case),
            "primary": deepcopy(primary[name]),
            "vs_parent": difference,
            "paired_vs_parent": original.paired_scores(rows["parent"], rows[name]),
            "screen": screen,
            "ce_selection_by_arm": selections,
            "ce_selected_eligible": eligible,
            "candidate_ready_for_development_registration": ready,
        }
        if ready:
            qualified.append(name)
    ranking = sorted(qualified, key=lambda name: _winner_key(name, analyzed))
    return {
        "output_review_policy": deepcopy(OUTPUT_REVIEW_POLICY),
        "primary_definition": original.PRIMARY_DEFINITION,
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
