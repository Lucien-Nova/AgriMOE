"""Train-only output contract for the separately audited role-clipping experiment.

Pure in-memory checks; callers must bind/recheck the terminal audit, training result,
proposed cases and actual tensor identities before using this reporting adapter.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from copy import deepcopy

from scripts import w35_equal_exposure_report as original
from scripts.w35_role_clip_v2 import ARMS, CHECK_EXPOSURES, common_exposure_snapshots

TRAIN_SHA = "4ee3ffea2c31d98efe1b3c0fd9e5484b89e15890ae54ac16321c59115bffb691"
OUTPUT_REVIEW_POLICY = deepcopy(original.OUTPUT_REVIEW_POLICY)
OUTPUT_REVIEW_POLICY["case_policy"] = "parent_all_common_and_each_ce_best_final_identity_dedup"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_cases(proposal, audit, training):
    """Validate topology and CE identity, not file hashes or tensor equality."""
    require(audit.get("status") == "TRAIN_ROLE_CLIP_TERMINAL_AUDIT_PASS", "Terminal audit required")
    require(audit.get("training_config_sha256") == TRAIN_SHA, "Wrong audited training")
    require(training.get("config_sha256") == TRAIN_SHA, "Wrong training result")
    require(
        training.get("status") == "TRAIN_ROLE_CLIP_CONTROLLED_COMPLETED", "Training not complete"
    )
    for key in ("development_forwards", "test_forwards"):
        require(type(training.get(key)) is int and training[key] == 0, "Training scope differs")
    require(
        proposal.get("status") == "PROPOSED_REQUIRES_BLIND_OUTPUT_REGISTRATION", "Wrong proposal"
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
    summaries = training["arms"]
    common = common_exposure_snapshots(summaries)
    require(
        common
        == proposal["common_exposures"]
        == audit["common_exposures"]
        == training["common_exposures"],
        "Common exposures differ",
    )
    expected = {"parent": (None, 0)}
    for exposure in common:
        for arm in ARMS:
            expected[f"{arm}:common:{exposure}"] = (arm, exposure // 4)
    for arm in ARMS:
        summary = summaries[arm]
        best, final = summary["best_step"], summary["optimizer_updates"]
        require(
            type(best) is int and type(final) is int and 0 <= best <= final, "Invalid terminal step"
        )
        require(
            final * 4 in CHECK_EXPOSURES and (best == 0 or best * 4 in CHECK_EXPOSURES),
            "Unregistered terminal boundary",
        )
        require(
            summary["best_exposures"] == best * 4 and summary["sample_exposures"] == final * 4,
            "Exposure accounting differs",
        )
        evidence = audit["arms"][arm]
        require(
            evidence["optimizer_updates"] == final
            and evidence["sample_exposures"] == final * 4
            and evidence["ce_best_exposures"] == best * 4,
            "Audited CE selection differs",
        )
        expected[f"{arm}:ce_best"] = (arm, best)
        expected[f"{arm}:final"] = (arm, final)
    cases = proposal["cases"]
    require(isinstance(cases, list) and 1 < len(cases) <= 11, "Invalid number of output cases")
    require(cases[0]["name"] == "parent", "Parent must be first")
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
            require(identity == "parent:" + checkpoint["sha256"], "Parent weight identity differs")
        else:
            arm, step = case["arm"], case["optimizer_updates"]
            require(
                arm in ARMS and type(step) is int and step * 4 in CHECK_EXPOSURES,
                "Invalid case arm/step",
            )
            require(
                case["sample_exposures"] == step * 4 and name == f"{arm}_exposure_{step * 4:04d}",
                "Case identity differs",
            )
            require(re.fullmatch(r"[0-9a-f]{64}", identity), "Tensor state digest required")
            snapshots = [s for s in summaries[arm]["snapshots"] if s["step"] == step]
            require(
                len(snapshots) == 1
                and checkpoint == {"path": snapshots[0]["path"], "sha256": snapshots[0]["sha256"]},
                "Case checkpoint differs from actual training snapshot",
            )
        require(isinstance(case["aliases"], list) and case["aliases"], "Case aliases required")
        for alias in case["aliases"]:
            require(
                alias in expected and alias not in aliases, "Duplicate or unexpected case alias"
            )
            _, alias_step = expected[alias]
            require((name == "parent") == (alias_step == 0), "Parent/updated alias mismatch")
            aliases[alias] = name
    require(set(aliases) == set(expected), "Missing common, CE-best or final outputs")
    # Cross-arm/step duplicate weights are allowed only after caller tensor verification.
    return aliases


def ce_selection(arm, name, aliases, training, common):
    summary = training["arms"][arm]
    step = summary["best_step"]
    matches = [e for e in summary["monitor_history"] if e.get("step") == step]
    event = matches[0] if len(matches) == 1 else {}
    criteria = {
        "non_parent": name != "parent" and step > 0,
        "final_ce_best_alias": aliases[f"{arm}:ce_best"] == name,
        "common_exposure": step * 4 in common,
        "engineering_checks_passed": summary.get("engineering_checks_passed") is True,
        "monitor_candidate_available": summary.get("monitor_candidate_available") is True,
        "selected_history_exposures_match": event.get("exposures") == step * 4,
        "selected_history_improved": event.get("improved") is True,
        "selected_history_no_regression": event.get("global_regression") is False
        and event.get("regressed_modes") == [],
    }
    return {"eligible": all(criteria.values()), "criteria": criteria, "best_step": step}


def validate_primary_summary(metrics, rows):
    """Independently reproduce the existing task/mode primary means, not scores."""
    grouped = {key: defaultdict(list) for key in ("dataset_task", "answer_mode", "dataset")}
    values = []
    for row in rows:
        value = row["token_f1"] if row["answer_mode"] == "generation" else row["task_correct"]
        values.append(value)
        grouped["dataset_task"][f"{row['dataset']}::{row['task_category']}"].append(value)
        grouped["answer_mode"][row["answer_mode"]].append(value)
        grouped["dataset"][row["dataset"]].append(value)
    expected = {
        key: {name: math.fsum(v) / len(v) for name, v in groups.items()}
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
                original._finite_number(a) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                for a, b in pairs
            ),
            "Primary summary does not reproduce per-sample scores",
        )
    return {**metrics["primary"], **expected}


def analyze_cases(metrics, proposal, audit, training):
    aliases = validate_cases(proposal, audit, training)
    cases = proposal["cases"]
    names = [c["name"] for c in cases]
    require(set(metrics) == set(names), "Every registered case must be fully scored")
    rows = {name: original._validate_metrics(name, metrics[name]) for name in names}
    primary = {
        name: validate_primary_summary(metrics[name], values) for name, values in rows.items()
    }
    identity = [tuple(r[k] for k in original._IDENTITY) for r in rows["parent"]]
    require(
        all(
            [tuple(r[k] for k in original._IDENTITY) for r in values] == identity
            for values in rows.values()
        ),
        "Paired sample identity/order differs",
    )
    analyzed, candidates = {}, []
    for case in cases:
        name = case["name"]
        difference = original.primary_difference(primary[name], primary["parent"])
        screen = original.output_screen(difference)
        selections = {
            arm: ce_selection(arm, name, aliases, training, proposal["common_exposures"])
            for arm in ARMS
        }
        eligible = any(s["eligible"] for s in selections.values())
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
            candidates.append(name)
    pairs = {}
    for exposure in proposal["common_exposures"]:
        control, candidate = (aliases[f"{arm}:common:{exposure}"] for arm in ARMS)
        pairs[exposure] = {
            "control": control,
            "candidate": candidate,
            "difference": original.primary_difference(primary[candidate], primary[control]),
            "paired_scores": original.paired_scores(rows[control], rows[candidate]),
        }
    return {
        "output_review_policy": deepcopy(OUTPUT_REVIEW_POLICY),
        "primary_definition": original.PRIMARY_DEFINITION,
        "primary_recomputation": "same definition; math.fsum means; source checked within 1e-12; "
        "all screening uses recomputed means, not input roundoff",
        "scope": "historical_Train_monitor_not_independent",
        "sample_count": 332,
        "dataset_task_count": 22,
        "cases": analyzed,
        "pairs": pairs,
        "candidates_for_development_registration": candidates,
        "automatic_promotion": False,
        "automatic_training": False,
        "final_development_gate": False,
    }
