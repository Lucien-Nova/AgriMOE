"""Pure CPU analysis of registered snapshots; no I/O, model execution or selection."""

from __future__ import annotations

import math
import operator
from copy import deepcopy

from scripts.report_w35_lora_rollback import paired_scores, primary_difference
from scripts.w35_equal_exposure import ACCUMULATION, ARMS, common_exposure_snapshots

OUTPUT_REVIEW_POLICY = {
    "scope": "historical_Train_monitor_not_independent",
    "compare": "parent",
    "macro": "strictly_greater",
    "short": "nondecreasing",
    "generation": "nondecreasing",
    "mode_drop": 0.02,
    "dataset_drop": 0.03,
    "ce_eligibility": "final_best_only_if_common",
    "automatic_promotion": False,
    "automatic_training": False,
}

ANSWER_MODES = ("generation", "short", "choice", "numeric", "numeric_range")
PRIMARY_DEFINITION = (
    "generation=token_f1; short/choice/numeric/numeric_range=task_correct; "
    "macro_dataset_task=equal-weight mean of all 22 dataset::task_category groups; "
    "micro/answer_mode/dataset=sample means"
)
_IDENTITY = ("sample_id", "dataset", "task_category", "answer_mode")
_COMPARISONS = {"strictly_greater": operator.gt, "nondecreasing": operator.ge}


def _finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _all_finite(value) -> bool:
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_finite(item) for item in value)
    return not isinstance(value, (int, float)) or isinstance(value, bool) or _finite_number(value)


def output_screen(difference: dict) -> dict:
    """Screen primary deltas versus parent, never the final Development gate.

    Missing modes/datasets and nonfinite values fail closed. Dataset-task deltas
    remain available for review even though the policy has no task-group cutoff.
    """
    delta = difference if isinstance(difference, dict) else {}
    modes = delta.get("answer_mode")
    modes = modes if isinstance(modes, dict) else {}
    datasets = delta.get("dataset")
    datasets = datasets if isinstance(datasets, dict) else {}

    def nonnegative(value, rule):
        return _finite_number(value) and _COMPARISONS[rule](value, 0)

    criteria = {
        "all_finite": _all_finite(delta),
        "all_five_modes_present": set(modes) == set(ANSWER_MODES),
        "macro_strictly_better": nonnegative(
            delta.get("macro_dataset_task"), OUTPUT_REVIEW_POLICY["macro"]
        ),
        "short_not_lower": nonnegative(modes.get("short"), OUTPUT_REVIEW_POLICY["short"]),
        "generation_not_lower": nonnegative(
            modes.get("generation"), OUTPUT_REVIEW_POLICY["generation"]
        ),
        "no_mode_drop_over_002": bool(modes) and all(
            _finite_number(value) and value >= -OUTPUT_REVIEW_POLICY["mode_drop"]
            for value in modes.values()
        ),
        "no_dataset_drop_over_003": bool(datasets) and all(
            _finite_number(value) and value >= -OUTPUT_REVIEW_POLICY["dataset_drop"]
            for value in datasets.values()
        ),
    }
    return {
        "criteria": criteria,
        "output_screen_pass": all(criteria.values()),
        "scope": OUTPUT_REVIEW_POLICY["scope"],
        "compare": OUTPUT_REVIEW_POLICY["compare"],
        "final_development_gate": False,
        "automatic_promotion": OUTPUT_REVIEW_POLICY["automatic_promotion"],
        "automatic_training": OUTPUT_REVIEW_POLICY["automatic_training"],
    }


def _registered_cases(cases: list[dict], training: dict) -> tuple[dict, list[int]]:
    if not isinstance(training, dict):
        raise ValueError("Training must provide both arm summaries")
    common = common_exposure_snapshots(training.get("arms"))
    declared = training.get("common_exposures")
    if (
        not isinstance(declared, list)
        or any(type(value) is not int for value in declared)
        or declared != common
    ):
        raise ValueError("Declared common exposures differ from shared snapshots")
    expected = {OUTPUT_REVIEW_POLICY["compare"]: (None, 0, 0)}
    for exposure in common:
        for arm in ARMS:
            expected[f"{arm}_exposure_{exposure:04d}"] = (
                arm, exposure, exposure // ACCUMULATION[arm]
            )
    if not isinstance(cases, list) or len(cases) != len(expected):
        raise ValueError("Cases must include parent and every common exposure for both arms")
    seen = set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("name"), str):
            raise ValueError("Each case must have a registered name")
        name = case["name"]
        if name not in expected or name in seen:
            raise ValueError("Duplicate or unregistered case")
        seen.add(name)
        if (
            "arm" not in case
            or type(case.get("sample_exposures")) is not int
            or type(case.get("optimizer_updates")) is not int
            or (case["arm"], case["sample_exposures"], case["optimizer_updates"])
            != expected[name]
        ):
            raise ValueError(f"Case {name} arm/step/exposure differs from registration")
    return expected, common


def _validate_metrics(name: str, metrics: dict) -> list[dict]:
    if not isinstance(metrics, dict) or not isinstance(metrics.get("overall"), dict):
        raise ValueError(f"{name}: overall per_sample metrics required")
    rows = metrics["overall"].get("per_sample")
    if not isinstance(rows, list) or len(rows) != 332:
        raise ValueError(f"{name}: expected all 332 unique per_sample rows")
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip() for key in _IDENTITY
        ):
            raise ValueError(f"{name}: nonempty public identity fields required")
        for key in ("token_f1", "task_correct"):
            if not _finite_number(row.get(key)) or not 0 <= row[key] <= 1:
                raise ValueError(f"{name}: finite {key} scores in [0, 1] required")
        if row["task_correct"] not in (0, 1):
            raise ValueError(f"{name}: task_correct must be binary")
    if len({row["sample_id"] for row in rows}) != 332:
        raise ValueError(f"{name}: expected all 332 unique per_sample rows")
    groups = {
        "answer_mode": {row["answer_mode"] for row in rows},
        "dataset": {row["dataset"] for row in rows},
        "dataset_task": {f"{row['dataset']}::{row['task_category']}" for row in rows},
    }
    if groups["answer_mode"] != set(ANSWER_MODES) or len(groups["dataset_task"]) != 22:
        raise ValueError(f"{name}: coverage must include all five modes and 22 dataset_task groups")
    primary = metrics.get("primary")
    if not isinstance(primary, dict) or any(
        not _finite_number(primary.get(key)) for key in ("macro_dataset_task", "micro")
    ):
        raise ValueError(f"{name}: finite primary macro_dataset_task and micro required")
    for key, names in groups.items():
        values = primary.get(key)
        if not isinstance(values, dict) or set(values) != names:
            raise ValueError(f"{name}: primary {key} coverage differs from per_sample")
        if any(not _finite_number(value) for value in values.values()):
            raise ValueError(f"{name}: finite primary {key} scores required")
    if not _all_finite(metrics):
        raise ValueError(f"{name}: all numeric metrics must be finite")
    return rows


def _ce_selection(arm: str | None, exposure: int, step: int, training: dict) -> dict:
    if arm is None:
        return {"eligible": False, "criteria": {"non_parent_case": False}}
    summary = training["arms"][arm]
    best_step, best_exposures = summary.get("best_step"), summary.get("best_exposures")
    history = summary.get("monitor_history")
    matches = [
        event for event in history
        if isinstance(event, dict) and type(event.get("step")) is int and event["step"] == step
    ] if isinstance(history, list) else []
    event = matches[0] if len(matches) == 1 else {}
    criteria = {
        "engineering_checks_passed": summary.get("engineering_checks_passed") is True,
        "monitor_candidate_available": summary.get("monitor_candidate_available") is True,
        "final_best_step_matches_case": type(best_step) is int and best_step == step > 0,
        "best_exposures_match_case": (
            type(best_exposures) is int and best_exposures == exposure
            and type(best_step) is int and best_exposures == best_step * ACCUMULATION[arm]
        ),
        "selected_history_exposures_match": (
            type(event.get("exposures")) is int and event["exposures"] == exposure
        ),
        "selected_history_improved": event.get("improved") is True,
        "selected_history_no_regression": (
            event.get("global_regression") is False and event.get("regressed_modes") == []
        ),
    }
    return {
        "eligible": all(criteria.values()), "criteria": criteria,
        "best_step": best_step, "best_exposures": best_exposures,
    }


def analyze_cases(metrics: dict, cases: list[dict], training: dict) -> dict:
    """Analyze all registered cases using supplied, already scored in-memory metrics.

    ``metrics[name]`` contains ``primary`` and ``overall.per_sample``; ``cases``
    is the complete ``build_output_cases`` registration. Source/hash and scorer
    reproduction checks belong to the caller. Pair keys are integer exposures;
    their direction is accumulation_4 -> accumulation_32 (difference = 32 - 4).
    """
    registered, common = _registered_cases(cases, training)
    if not isinstance(metrics, dict) or set(metrics) != set(registered):
        raise ValueError("Metrics must cover exactly every registered case, including parent")
    rows = {name: _validate_metrics(name, metrics[name]) for name in registered}
    parent = OUTPUT_REVIEW_POLICY["compare"]
    identity = [tuple(row[key] for key in _IDENTITY) for row in rows[parent]]
    for name, values in rows.items():
        if [tuple(row[key] for key in _IDENTITY) for row in values] != identity:
            raise ValueError(f"{name}: paired public identity/order differs from parent")

    analyzed = {}
    candidates = []
    for name, (arm, exposure, step) in registered.items():
        difference = primary_difference(metrics[name]["primary"], metrics[parent]["primary"])
        screen = output_screen(difference)
        selection = _ce_selection(arm, exposure, step, training)
        ready = selection["eligible"] and screen["output_screen_pass"]
        analyzed[name] = {
            "arm": arm, "sample_exposures": exposure, "optimizer_updates": step,
            "primary": deepcopy(metrics[name]["primary"]),
            "vs_parent": difference,
            "paired_vs_parent": paired_scores(rows[parent], rows[name]),
            "screen": screen,
            "ce_selection": selection,
            "ce_selected_eligible": selection["eligible"],
            "candidate_ready_for_development_registration": ready,
        }
        if ready:
            candidates.append(name)

    pairs = {}
    for exposure in common:
        control, candidate = (f"{arm}_exposure_{exposure:04d}" for arm in ARMS)
        pairs[exposure] = {
            "control": control, "candidate": candidate,
            "difference": primary_difference(
                metrics[candidate]["primary"], metrics[control]["primary"]
            ),
            "paired_scores": paired_scores(rows[control], rows[candidate]),
        }
    return {
        "output_review_policy": deepcopy(OUTPUT_REVIEW_POLICY),
        "primary_definition": PRIMARY_DEFINITION,
        "sample_count": 332, "dataset_task_count": 22, "answer_modes": list(ANSWER_MODES),
        "cases": analyzed, "pairs": pairs,
        "candidates_for_development_registration": candidates,
        "automatic_promotion": OUTPUT_REVIEW_POLICY["automatic_promotion"],
        "automatic_training": OUTPUT_REVIEW_POLICY["automatic_training"],
    }
