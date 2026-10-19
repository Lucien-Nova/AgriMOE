"""Synthetic 332-row metrics only; no labels, result files, checkpoints or models."""

import copy
import json
from collections import defaultdict
from pathlib import Path

import pytest

from scripts.w35_equal_exposure import ACCUMULATION, ARMS, CHECK_EXPOSURES
from scripts.w35_equal_exposure_outputs import build_output_cases
from scripts.w35_equal_exposure_report import (
    ANSWER_MODES,
    OUTPUT_REVIEW_POLICY,
    analyze_cases,
    output_screen,
)

TRAIN_SHA = "a" * 64
MODE_COUNTS = {"generation": 178, "short": 109, "choice": 4, "numeric": 25, "numeric_range": 16}


def synthetic_rows():
    modes = [mode for mode, count in MODE_COUNTS.items() for _ in range(count)]
    return [
        {
            "sample_id": f"synthetic-{index:04d}",
            "dataset": f"synthetic-dataset-{(index % 22) // 2:02d}",
            "task_category": f"synthetic-task-{index % 2}",
            "answer_mode": mode,
            "token_f1": 0.4 if mode == "generation" else 0.2,
            "task_correct": int(mode != "generation" and index % 3 == 0),
        }
        for index, mode in enumerate(modes)
    ]


def synthetic_metrics(rows):
    grouped = {key: defaultdict(list) for key in ("dataset_task", "answer_mode", "dataset")}
    scores = []
    for row in rows:
        score = row["token_f1"] if row["answer_mode"] == "generation" else row["task_correct"]
        scores.append(score)
        grouped["dataset_task"][f"{row['dataset']}::{row['task_category']}"].append(score)
        grouped["answer_mode"][row["answer_mode"]].append(score)
        grouped["dataset"][row["dataset"]].append(score)
    primary = {
        key: {name: sum(values) / len(values) for name, values in groups.items()}
        for key, groups in grouped.items()
    }
    primary.update(
        macro_dataset_task=sum(primary["dataset_task"].values()) / len(primary["dataset_task"]),
        macro_answer_mode=sum(primary["answer_mode"].values()) / len(primary["answer_mode"]),
        micro=sum(scores) / len(scores),
    )
    return {"primary": primary, "overall": {"per_sample": rows}}


def case_name(arm, exposure):
    return f"{arm}_exposure_{exposure:04d}"


@pytest.fixture
def bundle(tmp_path):
    output_path = tmp_path / "synthetic-unused-output"
    training = {
        "status": "TRAIN_EQUAL_EXPOSURE_CONTROLLED_COMPLETED",
        "config_sha256": TRAIN_SHA,
        "development_forwards": 0,
        "test_forwards": 0,
        "automatic_model_replacement": False,
        "common_exposures": list(CHECK_EXPOSURES),
        "arms": {},
    }
    for arm in ARMS:
        accumulation = ACCUMULATION[arm]
        snapshots = [
            {
                "step": exposure // accumulation,
                "exposures": exposure,
                "path": str(output_path / f"{arm}_step_{exposure // accumulation:04d}_delta.pt"),
                "sha256": "b" * 64,
            }
            for exposure in (0, *CHECK_EXPOSURES)
        ]
        history = [{"step": 0, "exposures": 0, "metrics": {}, "parent_reference": True}]
        history += [
            {
                "step": snapshot["step"], "exposures": snapshot["exposures"],
                "metrics": {}, "improved": snapshot["exposures"] <= 128,
                "global_regression": False, "regressed_modes": [],
                "stop": False, "reason": "continue",
                "best_step": min(snapshot["exposures"], 128) // accumulation,
                "snapshot": copy.deepcopy(snapshot),
            }
            for snapshot in snapshots[1:]
        ]
        training["arms"][arm] = {
            "engineering_checks_passed": True, "monitor_candidate_available": True,
            "checks": {
                "all_modes_exercised": True,
                "all_roles_received_gradient": True,
                "all_roles_updated": True,
                "frozen_parameters_unchanged": True,
                "persistent_buffers_unchanged": True,
            },
            "best_step": 128 // accumulation, "best_exposures": 128,
            "snapshots": snapshots, "monitor_history": history,
        }
    cases = build_output_cases(training, TRAIN_SHA, output_path)
    metrics = {"parent": synthetic_metrics(synthetic_rows())}
    for case in cases[1:]:
        index = CHECK_EXPOSURES.index(case["sample_exposures"])
        gain = 0.02 * (index + 1)
        if case["arm"] == ARMS[1]:
            gain += 0.01 if index % 2 == 0 else -0.01
        rows = synthetic_rows()
        for row in rows:
            if row["answer_mode"] == "generation":
                row["token_f1"] += gain
        metrics[case["name"]] = synthetic_metrics(rows)
    return metrics, cases, training


@pytest.fixture
def difference():
    return {
        "macro_dataset_task": 0.01, "micro": 0.01,
        "answer_mode": {mode: 0.0 for mode in ANSWER_MODES},
        "dataset": {"synthetic-dataset": 0.0},
        "dataset_task": {"synthetic-dataset::synthetic-task": 0.0},
    }


def test_registered_policy_is_explicit_and_reported(bundle):
    assert OUTPUT_REVIEW_POLICY == {
        "scope": "historical_Train_monitor_not_independent", "compare": "parent",
        "macro": "strictly_greater", "short": "nondecreasing", "generation": "nondecreasing",
        "mode_drop": 0.02, "dataset_drop": 0.03,
        "ce_eligibility": "final_best_only_if_common",
        "automatic_promotion": False, "automatic_training": False,
    }
    result = analyze_cases(*bundle)
    assert result["output_review_policy"] == OUTPUT_REVIEW_POLICY
    assert result["sample_count"] == 332 and result["dataset_task_count"] == 22
    assert set(result["answer_modes"]) == set(MODE_COUNTS)
    assert "generation=token_f1" in result["primary_definition"]
    assert "short/choice/numeric/numeric_range=task_correct" in result["primary_definition"]
    assert "equal-weight mean of all 22" in result["primary_definition"]
    assert result["automatic_promotion"] is False
    assert result["automatic_training"] is False
    assert "winner" not in result
    json.dumps(result, allow_nan=False)


def test_all_cases_and_exposure_pairs_keep_the_declared_directions(bundle):
    metrics, cases, _ = bundle
    result = analyze_cases(*bundle)
    assert list(result["cases"]) == [case["name"] for case in cases]
    assert list(result["pairs"]) == list(CHECK_EXPOSURES)
    for case in cases:
        name = case["name"]
        report = result["cases"][name]
        assert report["primary"] == metrics[name]["primary"]
        assert len(report["vs_parent"]["dataset_task"]) == 22
        assert set(report["vs_parent"]["answer_mode"]) == set(MODE_COUNTS)
        assert report["vs_parent"]["macro_dataset_task"] == pytest.approx(
            metrics[name]["primary"]["macro_dataset_task"]
            - metrics["parent"]["primary"]["macro_dataset_task"]
        )
        for mode, count in MODE_COUNTS.items():
            paired = report["paired_vs_parent"]["answer_mode"][mode]
            assert paired["n"] == count
            assert paired["candidate_better"] == (count if name != "parent"
                                                  and mode == "generation" else 0)
            assert paired["candidate_worse"] == 0
    for index, exposure in enumerate(CHECK_EXPOSURES):
        pair = result["pairs"][exposure]
        assert pair["control"] == case_name(ARMS[0], exposure)
        assert pair["candidate"] == case_name(ARMS[1], exposure)
        expected_delta = 0.01 if index % 2 == 0 else -0.01
        assert pair["difference"]["answer_mode"]["generation"] == pytest.approx(expected_delta)
        assert (pair["difference"]["macro_dataset_task"] > 0) == (expected_delta > 0)
        assert len(pair["difference"]["dataset_task"]) == 22
        for kind in ("answer_mode", "dataset", "dataset_task"):
            assert sum(row["n"] for row in pair["paired_scores"][kind].values()) == 332
        generation = pair["paired_scores"]["answer_mode"]["generation"]
        assert generation["candidate_better"] == (178 if expected_delta > 0 else 0)
        assert generation["candidate_worse"] == (178 if expected_delta < 0 else 0)
        for mode in set(MODE_COUNTS) - {"generation"}:
            assert pair["paired_scores"]["answer_mode"][mode]["equal"] == MODE_COUNTS[mode]


def test_primary_and_paired_scores_keep_unfavorable_groups_and_task_correct_semantics(bundle):
    metrics, _, _ = bundle
    name = case_name(ARMS[1], 64)
    rows = synthetic_rows()
    rows[0].update(token_f1=0.7, task_correct=1)
    loss = next(row for row in rows if row["answer_mode"] == "short" and row["task_correct"] == 1)
    loss.update(token_f1=0.9, task_correct=0)
    lost_group = f"{loss['dataset']}::{loss['task_category']}"
    metrics[name] = synthetic_metrics(rows)
    result = analyze_cases(*bundle)
    report = result["cases"][name]
    paired = report["paired_vs_parent"]
    assert paired["answer_mode"]["generation"]["candidate_better"] == 1
    assert "correct_to_incorrect" not in paired["answer_mode"]["generation"]
    assert paired["answer_mode"]["short"]["candidate_worse"] == 1
    assert paired["answer_mode"]["short"]["correct_to_incorrect"] == 1
    assert report["vs_parent"]["answer_mode"]["short"] == pytest.approx(-1 / 109)
    assert report["vs_parent"]["dataset_task"][lost_group] < 0
    pair = result["pairs"][64]
    assert pair["difference"]["dataset_task"][lost_group] < 0
    assert pair["paired_scores"]["dataset_task"][lost_group]["candidate_worse"] >= 1
    for comparison in (report["vs_parent"], pair["difference"]):
        assert set(comparison["dataset_task"]) == set(metrics["parent"]["primary"]["dataset_task"])
        assert set(comparison["dataset"]) == set(metrics["parent"]["primary"]["dataset"])


def test_final_ce_best_only_and_parent_is_never_a_candidate(bundle):
    result = analyze_cases(*bundle)
    expected = [case_name(arm, 128) for arm in ARMS]
    assert result["candidates_for_development_registration"] == expected
    for name, case in result["cases"].items():
        assert case["ce_selected_eligible"] is (name in expected)
        assert case["candidate_ready_for_development_registration"] is (name in expected)
        assert case["screen"]["output_screen_pass"] is (name != "parent")
        assert case["screen"]["compare"] == "parent"
        assert case["screen"]["final_development_gate"] is False
    for arm in ARMS:
        early = result["cases"][case_name(arm, 64)]
        assert early["ce_selection"]["criteria"]["selected_history_improved"] is True
        assert early["ce_selected_eligible"] is False
        later = result["cases"][case_name(arm, 320)]
        assert later["vs_parent"]["macro_dataset_task"] > result["cases"][
            case_name(arm, 128)
        ]["vs_parent"]["macro_dataset_task"]
        assert later["ce_selected_eligible"] is False


@pytest.mark.parametrize("key", ["engineering_checks_passed", "monitor_candidate_available"])
@pytest.mark.parametrize("value", [False, 0, 1, None, "True"])
def test_ce_failed_or_nonboolean_flag_cannot_be_overridden_by_passing_output(bundle, key, value):
    _, _, training = bundle
    training["arms"][ARMS[0]][key] = value
    result = analyze_cases(*bundle)
    case = result["cases"][case_name(ARMS[0], 128)]
    assert case["screen"]["output_screen_pass"] is True
    assert case["ce_selected_eligible"] is False
    assert case["candidate_ready_for_development_registration"] is False
    assert result["candidates_for_development_registration"] == [case_name(ARMS[1], 128)]
    assert len(result["pairs"]) == len(CHECK_EXPOSURES)


@pytest.mark.parametrize("key,value", [
    ("improved", False), ("improved", 1), ("global_regression", True),
    ("global_regression", 0), ("regressed_modes", ["short"]), ("regressed_modes", None),
    ("regressed_modes", ()), ("exposures", 64), ("exposures", 128.0), ("step", 32.0),
])
def test_best_history_requires_unique_matching_improvement_without_regression(bundle, key, value):
    _, _, training = bundle
    training["arms"][ARMS[0]]["monitor_history"][2][key] = value
    case = analyze_cases(*bundle)["cases"][case_name(ARMS[0], 128)]
    assert case["screen"]["output_screen_pass"] is True
    assert case["ce_selected_eligible"] is False
    assert case["candidate_ready_for_development_registration"] is False


@pytest.mark.parametrize("mutation", ["missing", "empty", "duplicate", "step0_only"])
def test_missing_or_ambiguous_best_history_does_not_select_a_snapshot(bundle, mutation):
    _, _, training = bundle
    summary = training["arms"][ARMS[0]]
    if mutation == "missing":
        del summary["monitor_history"]
    elif mutation == "duplicate":
        summary["monitor_history"].append(copy.deepcopy(summary["monitor_history"][2]))
    else:
        summary["monitor_history"] = (
            summary["monitor_history"][:1] if mutation == "step0_only" else []
        )
    assert analyze_cases(*bundle)["cases"][case_name(ARMS[0], 128)]["ce_selected_eligible"] is False


@pytest.mark.parametrize("key,value", [
    ("best_step", 0), ("best_step", 32.0), ("best_step", True), ("best_step", None),
    ("best_exposures", 0), ("best_exposures", 64), ("best_exposures", 128.0),
    ("best_exposures", None),
])
def test_final_best_step_and_exposures_must_match_registered_case(bundle, key, value):
    _, _, training = bundle
    training["arms"][ARMS[0]][key] = value
    result = analyze_cases(*bundle)
    assert all(not report["ce_selected_eligible"] for report in result["cases"].values()
               if report["arm"] == ARMS[0])


def test_step_zero_final_best_has_no_candidates_even_with_positive_outputs(bundle):
    _, _, training = bundle
    for summary in training["arms"].values():
        summary.update(best_step=0, best_exposures=0, monitor_candidate_available=False)
        for event in summary["monitor_history"][1:]:
            event.update(improved=False, best_step=0)
    result = analyze_cases(*bundle)
    assert result["candidates_for_development_registration"] == []
    assert all(not value["ce_selected_eligible"] for value in result["cases"].values())
    assert len(result["cases"]) == 11 and len(result["pairs"]) == 5


def test_ce_best_outside_common_exposures_never_falls_back_to_an_earlier_improvement(bundle):
    metrics, _, training = bundle
    left, right = (training["arms"][arm] for arm in ARMS)
    left.update(best_step=80, best_exposures=320)
    left["monitor_history"][-1].update(improved=True, best_step=80)
    right["snapshots"] = right["snapshots"][:3]
    right["monitor_history"] = right["monitor_history"][:3]
    training["common_exposures"] = [64, 128]
    path = Path(left["snapshots"][0]["path"]).parent
    cases = build_output_cases(training, TRAIN_SHA, path)
    metrics = {case["name"]: metrics[case["name"]] for case in cases}
    result = analyze_cases(metrics, cases, training)
    assert list(result["pairs"]) == [64, 128]
    assert len(result["cases"]) == 5
    assert result["candidates_for_development_registration"] == [case_name(ARMS[1], 128)]
    for exposure in (64, 128):
        case = result["cases"][case_name(ARMS[0], exposure)]
        assert case["screen"]["output_screen_pass"] is True
        assert case["ce_selection"]["criteria"]["selected_history_improved"] is True
        assert case["ce_selected_eligible"] is False


def test_ce_eligible_snapshot_still_requires_output_screen(bundle):
    metrics, _, _ = bundle
    name = case_name(ARMS[0], 128)
    metrics[name] = copy.deepcopy(metrics["parent"])
    result = analyze_cases(*bundle)
    case = result["cases"][name]
    assert case["ce_selected_eligible"] is True
    assert case["screen"]["output_screen_pass"] is False
    assert case["candidate_ready_for_development_registration"] is False
    assert name not in result["candidates_for_development_registration"]


@pytest.mark.parametrize("name", ["parent", case_name(ARMS[0], 64), case_name(ARMS[1], 320)])
@pytest.mark.parametrize("remove_registration", [False, True])
def test_missing_case_cannot_reduce_the_registered_report(bundle, name, remove_registration):
    metrics, cases, training = bundle
    del metrics[name]
    if remove_registration:
        cases = [case for case in cases if case["name"] != name]
    with pytest.raises(ValueError, match="[Cc]ase"):
        analyze_cases(metrics, cases, training)


@pytest.mark.parametrize("mutation", ["duplicate", "extra_metrics", "wrong_step", "wrong_arm",
                                      "wrong_exposure", "declared_subset"])
def test_case_identity_and_common_exposure_coverage_cannot_drift(bundle, mutation):
    metrics, cases, training = bundle
    if mutation == "duplicate":
        cases[-1] = copy.deepcopy(cases[1])
    elif mutation == "extra_metrics":
        metrics["unregistered"] = copy.deepcopy(metrics["parent"])
    elif mutation == "declared_subset":
        training["common_exposures"] = [64]
    else:
        key, value = {
            "wrong_step": ("optimizer_updates", 2), "wrong_arm": ("arm", ARMS[1]),
            "wrong_exposure": ("sample_exposures", 128),
        }[mutation]
        cases[1][key] = value
    with pytest.raises(ValueError):
        analyze_cases(*bundle)


@pytest.mark.parametrize("name", ["parent", case_name(ARMS[0], 64)])
@pytest.mark.parametrize("mutation", ["short", "extra", "duplicate"])
def test_each_case_requires_all_332_unique_per_sample_rows(bundle, name, mutation):
    metrics, _, _ = bundle
    rows = metrics[name]["overall"]["per_sample"]
    if mutation == "short":
        rows.pop()
    elif mutation == "extra":
        rows.append(copy.deepcopy(rows[0]))
    else:
        rows[-1] = copy.deepcopy(rows[0])
    with pytest.raises(ValueError, match="332 unique"):
        analyze_cases(*bundle)


def test_shuffled_sample_rows_are_rejected_without_silently_sorting(bundle):
    metrics, _, _ = bundle
    metrics[case_name(ARMS[1], 128)]["overall"]["per_sample"].reverse()
    with pytest.raises(ValueError, match="identity/order"):
        analyze_cases(*bundle)


@pytest.mark.parametrize("field", ["sample_id", "dataset", "task_category", "answer_mode"])
def test_public_paired_identity_fields_must_match_at_every_position(bundle, field):
    metrics, _, _ = bundle
    name = case_name(ARMS[0], 64)
    rows = metrics[name]["overall"]["per_sample"]
    other = next(row for row in rows if row[field] != rows[0][field])
    rows[0][field], other[field] = other[field], rows[0][field]
    metrics[name] = synthetic_metrics(rows)
    with pytest.raises(ValueError, match="identity/order"):
        analyze_cases(*bundle)


@pytest.mark.parametrize("kind", ["empty_mode", "missing_mode", "missing_group", "missing_dataset",
                                  "only_four_modes", "only_21_groups", "invented_group"])
def test_full_mode_and_primary_group_coverage_is_required_for_every_case(bundle, kind):
    metrics, _, _ = bundle
    name = case_name(ARMS[0], 64)
    primary = metrics[name]["primary"]
    if kind in ("only_four_modes", "only_21_groups"):
        rows = metrics[name]["overall"]["per_sample"]
        for row in rows:
            if kind == "only_four_modes" and row["answer_mode"] == "numeric_range":
                row["answer_mode"] = "numeric"
            if kind == "only_21_groups" and row["dataset"] == "synthetic-dataset-00":
                row["task_category"] = "synthetic-task-0"
        metrics[name] = synthetic_metrics(rows)
    elif kind == "empty_mode":
        primary["answer_mode"].clear()
    elif kind == "invented_group":
        key = next(iter(primary["dataset_task"]))
        primary["dataset_task"]["invented::group"] = primary["dataset_task"].pop(key)
    else:
        group = {"missing_mode": "answer_mode", "missing_group": "dataset_task",
                 "missing_dataset": "dataset"}[kind]
        del primary[group][next(iter(primary[group]))]
    with pytest.raises(ValueError, match="coverage"):
        analyze_cases(*bundle)


@pytest.mark.parametrize("field", ["sample_id", "dataset", "task_category", "answer_mode"])
def test_empty_public_identity_is_rejected(bundle, field):
    metrics, _, _ = bundle
    metrics["parent"]["overall"]["per_sample"][0][field] = ""
    with pytest.raises(ValueError, match="nonempty"):
        analyze_cases(*bundle)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("target", ["macro_dataset_task", "micro", "macro_answer_mode",
                                    "answer_mode", "dataset", "dataset_task",
                                    "token_f1", "task_correct", "unused_token_f1"])
def test_nonfinite_case_metrics_cannot_produce_paired_scores_or_candidates(bundle, value, target):
    metrics, _, _ = bundle
    metric = metrics[case_name(ARMS[0], 128)]
    if target in ("token_f1", "task_correct", "unused_token_f1"):
        index = 178 if target == "unused_token_f1" else 0
        key = "token_f1" if target == "unused_token_f1" else target
        metric["overall"]["per_sample"][index][key] = value
    elif target in ("answer_mode", "dataset", "dataset_task"):
        group = metric["primary"][target]
        group[next(iter(group))] = value
    else:
        metric["primary"][target] = value
    with pytest.raises(ValueError, match="finite"):
        analyze_cases(*bundle)


@pytest.mark.parametrize("macro,expected", [(0.0, False), (-0.01, False), (1e-15, True)])
def test_screen_requires_strict_macro_improvement(difference, macro, expected):
    difference["macro_dataset_task"] = macro
    assert output_screen(difference)["output_screen_pass"] is expected


@pytest.mark.parametrize("group,key,value,expected", [
    ("answer_mode", "short", -1e-15, False),
    ("answer_mode", "generation", -1e-15, False),
    ("answer_mode", "choice", -0.02, True),
    ("answer_mode", "choice", -0.020000001, False),
    ("answer_mode", "numeric", -0.020000001, False),
    ("answer_mode", "numeric_range", -0.020000001, False),
    ("dataset", "synthetic-dataset", -0.03, True),
    ("dataset", "synthetic-dataset", -0.030000001, False),
])
def test_screen_exact_regression_boundaries(difference, group, key, value, expected):
    difference[group][key] = value
    assert output_screen(difference)["output_screen_pass"] is expected


@pytest.mark.parametrize("mode", ANSWER_MODES)
def test_screen_requires_each_of_the_five_modes(difference, mode):
    del difference["answer_mode"][mode]
    screen = output_screen(difference)
    assert screen["criteria"]["all_five_modes_present"] is False
    assert screen["output_screen_pass"] is False


@pytest.mark.parametrize("field", ["answer_mode", "dataset"])
@pytest.mark.parametrize("value", [{}, None, []])
def test_empty_groups_never_pass_a_vacuous_screen(difference, field, value):
    difference[field] = value
    assert output_screen(difference)["output_screen_pass"] is False


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("target", ["macro_dataset_task", "micro", "answer_mode",
                                    "dataset", "dataset_task", "extra"])
def test_screen_fails_nonfinite_values_including_nonthreshold_groups(difference, value, target):
    if target in ("answer_mode", "dataset", "dataset_task"):
        group = difference[target]
        group[next(iter(group))] = value
    else:
        difference[target] = value
    screen = output_screen(difference)
    assert screen["criteria"]["all_finite"] is False
    assert screen["output_screen_pass"] is False


def test_screen_reads_numeric_thresholds_from_the_exported_policy(difference, monkeypatch):
    difference["answer_mode"]["choice"] = -0.015
    difference["dataset"]["synthetic-dataset"] = -0.025
    assert output_screen(difference)["output_screen_pass"] is True
    monkeypatch.setitem(OUTPUT_REVIEW_POLICY, "mode_drop", 0.01)
    assert output_screen(difference)["criteria"]["no_mode_drop_over_002"] is False
    monkeypatch.setitem(OUTPUT_REVIEW_POLICY, "dataset_drop", 0.02)
    assert output_screen(difference)["criteria"]["no_dataset_drop_over_003"] is False


def test_analysis_and_screen_are_pure_and_case_order_is_not_sample_order(bundle, difference,
                                                                        monkeypatch):
    before, policy_before, difference_before = (
        copy.deepcopy(bundle), copy.deepcopy(OUTPUT_REVIEW_POLICY), copy.deepcopy(difference)
    )

    def forbidden_io(*args, **kwargs):
        raise AssertionError("Pure analysis must not open files")

    monkeypatch.setattr("builtins.open", forbidden_io)
    monkeypatch.setattr(Path, "open", forbidden_io)
    result = analyze_cases(*bundle)
    output_screen(difference)
    assert analyze_cases(bundle[0], list(reversed(bundle[1])), bundle[2]) == result
    assert bundle == before and difference == difference_before
    result["cases"]["parent"]["primary"]["answer_mode"].clear()
    result["output_review_policy"]["mode_drop"] = 100
    assert bundle == before
    assert OUTPUT_REVIEW_POLICY == policy_before
