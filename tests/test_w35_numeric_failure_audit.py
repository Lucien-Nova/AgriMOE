import copy
import json

import pytest

from agrimoe.evaluation.formal_vlm import score_prediction_rows
from scripts import audit_w35_numeric_failures as runner
from scripts import w35_numeric_failure_audit as audit


def prediction(reference="1", candidates=None, scores=None, mode="numeric"):
    candidates = ["0", "1", "2"] if candidates is None else candidates
    scores = [-0.2, -0.4, -0.1] if scores is None else scores
    return {
        "sample_id": "fixture",
        "dataset": "fixture",
        "task_category": "task_1",
        "task_id": 1,
        "answer_mode": mode,
        "reference": reference,
        "options": [],
        "valid_letters": [],
        "max_new_tokens": 16,
        "prediction": candidates[max(range(len(scores)), key=lambda i: scores[i])]
        if candidates
        else "unknown",
        "candidates": candidates,
        "candidate_scores": scores if candidates else None,
        "decoder_variant": "aligned_native",
    }


def fit_record(index, mode="numeric"):
    return {
        "sample_id": str(index),
        "dataset": "fixture",
        "task_category": "task_1",
        "task_id": 1,
        "answer_mode": mode,
        "answer": str(index),
        "record_candidates": ["0", "1"],
        "public_candidates": ["0", "1"],
    }


@pytest.mark.parametrize(
    "pred,gold,mode,exact,equiv,error",
    [
        ("1.0", "1", "numeric", False, True, "0.0"),
        ("01", "1", "numeric", False, True, "0"),
        ("There are three", "3", "numeric", True, True, "0"),
        ("１２ %", "12%", "numeric", True, True, "0"),
        ("10%", "10", "numeric", False, False, None),
        ("-2", "1", "numeric", False, False, "-3"),
        ("unknown", "1", "numeric", False, False, None),
        ("", "", "numeric", False, False, None),
        ("between 0 and 10", "0%-10%", "numeric_range", True, True, "0"),
        ("20%-30%", "0%-10%", "numeric_range", False, False, "20"),
        ("-10%-10%", "0%-10%", "numeric_range", False, False, None),
        ("80%-20%", "0%-10%", "numeric_range", False, False, None),
    ],
)
def test_original_parser_exact_and_descriptive_equivalence(pred, gold, mode, exact, equiv, error):
    result = audit.numeric_comparison(pred, gold, mode)
    assert result["formal_exact"] is exact
    assert result["numeric_equivalent"] is equiv
    assert result["signed_error"] == error
    row = prediction(mode=mode)
    row.update(prediction=pred, reference=gold)
    assert score_prediction_rows([row])["micro"]["task_correct"] == float(exact)


def test_range_same_midpoint_does_not_hide_endpoint_errors():
    result = audit.numeric_comparison("0%-20%", "5%-15%", "numeric_range")
    assert result["absolute_error"] == "0"
    assert result["absolute_lower_error"] == result["absolute_upper_error"] == "5"
    assert result["formal_exact"] is False


def test_candidate_rank_and_margin_do_not_change_source():
    row = prediction()
    before = copy.deepcopy(row)
    result = audit.candidate_diagnostic(row)
    assert result["best_gold_rank"] == 3
    assert result["gold_minus_best_wrong_margin"] == pytest.approx(-0.3)
    assert result["gold_covered"] is True
    assert row == before


def test_rank_ties_follow_original_order_and_report_span():
    row = prediction(scores=[-1, -1, -1])
    result = audit.candidate_diagnostic(row)
    assert result["best_gold_rank"] == 2
    assert (result["best_gold_tie_rank_min"], result["best_gold_tie_rank_max"]) == (1, 3)
    assert result["gold_minus_best_wrong_margin"] == 0
    assert result["formal_exact"] is False


def test_multiple_exact_gold_candidates_choose_best_original_index():
    result = audit.candidate_diagnostic(
        prediction(candidates=["one", "1", "2"], scores=[-1, -0.1, -2])
    )
    assert result["gold_candidate_indices"] == [0, 1]
    assert result["best_gold_rank"] == 1
    assert result["gold_minus_best_wrong_margin"] == pytest.approx(1.9)


def test_numeric_equivalent_candidate_cannot_replace_exact_gold_mask():
    result = audit.candidate_diagnostic(prediction(reference="1.0"))
    assert result["gold_covered"] is False
    assert result["best_gold_rank"] is None
    assert result["gold_minus_best_wrong_margin"] is None


def test_missing_candidates_and_missing_gold_remain_in_denominators():
    first = audit.candidate_diagnostic(prediction(candidates=[]))
    second = audit.candidate_diagnostic(prediction(reference="9"))
    result = audit.summarize_diagnostics([first, second])
    assert result["count"] == 2
    assert result["unconstrained_requests"] == result["gold_missing_from_candidates"] == 1
    assert result["gold_rank_denominator"] == 0
    assert result["formal_task_correct"] == 0


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), True, "0"])
def test_bad_candidate_scores_fail_before_ranking(invalid):
    row = prediction()
    row["candidate_scores"][0] = invalid
    with pytest.raises(ValueError):
        audit.candidate_diagnostic(row)


def test_non_argmax_prediction_is_rejected():
    row = prediction()
    row["prediction"] = "1"
    with pytest.raises(ValueError, match="argmax"):
        audit.candidate_diagnostic(row)


def test_no_mixed_task_or_unit_distance_average():
    first = audit.candidate_diagnostic(prediction())
    second = copy.deepcopy(first)
    second["task_category"] = "different"
    result = audit.summarize_diagnostics([first, second])
    assert result["distance_denominator"] == 2
    assert result["mean_absolute_error"] is None
    assert result["distance_aggregation_allowed"] is False


def test_training_candidate_filter_not_confused_with_public_dictionary():
    records = [fit_record(0), fit_record(9)]
    records[1]["record_candidates"] = []
    result = audit.support_summary(records)["numeric_groups"]["fixture::task_1::numeric"]
    assert result["gold_outside_public_candidates"] == 1
    assert result["record_vs_public_candidates_differ"] == 1
    assert result["public_candidate_label_support"] == {"0": 1, "1": 0}


def exposure_fixture():
    fit = [fit_record(i) for i in range(4)]
    plan = {
        "optimizer_update_budget": 2,
        "replacement": False,
        "fit_count": 4,
        "ordered_sample_ids": [str(i) for i in range(4)],
    }
    logs = [
        {
            "step": step,
            "samples": [{k: r[k] for k in audit.IDENTITY} for r in fit[(step - 1) * 2 : step * 2]],
        }
        for step in (1, 2)
    ]
    return fit, plan, logs


def exposure(fit, plan, logs):
    return audit.audit_exposure(logs, plan, fit, accumulation=2, common_step=1, expected_updates=2)


def test_actual_exposures_use_logged_updates_not_planned_budget():
    fit, plan, logs = exposure_fixture()
    result = exposure(fit, plan, logs)
    assert result["exposures"] == 4 and result["common_step_exposures"] == 2
    assert result["common_step_exposure_support"]["mode_counts"] == {"numeric": 2}
    assert result["plan_prefix_exact"] is True


@pytest.mark.parametrize("change", ["step", "duplicate", "order", "mode", "budget", "truncate"])
def test_exposure_corruption_rejected(change):
    fit, plan, logs = exposure_fixture()
    if change == "step":
        logs[1]["step"] = 3
    elif change == "duplicate":
        plan["ordered_sample_ids"][1] = "0"
    elif change == "order":
        logs[0]["samples"].reverse()
    elif change == "mode":
        logs[0]["samples"][0]["answer_mode"] = "short"
    elif change == "budget":
        plan["optimizer_update_budget"] = 3
    else:
        logs.pop()
    with pytest.raises(ValueError):
        exposure(fit, plan, logs)


def test_complete_ce_identity_and_finite_values_required():
    records = [fit_record(0), fit_record(1)]
    rows = [
        {**{k: r[k] for k in audit.IDENTITY}, **dict.fromkeys(audit.CE_FIELDS, 0.1)}
        for r in records
    ]
    report = {"count": 2, "rows": rows}
    assert set(audit.ce_index(report, records)) == {"0", "1"}
    report["rows"].reverse()
    with pytest.raises(ValueError, match="identity"):
        audit.ce_index(report, records)
    report["rows"].reverse()
    report["rows"][0]["gold_ce"] = float("nan")
    with pytest.raises(ValueError, match="nonnegative CE"):
        audit.ce_index(report, records)


def test_ce_improvement_not_reported_as_answer_correctness():
    parent = audit.candidate_diagnostic(prediction())
    parent["ce"] = dict.fromkeys(audit.CE_FIELDS, 1.0)
    current = copy.deepcopy(parent)
    current["ce"] = dict.fromkeys(audit.CE_FIELDS, 0.5)
    result = audit.paired_ce_summary([current], [parent])["by_component"]["gold_ce"]
    assert result["improved_count"] == result["improved_but_formally_wrong"] == 1
    assert result["improved_but_gold_not_top1"] == 1


def test_cpu_visibility_and_config_sha_fail_closed(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text("{}")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    with pytest.raises(PermissionError):
        runner.load_registration(path, "wrong")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError):
        runner.load_registration(path, "wrong")


@pytest.mark.parametrize(
    "field,value",
    [
        ("sample_count", 331),
        ("common_step", 20),
        ("prediction_changes", 1),
        ("automatic_training", True),
        ("parameter_updates", False),
        ("correctness", "numeric_tolerance"),
    ],
)
def test_registration_cannot_relax_diagnostic_contract(tmp_path, monkeypatch, field, value):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**runner.FIXED, field: value}))
    with pytest.raises(ValueError, match=field):
        runner.load_registration(path, runner.sha256(path))
