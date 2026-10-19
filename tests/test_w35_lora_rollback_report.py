import copy

import pytest

from scripts.report_w35_lora_rollback import diagnostic_screen, paired_scores, primary_difference


def primary():
    return {"macro_dataset_task": .4, "micro": .3, "dataset_task": {"D::T": .4},
            "answer_mode": {"short": .3, "generation": .5, "choice": .5}, "dataset": {"D": .4}}


def test_full_difference_and_strict_noop_screen():
    base = primary()
    difference = primary_difference(base, base)
    assert difference["macro_dataset_task"] == 0
    assert not diagnostic_screen(difference)["favorable_rollback_signal"]
    assert not diagnostic_screen(difference)["automatic_training"]
    candidate = copy.deepcopy(base)
    candidate["macro_dataset_task"] += .01
    difference = primary_difference(candidate, base)
    assert diagnostic_screen(difference)["favorable_rollback_signal"]


@pytest.mark.parametrize("category,key,value", [
    ("answer_mode", "short", -1e-8), ("answer_mode", "generation", -1e-8),
    ("answer_mode", "choice", -.02001), ("dataset", "D", -.03001),
])
def test_predeclared_screen_rejects_each_kind_of_regression(category, key, value):
    delta = primary_difference(primary(), primary())
    delta["macro_dataset_task"] = .01
    delta[category][key] = value
    assert not diagnostic_screen(delta)["favorable_rollback_signal"]


def test_coverage_cannot_silently_drop_groups():
    candidate = primary()
    candidate["dataset_task"].clear()
    with pytest.raises(ValueError, match="coverage"):
        primary_difference(candidate, primary())


def test_paired_generation_and_structured_counts():
    base = [{"sample_id": "g", "answer_mode": "generation", "dataset": "D",
             "task_category": "T", "token_f1": .5, "task_correct": 0},
            {"sample_id": "s", "answer_mode": "short", "dataset": "D",
             "task_category": "T", "token_f1": .5, "task_correct": 1}]
    candidate = copy.deepcopy(base)
    candidate[0]["token_f1"] = .6
    candidate[1]["task_correct"] = 0
    summary = paired_scores(base, candidate)
    assert summary["answer_mode"]["generation"]["candidate_better"] == 1
    assert summary["answer_mode"]["short"]["correct_to_incorrect"] == 1
    assert summary["dataset"]["D"]["candidate_worse"] == 1
    assert summary["dataset_task"]["D::T"]["n"] == 2
    assert "correct_to_incorrect" not in summary["dataset"]["D"]
    with pytest.raises(ValueError, match="identity/order"):
        paired_scores(base, list(reversed(candidate)))
    with pytest.raises(ValueError, match="Unique complete"):
        paired_scores(base*2, candidate*2)
