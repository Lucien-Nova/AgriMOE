from __future__ import annotations

import pytest

from agrimoe.evaluation.formal_vlm import (
    bbox_iou,
    build_formal_prompt,
    cider_d,
    corpus_bleu_4,
    corpus_meteor,
    exact_mcnemar_p_value,
    holm_bonferroni,
    normalize_vqa_answer,
    paired_stratified_bootstrap,
    parse_bbox_answer,
    parse_choice_answer,
    parse_multi_choice_answer,
    parse_numeric_answer,
    parse_numeric_range_answer,
    score_prediction_rows,
)


def test_prompt_and_parsers_are_reference_independent() -> None:
    prompt = build_formal_prompt(
        "Which leaf is diseased?",
        answer_mode="choice",
        options=("first", "second"),
        valid_letters=("A", "B"),
        image_layout="A is left and B is right.",
    )
    assert prompt.max_new_tokens == 4
    assert "A. first" in prompt.user
    assert parse_choice_answer("Option B.", valid_letters=("A", "B")) == "B"
    assert parse_choice_answer("because it is better", valid_letters=("A", "B")) == ""
    assert parse_numeric_answer("There are three plants.") == "3"
    assert parse_numeric_range_answer("20% to 30%") == "20%-30%"
    assert parse_numeric_range_answer("20%-40%") != parse_numeric_range_answer("20%-30%")
    assert normalize_vqa_answer("The TWO leaves") == "2 leaves"


def test_multi_choice_prompt_and_parser_use_exact_option_sets() -> None:
    prompt = build_formal_prompt(
        "Which anomalies are visible?",
        answer_mode="multi_choice",
        options=("cloud", "water", "weed"),
        valid_letters=("A", "B", "C"),
    )
    assert prompt.max_new_tokens == 16
    assert "all correct uppercase option letters" in prompt.user
    assert parse_multi_choice_answer(
        "Answers: C and A", valid_letters=("A", "B", "C")
    ) == "A,C"
    assert parse_multi_choice_answer(
        "['A', 'C']", valid_letters=("A", "B", "C")
    ) == "A,C"
    assert parse_multi_choice_answer(
        "A because it is cloudy", valid_letters=("A", "B", "C")
    ) == ""


def test_bbox_parser_and_iou_reject_prose_and_invalid_boxes() -> None:
    prompt = build_formal_prompt("Locate the field.", answer_mode="bbox")
    assert prompt.max_new_tokens == 32
    assert parse_bbox_answer("[0.1, 0.2, 0.8, 0.9]") == (0.1, 0.2, 0.8, 0.9)
    assert parse_bbox_answer("box: [0.1, 0.2, 0.8, 0.9]") == ()
    assert parse_bbox_answer("[0.8, 0.2, 0.1, 0.9]") == ()
    assert bbox_iou((0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.5, 1.0)) == 0.5

    report = score_prediction_rows(
        [
            {
                "sample_id": "box",
                "dataset": "AgroMind",
                "task_category": "BD",
                "answer_mode": "bbox",
                "prediction": "[0.0, 0.0, 1.0, 1.0]",
                "reference": "[0.0, 0.0, 0.5, 1.0]",
            }
        ]
    )
    assert report["micro"]["exact_match"] == 0.0
    assert report["micro"]["task_correct"] == 1.0


def test_scoring_retains_pairable_sample_rows() -> None:
    report = score_prediction_rows(
        [
            {
                "sample_id": "a",
                "dataset": "AgMMU",
                "task_category": "crop",
                "answer_mode": "choice",
                "prediction": "A",
                "reference": "A",
                "valid_letters": ("A", "B"),
                "options": ("wheat", "rice"),
            },
            {
                "sample_id": "b",
                "dataset": "CDDM",
                "task_category": "diagnosis",
                "answer_mode": "short",
                "prediction": "The leaf rust.",
                "reference": "leaf rust",
            },
        ]
    )
    assert report["sample_count"] == 2
    assert report["micro"]["exact_match"] == pytest.approx(1.0)
    assert len(report["per_sample"]) == 2


def test_generation_metrics_are_finite() -> None:
    predictions = ["leaf rust on wheat", "healthy rice leaf"]
    references = ["wheat leaf rust", "healthy rice leaf"]
    assert corpus_bleu_4(predictions, references) > 0
    assert corpus_meteor(
        predictions,
        references,
        nltk_data_root="../models/baselines/runtime_dependencies/nltk_data",
    ) > 0
    cider = cider_d(predictions, references)
    assert cider["score"] > 0
    assert len(cider["per_sample"]) == 2


def test_paired_statistics_use_identical_sample_ids() -> None:
    candidate = [
        {"sample_id": "a", "dataset": "D", "task_category": "T", "exact_match": 1.0},
        {"sample_id": "b", "dataset": "D", "task_category": "T", "exact_match": 1.0},
    ]
    baseline = [
        {"sample_id": "a", "dataset": "D", "task_category": "T", "exact_match": 0.0},
        {"sample_id": "b", "dataset": "D", "task_category": "T", "exact_match": 1.0},
    ]
    result = paired_stratified_bootstrap(
        candidate,
        baseline,
        metric="exact_match",
        repeats=100,
        seed=7,
    )
    assert result["difference"] == pytest.approx(0.5)
    assert exact_mcnemar_p_value([True, True], [False, True])["discordant"] == 1
    corrected = holm_bonferroni({"a": 0.01, "b": 0.04})
    assert corrected["a"]["reject"] is True


def test_paired_statistics_can_stratify_formal_seeds() -> None:
    candidate = [
        {
            "sample_id": f"{seed}:a",
            "seed": seed,
            "dataset": "D",
            "task_category": "T",
            "exact_match": 1.0,
        }
        for seed in (1, 2, 3)
    ]
    baseline = [{**row, "exact_match": 0.0} for row in candidate]
    result = paired_stratified_bootstrap(
        candidate,
        baseline,
        metric="exact_match",
        repeats=20,
        seed=7,
        stratum_keys=("seed", "dataset", "task_category"),
    )
    assert result["difference"] == 1.0
    assert result["stratum_keys"] == ["seed", "dataset", "task_category"]


def test_duplicate_or_unmatched_rows_fail_closed() -> None:
    duplicate = {
        "sample_id": "a",
        "dataset": "D",
        "task_category": "T",
        "answer_mode": "short",
        "prediction": "x",
        "reference": "x",
    }
    with pytest.raises(ValueError, match="duplicate"):
        score_prediction_rows([duplicate, duplicate])
    with pytest.raises(ValueError, match="identical sample IDs"):
        paired_stratified_bootstrap(
            [{"sample_id": "a", "dataset": "D", "task_category": "T", "x": 1}],
            [{"sample_id": "b", "dataset": "D", "task_category": "T", "x": 1}],
            metric="x",
            repeats=2,
            seed=1,
        )
