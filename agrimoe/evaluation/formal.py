"""Strict text-generation scorers for retained formal evaluation samples."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from rouge_score.rouge_scorer import RougeScorer

from agrimoe.data.formal import FormalEvaluationSample, normalized_formal_text


def _answer_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalized_formal_text(text))


def formal_exact_match(prediction: str, reference: str) -> float:
    return float(_answer_tokens(prediction) == _answer_tokens(reference))


def formal_token_f1(prediction: str, reference: str) -> float:
    predicted = Counter(_answer_tokens(prediction))
    target = Counter(_answer_tokens(reference))
    if not predicted or not target:
        return float(predicted == target)
    overlap = sum((predicted & target).values())
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(target.values())
    return 2 * precision * recall / max(precision + recall, 1e-12)


def _multiple_choice_option(text: str) -> str | None:
    normalized = normalized_formal_text(text)
    if normalized in {"a", "b", "c", "d"}:
        return normalized.upper()
    matches = re.findall(r"(?:answer|option|choice)(?:\s+is|\s*:)?\s*([a-d])\b", normalized)
    return matches[0].upper() if len(set(matches)) == 1 else None


def _score_rows(rows: Sequence[dict[str, Any]]) -> dict[str, float | int]:
    rouge = RougeScorer(["rougeL"], use_stemmer=True)
    exact = [formal_exact_match(row["prediction"], row["reference"]) for row in rows]
    token_f1 = [formal_token_f1(row["prediction"], row["reference"]) for row in rows]
    rouge_l = [
        rouge.score(row["reference"], row["prediction"])["rougeL"].fmeasure
        for row in rows
    ]
    multiple_choice = [
        row
        for row in rows
        if normalized_formal_text(row["reference"]) in {"a", "b", "c", "d"}
    ]
    result: dict[str, float | int] = {
        "sample_count": len(rows),
        "exact_match": mean(exact),
        "token_f1": mean(token_f1),
        "rouge_l": mean(rouge_l),
        "multiple_choice_count": len(multiple_choice),
    }
    if multiple_choice:
        result["multiple_choice_accuracy"] = mean(
            _multiple_choice_option(row["prediction"])
            == normalized_formal_text(row["reference"]).upper()
            for row in multiple_choice
        )
    return result


def score_formal_predictions(
    samples: Sequence[FormalEvaluationSample], predictions: Mapping[str, str]
) -> dict[str, Any]:
    """Score exactly one prediction per retained question without silent dropping."""

    if not samples:
        raise ValueError("cannot score an empty retained evaluation set")
    dataset_splits = {(sample.dataset, sample.split) for sample in samples}
    if len(dataset_splits) != 1:
        raise ValueError("formal scorer requires one dataset split at a time")
    expected_ids = [sample.question_id for sample in samples]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("retained evaluation samples contain duplicate question IDs")
    missing = sorted(set(expected_ids) - set(predictions))
    unexpected = sorted(set(predictions) - set(expected_ids))
    if missing or unexpected:
        raise ValueError(
            "prediction IDs do not exactly match retained samples: "
            f"missing={missing[:3]} unexpected={unexpected[:3]}"
        )
    blank = [question_id for question_id, value in predictions.items() if not str(value).strip()]
    if blank:
        raise ValueError(f"blank formal predictions are not allowed: {blank[:3]}")

    rows = [
        {
            "question_id": sample.question_id,
            "task_category": sample.task_category,
            "prediction": str(predictions[sample.question_id]),
            "reference": sample.answer,
        }
        for sample in samples
    ]
    task_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        task_rows[row["task_category"]].append(row)
    return {
        "dataset": samples[0].dataset,
        "split": samples[0].split,
        "overall": _score_rows(rows),
        "by_task": {
            task: _score_rows(group) for task, group in sorted(task_rows.items())
        },
        "question_order": expected_ids,
    }
