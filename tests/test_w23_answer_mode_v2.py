from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

from agrimoe.data.formal import FormalEvaluationSample
from scripts import evaluate_uft_r2s_w23_retained_v2 as evaluator


@dataclass(frozen=True)
class _ModelSample:
    question: str


def _source(answer_mode: str, answer: str, options: tuple[str, ...] = ()) -> FormalEvaluationSample:
    letters = tuple(chr(ord("A") + index) for index in range(len(options)))
    return FormalEvaluationSample(
        sample_id="sample-1",
        question_id="question-1",
        dataset="AgMMU",
        split="filtered_eval",
        task_category="diagnosis",
        question="Which answer is correct?",
        answer=answer,
        image_paths=(Path("/tmp/image.png"),),
        answer_mode=answer_mode,
        options=options,
        valid_letters=letters,
    )


def test_formal_samples_put_choice_options_in_model_prompt(monkeypatch) -> None:
    source = _source("choice", "rice", ("wheat", "rice"))
    model_sample = _ModelSample(question=source.question)
    monkeypatch.setattr(
        evaluator.retained,
        "build_samples",
        lambda dataset, embeddings: [model_sample],
    )

    samples = evaluator.formal_samples(SimpleNamespace(samples=[source]), torch.zeros(1, 4))

    assert "A. wheat" in samples[0].question
    assert "B. rice" in samples[0].question
    assert "only one uppercase option letter" in samples[0].question


def test_mode_metrics_use_choice_and_multi_choice_accuracy() -> None:
    rows = [
        {
            "sample_id": "choice",
            "dataset": "AgMMU",
            "task_category": "diagnosis",
            "answer_mode": "choice",
            "prediction": "Option B",
            "reference": "rice",
            "options": ["wheat", "rice"],
            "valid_letters": ["A", "B"],
        },
        {
            "sample_id": "multi",
            "dataset": "AgroMind",
            "task_category": "SC",
            "answer_mode": "multi_choice",
            "prediction": "Answers: C and A",
            "reference": "['A', 'C']",
            "options": ["one", "two", "three"],
            "valid_letters": ["A", "B", "C"],
        },
    ]

    by_mode = evaluator._mode_rows(rows, "prediction")

    assert by_mode["choice"]["micro"]["task_correct"] == 1.0
    assert by_mode["multi_choice"]["micro"]["task_correct"] == 1.0
