"""Fail-closed, resumable Calibration execution shared by formal VLM wrappers."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from agrimoe.data.formal import FormalEvaluationSample
from agrimoe.data.track_b import TrackBSample
from agrimoe.evaluation.formal_vlm import (
    FormalPrompt,
    bertscore_f1,
    build_formal_prompt,
    cider_d,
    corpus_bleu_4,
    corpus_meteor,
    score_prediction_rows,
)


@dataclass(frozen=True)
class FormalRunnerSample:
    """Model-independent sample passed to a native VLM wrapper without its reference."""

    sample_id: str
    question_id: str
    dataset: str
    split: str
    task_category: str
    question: str
    reference: str
    image_paths: tuple[Path, ...]
    answer_mode: str
    options: tuple[str, ...] = ()
    valid_letters: tuple[str, ...] = ()
    image_labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class FormalInferenceSample:
    """Reference-free view passed across the model-wrapper trust boundary."""

    sample_id: str
    question_id: str
    dataset: str
    split: str
    task_category: str
    question: str
    image_paths: tuple[Path, ...]
    answer_mode: str
    options: tuple[str, ...] = ()
    valid_letters: tuple[str, ...] = ()
    image_labels: tuple[str, ...] = ()


class FormalModelAdapter(Protocol):
    """Native model wrapper used by the common prompt and result engine."""

    model_id: str
    native_multi_image: bool

    def generate(self, sample: FormalInferenceSample, prompt: FormalPrompt) -> str:
        """Generate one answer without receiving the reference answer."""


def from_track_b_sample(sample: TrackBSample, *, split: str) -> FormalRunnerSample:
    """Convert a frozen Track B Train/Calibration sample to the common runner schema."""

    return FormalRunnerSample(
        sample_id=f"{sample.dataset}:{sample.question_id}",
        question_id=sample.question_id,
        dataset=sample.dataset,
        split=split,
        task_category=sample.task,
        question=sample.question,
        reference=sample.answer,
        image_paths=(sample.image_path,),
        answer_mode=sample.answer_mode,
    )


def from_retained_sample(sample: FormalEvaluationSample) -> FormalRunnerSample:
    """Convert a source-verified retained sample without changing image order."""

    return FormalRunnerSample(
        sample_id=sample.sample_id,
        question_id=sample.question_id,
        dataset=sample.dataset,
        split=sample.split,
        task_category=sample.task_category,
        question=sample.question,
        reference=sample.answer,
        image_paths=sample.image_paths,
        answer_mode=sample.answer_mode,
        options=sample.options,
        valid_letters=sample.valid_letters,
        image_labels=sample.image_labels,
    )


def image_layout_text(sample: FormalRunnerSample) -> str | None:
    """Describe registered multi-image labels without changing their source order."""

    if len(sample.image_paths) <= 1:
        return None
    if len(sample.image_labels) != len(sample.image_paths):
        raise ValueError(f"multi-image labels are missing: {sample.sample_id}")
    return "Images are provided in this order: " + ", ".join(sample.image_labels) + "."


def inference_view(sample: FormalRunnerSample) -> FormalInferenceSample:
    """Remove the reference before invoking any model-specific code."""

    return FormalInferenceSample(
        sample_id=sample.sample_id,
        question_id=sample.question_id,
        dataset=sample.dataset,
        split=sample.split,
        task_category=sample.task_category,
        question=sample.question,
        image_paths=sample.image_paths,
        answer_mode=sample.answer_mode,
        options=sample.options,
        valid_letters=sample.valid_letters,
        image_labels=sample.image_labels,
    )


def _prediction_row(
    sample: FormalRunnerSample, prediction: str, *, model_id: str
) -> dict[str, Any]:
    return {
        "sample_id": sample.sample_id,
        "question_id": sample.question_id,
        "dataset": sample.dataset,
        "split": sample.split,
        "task_category": sample.task_category,
        "question": sample.question,
        "reference": sample.reference,
        "image_paths": [str(path) for path in sample.image_paths],
        "prediction": str(prediction).strip(),
        "answer_mode": sample.answer_mode,
        "options": list(sample.options),
        "valid_letters": list(sample.valid_letters),
        "image_labels": list(sample.image_labels),
        "model_id": model_id,
    }


def _read_resume_rows(
    path: Path, samples: Sequence[FormalRunnerSample], model_id: str
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) > len(samples):
        raise ValueError("Calibration resume file contains too many predictions")
    for position, row in enumerate(rows):
        sample = samples[position]
        identity = (
            str(row.get("sample_id")),
            str(row.get("dataset")),
            str(row.get("question_id")),
            str(row.get("model_id")),
        )
        expected = (sample.sample_id, sample.dataset, sample.question_id, model_id)
        if identity != expected:
            raise ValueError(
                f"Calibration resume identity drift at row {position}: {identity} != {expected}"
            )
    return rows


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def score_formal_runner_rows(
    rows: Sequence[dict[str, Any]],
    *,
    bertscore_model: Path,
    nltk_data_root: Path,
    metric_device: str,
    bertscore_batch_size: int = 32,
) -> dict[str, Any]:
    """Apply all frozen task and open-generation metrics to one prediction file."""

    metrics = score_prediction_rows(rows)
    generation_rows = [
        row for row in rows if row["answer_mode"] in {"short", "generation"}
    ]
    if generation_rows:
        predictions = [str(row["prediction"]) for row in generation_rows]
        references = [str(row["reference"]) for row in generation_rows]
        bert_scores = bertscore_f1(
            predictions,
            references,
            model_path=str(bertscore_model),
            device=metric_device,
            batch_size=bertscore_batch_size,
        )
        metrics["generation"] = {
            "sample_count": len(generation_rows),
            "bleu_4": corpus_bleu_4(predictions, references),
            "meteor": corpus_meteor(
                predictions, references, nltk_data_root=str(nltk_data_root)
            ),
            "cider_d": cider_d(predictions, references)["score"],
            "bertscore_f1": float(np.mean(bert_scores)),
        }
    else:
        metrics["generation"] = None
    return metrics


def run_calibration(
    adapter: FormalModelAdapter,
    samples: Sequence[FormalRunnerSample],
    *,
    output_dir: Path,
    bertscore_model: Path,
    nltk_data_root: Path,
    metric_device: str = "cuda",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run and score Calibration only; retained Test authorization is intentionally absent."""

    if not samples:
        raise ValueError("formal Calibration requires at least one sample")
    if any(sample.split != "calibration" for sample in samples):
        raise PermissionError("the Calibration runner refuses non-Calibration samples")
    sample_ids = [sample.sample_id for sample in samples]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("formal Calibration contains duplicate model-independent sample IDs")
    raw_path = output_dir / "predictions.jsonl"
    rows = _read_resume_rows(raw_path, samples, adapter.model_id)
    for position in range(len(rows), len(samples)):
        sample = samples[position]
        if len(sample.image_paths) > 1 and not adapter.native_multi_image:
            raise ValueError(
                "single-image wrappers require a registered grid before model forward: "
                f"{sample.sample_id}"
            )
        for image_path in sample.image_paths:
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
        prompt = build_formal_prompt(
            sample.question,
            answer_mode=sample.answer_mode,
            options=sample.options,
            valid_letters=sample.valid_letters,
            image_layout=image_layout_text(sample),
        )
        prediction = adapter.generate(inference_view(sample), prompt)
        row = _prediction_row(sample, prediction, model_id=adapter.model_id)
        _append_jsonl(raw_path, row)
        rows.append(row)
        if (position + 1) % 25 == 0 or position + 1 == len(samples):
            print(f"calibration={position + 1}/{len(samples)}", flush=True)
    metrics = score_formal_runner_rows(
        rows,
        bertscore_model=bertscore_model,
        nltk_data_root=nltk_data_root,
        metric_device=metric_device,
    )
    report = {
        "schema_version": 1,
        "scope": "Track A/B/C shared Calibration execution",
        "model_id": adapter.model_id,
        "split_role": "calibration",
        "sample_count": len(rows),
        "sealed_test_forward_count": 0,
        "independent_holdout_forward_count": 0,
        "metrics": metrics,
        "metadata": metadata or {},
        "prediction_file": str(raw_path),
    }
    _atomic_json(output_dir / "calibration_report.json", report)
    return report


__all__ = [
    "FormalModelAdapter",
    "FormalInferenceSample",
    "FormalRunnerSample",
    "from_retained_sample",
    "from_track_b_sample",
    "image_layout_text",
    "inference_view",
    "run_calibration",
    "score_formal_runner_rows",
]
