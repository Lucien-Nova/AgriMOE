from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.evaluate_stage4_candidate_retained_v1 import (
    apply_stage4_task_ids,
    read_resume,
    score_rows,
    validate_execution_schedule,
)


@dataclass(frozen=True)
class _EncodedSource:
    semantics: object
    task_id: int


def test_earthvqa_sources_use_stage4_remote_task_ids() -> None:
    model_samples = [
        _EncodedSource(None, 5),
        _EncodedSource(None, 5),
    ]
    sources = [
        SimpleNamespace(dataset="EarthVQA", task_category="Basic Counting"),
        SimpleNamespace(dataset="EarthVQA", task_category="Comprehensive Analysis"),
    ]

    adjusted = apply_stage4_task_ids(model_samples, sources)

    assert [sample.task_id for sample in adjusted] == [7, 6]


def test_formal_resume_requires_frozen_identity_and_hashes(tmp_path: Path) -> None:
    path = tmp_path / "progress.jsonl"
    source = SimpleNamespace(sample_id="sample", question_id="question", dataset="AgMMU")
    row = {
        "sample_id": "sample",
        "question_id": "question",
        "dataset": "AgMMU",
        "protocol_sha256": "protocol",
        "checkpoint_sha256": "checkpoint",
    }
    path.write_text(json.dumps(row) + "\n")

    assert read_resume(
        path,
        [source],
        protocol_sha256="protocol",
        checkpoint_sha256="checkpoint",
    ) == [row]
    with pytest.raises(ValueError, match="checkpoint SHA"):
        read_resume(
            path,
            [source],
            protocol_sha256="protocol",
            checkpoint_sha256="different",
        )


def test_stage4_scorer_reports_choice_accuracy_by_mode() -> None:
    row = {
        "sample_id": "choice",
        "dataset": "AgMMU",
        "task_category": "diagnosis",
        "answer_mode": "choice",
        "prediction": "Option B",
        "reference": "rice",
        "options": ["wheat", "rice"],
        "valid_letters": ["A", "B"],
    }

    metrics = score_rows([row])

    assert metrics["micro"]["task_correct"] == 1.0
    assert metrics["by_answer_mode"]["choice"]["micro"]["task_correct"] == 1.0


def test_formal_schedule_requires_all_seeds_of_predecessor(tmp_path: Path) -> None:
    protocol = {
        "execution": {
            "dataset_order": ["cddm", "earthvqa"],
            "output_root": str(tmp_path),
        },
        "manifests": {"cddm": {}, "earthvqa": {}},
        "checkpoints": {
            "11": {"sha256": "checkpoint-11"},
            "12": {"sha256": "checkpoint-12"},
        },
    }
    assert validate_execution_schedule(
        protocol, "cddm", protocol_sha256="protocol"
    ) == []

    seed_dir = tmp_path / "seed_11"
    seed_dir.mkdir()
    (seed_dir / "cddm.json").write_text(
        json.dumps(
            {
                "status": "STAGE4_ANSWER_MODE_FORMAL_COMPLETED",
                "seed": 11,
                "protocol_sha256": "protocol",
                "checkpoint_sha256": "checkpoint-11",
            }
        )
    )
    with pytest.raises(ValueError, match="missing predecessor"):
        validate_execution_schedule(
            protocol, "earthvqa", protocol_sha256="protocol"
        )


def test_formal_schedule_rejects_incomplete_or_duplicate_order(tmp_path: Path) -> None:
    protocol = {
        "execution": {
            "dataset_order": ["cddm", "cddm"],
            "output_root": str(tmp_path),
        },
        "manifests": {"cddm": {}, "earthvqa": {}},
        "checkpoints": {},
    }

    with pytest.raises(ValueError, match="every manifest exactly once"):
        validate_execution_schedule(
            protocol, "cddm", protocol_sha256="protocol"
        )
