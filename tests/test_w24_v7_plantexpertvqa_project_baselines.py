from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from scripts import (
    compare_uft_r2s_w24_v7_plantexpertvqa_project_baselines as comparison,
)


def source_row(sample_id: str, prediction: str, reference: str) -> dict:
    return {
        "sample_id": sample_id,
        "question_id": f"question-{sample_id}",
        "dataset": "PlantExpertVQA",
        "split": "test",
        "task_category": "PlantExpertVQA::Specific Disease Identification",
        "question": f"question {sample_id}",
        "prediction": prediction,
        "reference": reference,
        "answer_mode": "generation",
        "options": [],
        "valid_letters": [],
    }


def fake_score(rows: list[dict]) -> dict:
    per_sample = []
    for row in rows:
        correct = float(row["prediction"] == row["reference"])
        per_sample.append(
            {
                "sample_id": row["sample_id"],
                "task_correct": correct,
                "exact_match": correct,
                "token_f1": correct,
                "rouge_l": correct,
            }
        )
    mean = sum(row["task_correct"] for row in per_sample) / len(per_sample)
    micro = {
        "task_correct": mean,
        "exact_match": mean,
        "token_f1": mean,
        "rouge_l": mean,
    }
    return {
        "sample_count": len(rows),
        "micro": micro,
        "macro_task": micro,
        "per_task": {},
        "per_sample": per_sample,
        "bbox": None,
    }


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_merge_requires_exact_source_identity_and_order(monkeypatch) -> None:
    monkeypatch.setattr(comparison, "SAMPLE_COUNT", 2)
    current = [source_row("a", "A", "A"), source_row("b", "B", "B")]
    baseline = [source_row("a", "old", "A"), source_row("b", "old", "B")]
    merged = comparison.merge_baseline_predictions(current, baseline, ["a", "b"])
    assert [row["prediction"] for row in merged] == ["old", "old"]
    assert [row["reference"] for row in merged] == ["A", "B"]

    baseline[1]["question"] = "changed"
    with pytest.raises(ValueError, match="source identity changed"):
        comparison.merge_baseline_predictions(current, baseline, ["a", "b"])


def test_merge_rejects_non_exact_retained_sequence(monkeypatch) -> None:
    monkeypatch.setattr(comparison, "SAMPLE_COUNT", 2)
    current = [source_row("a", "A", "A"), source_row("b", "B", "B")]
    baseline = [source_row("b", "old", "B"), source_row("a", "old", "A")]
    with pytest.raises(ValueError, match="exact retained sample sequence"):
        comparison.merge_baseline_predictions(current, baseline, ["a", "b"])


def test_paired_bootstrap_is_deterministic() -> None:
    current = fake_score([source_row("a", "A", "A"), source_row("b", "B", "B")])
    baseline = fake_score([source_row("a", "wrong", "A"), source_row("b", "B", "B")])
    first = comparison.paired_bootstrap(current, baseline, seed=7, repeats=100)
    second = comparison.paired_bootstrap(current, baseline, seed=7, repeats=100)
    assert first == second
    assert first["metrics"]["task_correct"]["difference"] == pytest.approx(0.5)


def test_build_report_verifies_frozen_sources_and_current_contract(
    tmp_path: Path, monkeypatch
) -> None:
    sample_ids = ["a", "b", "c"]
    manifest_path = tmp_path / "manifest.json"
    write_json(
        manifest_path,
        {"records": [{"sample_id": sample_id} for sample_id in sample_ids]},
    )
    monkeypatch.setattr(comparison, "SAMPLE_COUNT", len(sample_ids))
    monkeypatch.setattr(
        comparison,
        "MANIFEST",
        {"path": manifest_path, "sha256": comparison.sha256_file(manifest_path),},
    )
    monkeypatch.setattr(
        comparison,
        "CURRENT_IDENTITY",
        {
            "protocol_sha256": "protocol",
            "checkpoint_sha256": "checkpoint",
            "manifest_sha256": comparison.sha256_file(manifest_path),
        },
    )
    monkeypatch.setattr(comparison, "score_prediction_rows", fake_score)
    monkeypatch.setattr(comparison, "BOOTSTRAP_REPEATS", 50)

    current_rows = [
        source_row("a", "A", "A"),
        source_row("b", "B", "B"),
        source_row("c", "C", "C"),
    ]
    current_metrics = fake_score(current_rows)
    current_path = tmp_path / "current.json"
    write_json(
        current_path,
        {
            "status": "W24_V7_FORMAL_DATASET_COMPLETED",
            "dataset_key": "plantexpertvqa",
            "dataset": "PlantExpertVQA",
            "split": "test",
            "sample_count": len(sample_ids),
            "protocol": {"sha256": "protocol"},
            "manifest": {"sha256": comparison.sha256_file(manifest_path)},
            "checkpoint_audit": {"sha256": "checkpoint"},
            "evaluation_role": {"selection_use": "report_only"},
            "policy_audit": {
                "result_use": "report_only",
                "optimizer_steps": 0,
                "parameter_updates": 0,
                "parameter_prompt_scorer_checkpoint_selection_from_result": False,
            },
            "metrics": {"micro": current_metrics["micro"]},
            "predictions": current_rows,
        },
    )

    specifications = {}
    for seed, predictions in ((1, ["wrong", "B", "C"]), (2, ["wrong"] * 3)):
        rows = [
            source_row(sample_id, prediction, reference)
            for sample_id, prediction, reference in zip(
                sample_ids, predictions, ["A", "B", "C"]
            )
        ]
        predictions_path = tmp_path / f"seed-{seed}.jsonl"
        result_path = tmp_path / f"seed-{seed}.json"
        write_jsonl(predictions_path, rows)
        write_json(
            result_path,
            {
                "status": "STAGE4_ANSWER_MODE_FORMAL_COMPLETED",
                "seed": seed,
                "dataset": "PlantExpertVQA",
                "split": "test",
                "sample_count": len(sample_ids),
                "predictions_jsonl": str(predictions_path.resolve()),
                "policy_audit": {
                    "optimizer_steps": 0,
                    "parameter_updates": 0,
                    "formal_test_forwards": len(sample_ids),
                },
            },
        )
        specifications[seed] = {
            "result": result_path,
            "result_sha256": comparison.sha256_file(result_path),
            "predictions": predictions_path,
            "predictions_sha256": comparison.sha256_file(predictions_path),
        }
    monkeypatch.setattr(comparison, "BASELINES", specifications)

    report = comparison.build_report(current_path)
    assert report["comparison_valid"] is True
    assert report["sample_count"] == 3
    assert report["decision"]["best_frozen_project_baseline_label"].endswith("1")
    assert report["decision"]["current_is_project_tested_sota_on_exact_retained_subset"]
    assert report["policy_audit"]["model_forwards"] == 0

    predictions_path = Path(specifications[1]["predictions"])
    predictions_path.write_text(predictions_path.read_text() + "\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        comparison.build_report(current_path)


def test_wait_for_current_and_refuse_overwrite(tmp_path: Path, monkeypatch) -> None:
    current = tmp_path / "current.json"

    def create_current(_: float) -> None:
        current.write_text("{}")

    monkeypatch.setattr(comparison.time, "sleep", create_current)
    comparison.wait_for_current(current, 0.1)
    assert current.exists()
    with pytest.raises(ValueError, match="must be positive"):
        comparison.wait_for_current(current, 0.0)

    output = tmp_path / "existing.json"
    output.write_text("{}")
    monkeypatch.setattr(
        comparison,
        "parse_args",
        lambda: argparse.Namespace(
            current=current, output=output, wait_for_current=False, poll_seconds=1.0,
        ),
    )
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        comparison.main()
