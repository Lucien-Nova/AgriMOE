#!/usr/bin/env python3
"""Select one native adaptation checkpoint using frozen Calibration only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--calibration-root", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def dataset_macro(per_task: dict[str, Any], dataset: str, metric: str) -> float:
    values = [
        float(row[metric])
        for task, row in per_task.items()
        if task.startswith(dataset + "::")
    ]
    if not values:
        raise ValueError(f"Calibration report has no {dataset} tasks")
    return sum(values) / len(values)


def main() -> None:
    args = parse_args()
    results = []
    for epoch in range(1, 5):
        epoch_dir = args.calibration_root / f"epoch_{epoch:02d}"
        report_path = epoch_dir / "report" / "calibration_report.json"
        predictions_path = epoch_dir / "predictions.jsonl"
        checkpoint = args.training_root / f"checkpoint_epoch_{epoch:02d}"
        adapter_name = "adapter_model.safetensors" if args.model_id == "agrichat_7b" else "adaptation.pt"
        adapter_path = checkpoint / adapter_name
        if not report_path.is_file() or not predictions_path.is_file() or not adapter_path.is_file():
            raise FileNotFoundError(f"incomplete native adaptation Calibration epoch {epoch}")
        report = json.loads(report_path.read_text())
        if report.get("sample_count") != 2283 or report.get("sealed_test_forward_count") != 0:
            raise ValueError(f"native adaptation Calibration audit failed at epoch {epoch}")
        per_task = report["metrics"]["per_task"]
        dataset_metrics = {}
        for dataset in ("CDDM", "PlantExpertVQA"):
            dataset_metrics[dataset] = {
                "macro_task_token_f1": dataset_macro(per_task, dataset, "token_f1"),
                "macro_task_rouge_l": dataset_macro(per_task, dataset, "rouge_l"),
            }
        selection_token_f1 = sum(
            row["macro_task_token_f1"] for row in dataset_metrics.values()
        ) / 2
        tie_break_rouge_l = sum(
            row["macro_task_rouge_l"] for row in dataset_metrics.values()
        ) / 2
        results.append(
            {
                "candidate_id": f"native_epoch_{epoch:02d}",
                "epoch": epoch,
                "dataset_metrics": dataset_metrics,
                "selection_token_f1": selection_token_f1,
                "tie_break_rouge_l": tie_break_rouge_l,
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_adapter_sha256": file_sha256(adapter_path),
                "predictions_sha256": file_sha256(predictions_path),
                "calibration_report_sha256": file_sha256(report_path),
            }
        )
    winner = max(
        results,
        key=lambda row: (
            row["selection_token_f1"],
            row["tie_break_rouge_l"],
            -row["epoch"],
        ),
    )
    output = {
        "schema_version": 1,
        "scope": "native target-adaptation checkpoint selection on frozen Calibration",
        "model_id": args.model_id,
        "seed": 20260891,
        "selection_rule": "mean of CDDM and PlantExpertVQA macro-task Token-F1; ROUGE-L then earliest epoch",
        "results": results,
        "winner": winner,
        "sealed_test_forward_count": 0,
        "formal_three_seed_authorized": False,
    }
    atomic_json(args.output, output)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
