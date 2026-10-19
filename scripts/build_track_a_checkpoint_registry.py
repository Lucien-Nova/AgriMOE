#!/usr/bin/env python3
"""Freeze every completed Track A Development best-checkpoint and training artifact hash."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch

from agrimoe.evaluation import file_sha256

TASK_GROUPS = (
    ("bigearthnet", "rgb", "V0"),
    ("bigearthnet", "rgb", "V1"),
    ("bigearthnet", "rgb", "V2"),
    ("bigearthnet", "rgb", "V3"),
    ("bigearthnet", "rgb", "V7"),
    ("bigearthnet", "msi", "V2"),
    ("bigearthnet", "msi", "V3"),
    ("bigearthnet", "msi", "V4"),
    ("bigearthnet", "msi", "V7"),
    ("salinas", "hsi", "V5"),
    ("indian_pines", "hsi", "V5"),
)
SEEDS = (20260727, 20260728, 20260729)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--training-root",
        type=Path,
        default=Path("outputs/formal_comparisons_v1/track_a/development"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "configs/formal_comparisons/stage1/track_a_development_checkpoints_v1.json"
        ),
    )
    return parser.parse_args()


def relative_path(path: Path, project: Path) -> str:
    return str(path.resolve().relative_to(project.resolve()))


def read_history(path: Path) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if [record.get("epoch") for record in records] != list(range(10)):
        raise RuntimeError(f"training history is not exactly epochs 0..9: {path}")
    if any(record.get("development", {}).get("sample_count", 0) <= 0 for record in records):
        raise RuntimeError(f"training history contains an empty Development epoch: {path}")
    return records


def audit_run(run_dir: Path, project: Path) -> dict[str, Any]:
    required = {
        name: run_dir / name
        for name in (
            "run_config.json",
            "history.jsonl",
            "summary.json",
            "checkpoint_best.pt",
        )
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"completed run is missing artifacts {missing}: {run_dir}")
    run_config = json.loads(required["run_config.json"].read_text())
    summary = json.loads(required["summary.json"].read_text())
    history = read_history(required["history.jsonl"])
    if run_config.get("formal_result") is not False or run_config.get("smoke") is not False:
        raise RuntimeError(f"checkpoint registry accepts only full Development runs: {run_dir}")
    if run_config.get("sealed_test_forward_count") != 0:
        raise RuntimeError(f"training run accessed sealed test data: {run_dir}")
    selected = min(
        history,
        key=lambda record: (
            float(record["development"]["masked_mse"]),
            int(record["epoch"]),
        ),
    )
    selected_epoch = int(selected["epoch"])
    selected_mse = float(selected["development"]["masked_mse"])
    if summary.get("best_epoch") != selected_epoch:
        raise RuntimeError(f"summary best epoch differs from complete history: {run_dir}")
    if float(summary.get("best_development_masked_mse")) != selected_mse:
        raise RuntimeError(f"summary best MSE differs from complete history: {run_dir}")

    # Loading metadata proves checkpoint_best is the selected epoch, not merely a renamed file.
    checkpoint = torch.load(required["checkpoint_best.pt"], map_location="cpu", weights_only=False)
    if int(checkpoint.get("epoch", -1)) != selected_epoch:
        raise RuntimeError(f"best checkpoint epoch differs from summary: {run_dir}")
    if checkpoint.get("encoder_model_id") != summary.get("model_id"):
        raise RuntimeError(f"best checkpoint encoder differs from summary: {run_dir}")
    if checkpoint.get("modality") != summary.get("modality"):
        raise RuntimeError(f"best checkpoint modality differs from summary: {run_dir}")
    if float(checkpoint.get("best_development_mse")) != selected_mse:
        raise RuntimeError(f"best checkpoint MSE differs from history: {run_dir}")
    return {
        "run_dir": relative_path(run_dir, project),
        "dataset": str(summary["dataset"]),
        "modality": str(summary["modality"]),
        "model_code": str(run_config["model_code"]),
        "model_id": str(summary["model_id"]),
        "seed": int(summary["seed"]),
        "best_epoch": selected_epoch,
        "best_development_masked_mse": selected_mse,
        "development_sample_count": int(run_config["development_sample_count"]),
        "protocol_sha256": str(run_config["protocol_sha256"]),
        "sealed_test_forward_count": 0,
        "artifacts": {
            name: {
                "path": relative_path(path, project),
                "sha256": file_sha256(path),
            }
            for name, path in required.items()
        },
    }


def main() -> None:
    args = parse_args()
    project = args.project.expanduser().resolve()
    training_root = (
        args.training_root.expanduser().resolve()
        if args.training_root.is_absolute()
        else (project / args.training_root).resolve()
    )
    output = (
        args.output.expanduser().resolve()
        if args.output.is_absolute()
        else (project / args.output).resolve()
    )
    if output.exists():
        raise FileExistsError(f"checkpoint registry already exists: {output}")
    records = []
    for dataset, modality, model_code in TASK_GROUPS:
        for seed in SEEDS:
            run_dir = training_root / dataset / modality / model_code / f"seed_{seed}"
            records.append(audit_run(run_dir, project))
    protocol_hashes = {record["protocol_sha256"] for record in records}
    if len(protocol_hashes) != 1:
        raise RuntimeError("completed runs do not share one training protocol SHA-256")
    payload = {
        "schema_version": 1,
        "status": "frozen-development-checkpoints",
        "sealed_test_allowed": False,
        "selection_rule": "minimum complete-Development masked MSE; earliest epoch tie-break",
        "training_protocol_sha256": protocol_hashes.pop(),
        "seeds": list(SEEDS),
        "task_groups": [list(group) for group in TASK_GROUPS],
        "record_count": len(records),
        "records": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, output)
    print(json.dumps({"output": str(output), "record_count": len(records)}, indent=2))


if __name__ == "__main__":
    main()
