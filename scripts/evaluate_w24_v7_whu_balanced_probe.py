#!/usr/bin/env python3
"""Fit a Train-frequency-balanced WHU head on frozen W24 v7 feature caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from agrimoe.data.stage4_cache import (
    atomic_torch_save,
    atomic_write_bytes,
    atomic_write_json,
    sha256_file,
)
from agrimoe.evaluation.linear_probe import normalize_probe_features, ordered_ids_sha256
from scripts.evaluate_track_v_linear_probe import score_probe, set_seed

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
STATUS = "W24_V7_WHU_BALANCED_PROBE_NON_TEST_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (WORKSPACE / path).resolve()


def require_sha256(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected}")
    return observed


def load_protocol(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    resolved = path.expanduser().resolve() if path.is_absolute() else resolve_path(path)
    observed = require_sha256(resolved, expected_sha256, "balanced WHU protocol")
    protocol = json.loads(resolved.read_text())
    if protocol.get("format_version") != 1 or protocol.get("status") != STATUS:
        raise ValueError("balanced WHU protocol identity differs")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_train_split") != "train"
        or boundary.get("allowed_score_split") != "development"
        or boundary.get("formal_evaluation_authorized") is not False
        or int(boundary.get("formal_or_test_forwards", -1)) != 0
        or int(boundary.get("model_parameter_updates", -1)) != 0
    ):
        raise PermissionError("balanced WHU protocol does not fail closed on Test/model updates")
    for relative, expected in protocol["implementation_sha256"].items():
        require_sha256(resolve_path(relative), str(expected), f"implementation {relative}")
    return protocol, observed


def inverse_frequency_class_weights(targets: torch.Tensor, class_count: int) -> torch.Tensor:
    if targets.ndim != 1 or class_count <= 1:
        raise ValueError("balanced WHU targets or class count are invalid")
    counts = torch.bincount(targets.long(), minlength=class_count).float()
    if counts.shape[0] != class_count or (counts <= 0).any():
        raise ValueError("balanced WHU Train must contain every registered class")
    return len(targets) / (class_count * counts)


def load_cache(
    protocol: dict[str, Any], split: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    record = protocol["feature_caches"][split]
    path = resolve_path(record["path"])
    cache_sha256 = require_sha256(path, str(record["sha256"]), f"WHU {split} cache")
    report_path = resolve_path(record["report_path"])
    report_sha256 = require_sha256(
        report_path, str(record["report_sha256"]), f"WHU {split} cache report"
    )
    report = json.loads(report_path.read_text())
    identity = report.get("identity", {})
    if (
        identity.get("protocol_sha256") != protocol["parent_feature_protocol"]["sha256"]
        or identity.get("dataset") != "whu_longkou"
        or identity.get("split") != split
    ):
        raise ValueError(f"WHU {split} cache identity differs")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("identity") != identity:
        raise ValueError(f"WHU {split} cache tensor identity differs")
    features, targets = payload.get("features"), payload.get("targets")
    sample_ids = [str(value) for value in payload.get("sample_ids", [])]
    if not isinstance(features, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError(f"WHU {split} cache lacks tensors")
    if len(features) != len(targets) or len(features) != len(sample_ids):
        raise ValueError(f"WHU {split} cache counts differ")
    if ordered_ids_sha256(sample_ids) != identity["sample_order_sha256"]:
        raise ValueError(f"WHU {split} cache sample order differs")
    return payload, {
        "path": str(path),
        "sha256": cache_sha256,
        "report_path": str(report_path),
        "report_sha256": report_sha256,
    }


def fit_balanced_head(
    features: torch.Tensor,
    targets: torch.Tensor,
    class_count: int,
    optimization: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Linear, torch.Tensor, list[dict[str, float | int]]]:
    weights = inverse_frequency_class_weights(targets, class_count)
    classifier = nn.Linear(features.shape[1], class_count).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=float(optimization["learning_rate"]),
        weight_decay=float(optimization["weight_decay"]),
        betas=tuple(float(value) for value in optimization["betas"]),
    )
    inputs = normalize_probe_features(features).to(device)
    labels = targets.long().to(device)
    history = []
    for epoch in range(int(optimization["epochs"])):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(classifier(inputs), labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("balanced WHU head produced NaN or Inf")
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "train_loss": float(loss.detach().cpu())})
    return classifier.cpu().eval(), weights, history


def json_lines(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode()


def main() -> None:
    args = parse_args()
    protocol, protocol_sha256 = load_protocol(args.protocol, args.protocol_sha256)
    if args.seed not in protocol["linear_probe"]["seeds"]:
        raise ValueError("balanced WHU seed is not preregistered")
    set_seed(args.seed)
    train, train_audit = load_cache(protocol, "train")
    development, development_audit = load_cache(protocol, "development")
    if train["features"].shape[1] != development["features"].shape[1]:
        raise ValueError("balanced WHU Train/Development feature dimensions differ")
    class_count = int(protocol["linear_probe"]["class_count"])
    classifier, weights, history = fit_balanced_head(
        train["features"],
        train["targets"],
        class_count,
        protocol["linear_probe"]["optimization"],
        torch.device(args.device),
    )
    metrics, rows = score_probe(
        classifier,
        development["features"],
        development["targets"],
        dataset="whu_longkou",
        class_count=class_count,
        threshold=0.5,
    )
    sample_ids = [str(value) for value in development["sample_ids"]]
    for row, sample_id in zip(rows, sample_ids):
        row["sample_id"] = sample_id
    result_dir = resolve_path(protocol["execution"]["output_root"]) / f"seed_{args.seed}"
    if result_dir.exists():
        raise FileExistsError(f"refusing to overwrite balanced WHU result: {result_dir}")
    result_dir.mkdir(parents=True)
    classifier_path = result_dir / "classifier.pt"
    history_path = result_dir / "history.jsonl"
    rows_path = result_dir / "per_sample.jsonl"
    report_path = result_dir / "report.json"
    atomic_torch_save(
        classifier_path,
        {
            "format_version": 1,
            "protocol_sha256": protocol_sha256,
            "seed": args.seed,
            "feature_dim": classifier.in_features,
            "class_count": classifier.out_features,
            "class_weights": weights,
            "classifier": classifier.state_dict(),
        },
    )
    atomic_write_bytes(history_path, json_lines(history))
    atomic_write_bytes(rows_path, json_lines(rows))
    report = {
        "format_version": 1,
        "status": "W24_V7_WHU_BALANCED_PROBE_DEVELOPMENT_COMPLETE",
        "formal_result": False,
        "dataset": "whu_longkou",
        "split": "development",
        "seed": args.seed,
        "sample_count": len(sample_ids),
        "sample_order_sha256": ordered_ids_sha256(sample_ids),
        "metrics": metrics,
        "class_weights_one_based": {
            str(index + 1): float(value) for index, value in enumerate(weights)
        },
        "protocol_sha256": protocol_sha256,
        "train_cache": train_audit,
        "development_cache": development_audit,
        "classifier": {"path": str(classifier_path), "sha256": sha256_file(classifier_path)},
        "history": {"path": str(history_path), "sha256": sha256_file(history_path)},
        "per_sample": {"path": str(rows_path), "sha256": sha256_file(rows_path)},
        "linear_head_optimizer_steps": len(history),
        "class_weight_source": "Train targets only",
        "model_parameter_updates": 0,
        "formal_or_test_forwards": 0,
    }
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
