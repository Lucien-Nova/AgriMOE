#!/usr/bin/env python3
"""Fit enhanced Train-only heads on frozen W24 v7 BigEarthNet features."""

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
from agrimoe.evaluation.linear_probe import multilabel_probe_metrics, ordered_ids_sha256
from scripts.evaluate_track_v_linear_probe import set_seed

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
STATUS = "W24_V7_BIGEARTHNET_ENHANCED_PROBE_NON_TEST_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--head", choices=("linear", "mlp"), required=True)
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


def validate_data_boundary(protocol: dict[str, Any]) -> None:
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_train_split") != "train"
        or boundary.get("allowed_score_split") != "development"
        or boundary.get("formal_evaluation_authorized") is not False
        or int(boundary.get("formal_or_test_forwards", -1)) != 0
        or int(boundary.get("model_parameter_updates", -1)) != 0
        or int(boundary.get("new_visual_forwards", -1)) != 0
    ):
        raise PermissionError("enhanced BigEarthNet protocol does not fail closed")


def load_protocol(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    resolved = path.expanduser().resolve() if path.is_absolute() else resolve_path(path)
    observed = require_sha256(resolved, expected_sha256, "enhanced BigEarthNet protocol")
    protocol = json.loads(resolved.read_text())
    if protocol.get("format_version") != 1 or protocol.get("status") != STATUS:
        raise ValueError("enhanced BigEarthNet protocol identity differs")
    validate_data_boundary(protocol)
    for relative, expected in protocol["implementation_sha256"].items():
        require_sha256(resolve_path(relative), str(expected), f"implementation {relative}")
    return protocol, observed


def load_cache(
    protocol: dict[str, Any], split: str
) -> tuple[dict[str, Any], dict[str, str]]:
    record = protocol["feature_caches"][split]
    path = resolve_path(record["path"])
    cache_sha256 = require_sha256(path, str(record["sha256"]), f"BigEarthNet {split} cache")
    report_path = resolve_path(record["report_path"])
    report_sha256 = require_sha256(
        report_path, str(record["report_sha256"]), f"BigEarthNet {split} report"
    )
    report = json.loads(report_path.read_text())
    identity = report.get("identity", {})
    if (
        identity.get("protocol_sha256") != protocol["parent_feature_protocol"]["sha256"]
        or identity.get("dataset") != "bigearthnet"
        or identity.get("split") != split
    ):
        raise ValueError(f"BigEarthNet {split} cache identity differs")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("identity") != identity:
        raise ValueError(f"BigEarthNet {split} cache tensor identity differs")
    features, targets = payload.get("features"), payload.get("targets")
    sample_ids = [str(value) for value in payload.get("sample_ids", [])]
    if not isinstance(features, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError(f"BigEarthNet {split} cache lacks tensors")
    if features.ndim != 2 or targets.ndim != 2 or len(features) != len(targets):
        raise ValueError(f"BigEarthNet {split} cache shapes differ")
    if len(features) != len(sample_ids):
        raise ValueError(f"BigEarthNet {split} cache counts differ")
    if ordered_ids_sha256(sample_ids) != identity["sample_order_sha256"]:
        raise ValueError(f"BigEarthNet {split} cache sample order differs")
    if not torch.isfinite(features).all() or not torch.isfinite(targets).all():
        raise FloatingPointError(f"BigEarthNet {split} cache contains NaN or Inf")
    return payload, {
        "path": str(path),
        "sha256": cache_sha256,
        "report_path": str(report_path),
        "report_sha256": report_sha256,
    }


def fit_zscore_stats(features: torch.Tensor, epsilon: float) -> tuple[torch.Tensor, torch.Tensor]:
    if features.ndim != 2 or len(features) == 0 or epsilon <= 0:
        raise ValueError("z-score inputs or epsilon are invalid")
    mean = features.float().mean(dim=0)
    scale = features.float().std(dim=0, unbiased=False).clamp_min(epsilon)
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all():
        raise FloatingPointError("z-score statistics contain NaN or Inf")
    return mean, scale


def apply_zscore(
    features: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    if features.ndim != 2 or mean.shape != scale.shape or mean.shape != features.shape[1:]:
        raise ValueError("z-score feature and statistic shapes differ")
    normalized = (features.float() - mean) / scale
    if not torch.isfinite(normalized).all():
        raise FloatingPointError("z-score features contain NaN or Inf")
    return normalized


def positive_weights(targets: torch.Tensor, maximum: float) -> torch.Tensor:
    if targets.ndim != 2 or maximum < 1:
        raise ValueError("multi-label targets or positive-weight cap are invalid")
    positives = targets.float().sum(dim=0)
    if (positives <= 0).any() or (positives >= len(targets)).any():
        raise ValueError("every Train class must contain positive and negative examples")
    return ((len(targets) - positives) / positives).clamp(max=maximum)


def build_head(name: str, feature_dim: int, class_count: int, hidden_dim: int) -> nn.Module:
    if feature_dim <= 0 or class_count <= 1:
        raise ValueError("enhanced-head dimensions are invalid")
    if name == "linear":
        return nn.Linear(feature_dim, class_count)
    if name == "mlp" and hidden_dim > 0:
        return nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, class_count),
        )
    raise ValueError(f"unsupported enhanced head: {name}")


def fit_head(
    name: str,
    features: torch.Tensor,
    targets: torch.Tensor,
    config: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, float | int]], int]:
    if device.type != "cpu":
        raise ValueError("enhanced BigEarthNet heads are preregistered for CPU execution")
    class_count = targets.shape[1]
    mean, scale = fit_zscore_stats(features, float(config["normalization_epsilon"]))
    inputs = apply_zscore(features, mean, scale).to(device)
    labels = targets.float().to(device)
    model = build_head(
        name, inputs.shape[1], class_count, int(config.get("hidden_dim", 0))
    ).to(device)
    weights = positive_weights(targets, float(config["maximum_positive_weight"]))
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights.to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        betas=tuple(float(value) for value in config["betas"]),
    )
    batch_size = int(config["batch_size"])
    epochs = int(config["epochs"])
    if batch_size <= 0 or epochs <= 0:
        raise ValueError("enhanced-head batch size or epochs are invalid")
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    history: list[dict[str, float | int]] = []
    optimizer_steps = 0
    for epoch in range(epochs):
        if batch_size >= len(inputs):
            batches = (torch.arange(len(inputs)),)
        else:
            batches = torch.randperm(len(inputs), generator=generator).split(batch_size)
        weighted_loss_sum = 0.0
        sample_count = 0
        for indices in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs[indices]), labels[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError("enhanced BigEarthNet head produced NaN or Inf")
            loss.backward()
            optimizer.step()
            optimizer_steps += 1
            weighted_loss_sum += float(loss.detach()) * len(indices)
            sample_count += len(indices)
        history.append({"epoch": epoch, "train_loss": weighted_loss_sum / sample_count})
    return model.cpu().eval(), mean, scale, weights, history, optimizer_steps


@torch.inference_mode()
def score_head(
    model: nn.Module,
    features: torch.Tensor,
    targets: torch.Tensor,
    mean: torch.Tensor,
    scale: torch.Tensor,
    threshold: float,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    probabilities = model(apply_zscore(features, mean, scale)).sigmoid()
    metrics = multilabel_probe_metrics(targets, probabilities, threshold=threshold)
    rows = [
        {
            "target_positive_indices": torch.nonzero(targets[index]).flatten().tolist(),
            "probabilities": [float(value) for value in probabilities[index].tolist()],
        }
        for index in range(len(features))
    ]
    return metrics, rows


def json_lines(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode()


def main() -> None:
    args = parse_args()
    protocol, protocol_sha256 = load_protocol(args.protocol, args.protocol_sha256)
    if args.seed not in protocol["seeds"]:
        raise ValueError("enhanced BigEarthNet seed is not preregistered")
    if args.device != protocol["execution"]["device"]:
        raise ValueError("enhanced BigEarthNet device differs from preregistration")
    torch_num_threads = int(protocol["execution"]["torch_num_threads"])
    if torch_num_threads <= 0:
        raise ValueError("enhanced BigEarthNet CPU thread count is invalid")
    torch.set_num_threads(torch_num_threads)
    set_seed(args.seed)
    train, train_audit = load_cache(protocol, "train")
    development, development_audit = load_cache(protocol, "development")
    class_count = int(protocol["class_count"])
    if train["targets"].shape[1] != class_count or development["targets"].shape[1] != class_count:
        raise ValueError("enhanced BigEarthNet class count differs")
    if train["features"].shape[1] != development["features"].shape[1]:
        raise ValueError("enhanced BigEarthNet feature dimensions differ")
    config = protocol["heads"][args.head]
    model, mean, scale, weights, history, optimizer_steps = fit_head(
        args.head,
        train["features"],
        train["targets"],
        config,
        args.seed,
        torch.device(args.device),
    )
    threshold = float(protocol["multilabel_threshold"])
    metrics, rows = score_head(
        model,
        development["features"],
        development["targets"],
        mean,
        scale,
        threshold,
    )
    sample_ids = [str(value) for value in development["sample_ids"]]
    for row, sample_id in zip(rows, sample_ids):
        row["sample_id"] = sample_id
    result_dir = (
        resolve_path(protocol["execution"]["output_root"])
        / args.head
        / f"seed_{args.seed}"
    )
    if result_dir.exists():
        raise FileExistsError(f"refusing to overwrite enhanced result: {result_dir}")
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
            "head": args.head,
            "seed": args.seed,
            "config": config,
            "normalization_mean": mean,
            "normalization_scale": scale,
            "positive_weights": weights,
            "classifier": model.state_dict(),
        },
    )
    atomic_write_bytes(history_path, json_lines(history))
    atomic_write_bytes(rows_path, json_lines(rows))
    report = {
        "format_version": 1,
        "status": "W24_V7_BIGEARTHNET_ENHANCED_PROBE_DEVELOPMENT_COMPLETE",
        "formal_result": False,
        "evidence_level": "B-development-post-baseline",
        "dataset": "bigearthnet",
        "split": "development",
        "head": args.head,
        "head_config": config,
        "seed": args.seed,
        "sample_count": len(sample_ids),
        "sample_order_sha256": ordered_ids_sha256(sample_ids),
        "metrics": metrics,
        "multilabel_threshold": threshold,
        "protocol_sha256": protocol_sha256,
        "train_cache": train_audit,
        "development_cache": development_audit,
        "classifier": {"path": str(classifier_path), "sha256": sha256_file(classifier_path)},
        "history": {"path": str(history_path), "sha256": sha256_file(history_path)},
        "per_sample": {"path": str(rows_path), "sha256": sha256_file(rows_path)},
        "head_optimizer_steps": optimizer_steps,
        "torch_num_threads": torch_num_threads,
        "normalization_source": "Train features only",
        "positive_weight_source": "Train targets only",
        "development_labels_used_for_fitting": False,
        "new_visual_forwards": 0,
        "model_parameter_updates": 0,
        "formal_or_test_forwards": 0,
    }
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
