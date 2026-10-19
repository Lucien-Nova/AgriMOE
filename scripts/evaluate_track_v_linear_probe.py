#!/usr/bin/env python3
"""Fit or evaluate one preregistered Stage 1 Track V frozen linear probe."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from agrimoe.evaluation import LockedOutputDirectory, file_sha256, require_file_sha256
from agrimoe.evaluation.linear_probe import (
    multilabel_probe_metrics,
    normalize_probe_features,
    ordered_ids_sha256,
    single_label_probe_metrics,
)

PROJECT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("bigearthnet", "salinas", "indian_pines"),
        required=True,
    )
    parser.add_argument("--modality", choices=("rgb", "msi", "hsi"), required=True)
    parser.add_argument(
        "--model",
        choices=("V0", "V1", "V2", "V3", "V4", "V5", "V7"),
        required=True,
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--evaluation-split", choices=("development", "formal_test"), required=True)
    parser.add_argument("--train-cache-dir", type=Path)
    parser.add_argument("--evaluation-cache-dir", type=Path, required=True)
    parser.add_argument("--classifier", type=Path)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--comparison-lock", type=Path)
    parser.add_argument("--comparison-lock-sha256")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def set_seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def load_feature_cache(
    cache_dir: Path,
    *,
    dataset: str,
    modality: str,
    model_code: str,
    split: str,
    allowed_protocol_sha256: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify every cache artifact before deserializing frozen features."""

    resolved = cache_dir.expanduser().resolve()
    artifacts = load_json(resolved / "artifact_sha256.json")
    for name, expected in artifacts.items():
        require_file_sha256(resolved / name, str(expected), label=f"Track V cache {name}")
    report = load_json(resolved / "report.json")
    expected_group = (dataset, modality, model_code, split)
    observed_group = (
        report.get("dataset"),
        report.get("modality"),
        report.get("model_code"),
        report.get("split"),
    )
    if observed_group != expected_group:
        raise RuntimeError(f"feature cache group changed: {observed_group} != {expected_group}")
    if report.get("protocol_sha256") not in allowed_protocol_sha256:
        raise RuntimeError("feature cache was produced by an incompatible Track V protocol")
    payload = torch.load(resolved / "features.pt", map_location="cpu", weights_only=False)
    if payload.get("ordered_sample_ids_sha256") != report["ordered_sample_ids_sha256"]:
        raise RuntimeError("feature cache and report sample-ID hashes differ")
    sample_ids = [str(value) for value in payload["sample_ids"]]
    if ordered_ids_sha256(sample_ids) != report["ordered_sample_ids_sha256"]:
        raise RuntimeError("feature cache sample ordering no longer matches its report")
    features = payload.get("features")
    targets = payload.get("targets")
    if not isinstance(features, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError("feature cache must contain tensor features and targets")
    if features.shape[0] != len(sample_ids) or targets.shape[0] != len(sample_ids):
        raise RuntimeError("feature cache tensor counts differ from registered sample IDs")
    return payload, {
        "path": str(resolved),
        "artifact_sha256": file_sha256(resolved / "artifact_sha256.json"),
        "features_sha256": str(artifacts["features.pt"]),
        "report_sha256": str(artifacts["report.json"]),
    }


def fit_multilabel_probe(
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    class_count: int,
    optimization: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[nn.Linear, list[dict[str, float | int]]]:
    if targets.shape != (len(features), class_count):
        raise ValueError("BigEarthNet targets do not match the registered class count")
    classifier = nn.Linear(features.shape[1], class_count).to(device)
    positives = targets.sum(dim=0)
    maximum = float(optimization["maximum_positive_weight"])
    positive_weight = ((len(targets) - positives) / positives.clamp_min(1.0)).clamp(max=maximum)
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight.to(device))
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=float(optimization["learning_rate"]),
        weight_decay=float(optimization["weight_decay"]),
        betas=tuple(float(value) for value in optimization["betas"]),
    )
    train_features = normalize_probe_features(features).to(device)
    train_targets = targets.float().to(device)
    history = []
    for epoch in range(int(optimization["epochs"])):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(classifier(train_features), train_targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("multi-label linear probe produced NaN or Inf")
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "train_loss": float(loss.detach().cpu())})
    return classifier.cpu().eval(), history


def fit_single_label_probe(
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    class_count: int,
    optimization: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[nn.Linear, list[dict[str, float | int]]]:
    del seed
    if targets.ndim != 1 or targets.shape[0] != len(features):
        raise ValueError("HSI targets must have shape [N]")
    classifier = nn.Linear(features.shape[1], class_count).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=float(optimization["learning_rate"]),
        weight_decay=float(optimization["weight_decay"]),
        betas=tuple(float(value) for value in optimization["betas"]),
    )
    train_features = normalize_probe_features(features).to(device)
    train_targets = targets.long().to(device)
    history = []
    for epoch in range(int(optimization["epochs"])):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(classifier(train_features), train_targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("single-label linear probe produced NaN or Inf")
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "train_loss": float(loss.detach().cpu())})
    return classifier.cpu().eval(), history


@torch.inference_mode()
def score_probe(
    classifier: nn.Linear,
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    dataset: str,
    class_count: int,
    threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    logits = classifier(normalize_probe_features(features))
    if not torch.isfinite(logits).all():
        raise FloatingPointError("linear probe evaluation produced NaN or Inf")
    if dataset == "bigearthnet":
        probabilities = logits.sigmoid()
        metrics = multilabel_probe_metrics(targets, probabilities, threshold=threshold)
        rows = [
            {
                "target_positive_indices": torch.nonzero(targets[index]).flatten().tolist(),
                "probabilities": [float(value) for value in probabilities[index].tolist()],
            }
            for index in range(len(features))
        ]
    else:
        probabilities = logits.softmax(dim=1)
        predictions = probabilities.argmax(dim=1)
        metrics = single_label_probe_metrics(
            targets.long(), predictions, class_count=class_count
        )
        rows = [
            {
                "target_class_id": int(targets[index].item()) + 1,
                "predicted_class_id": int(predictions[index].item()) + 1,
                "probabilities": [float(value) for value in probabilities[index].tolist()],
            }
            for index in range(len(features))
        ]
    return metrics, rows


def load_frozen_classifier(
    path: Path,
    *,
    dataset: str,
    modality: str,
    model_code: str,
    seed: int,
    expected_sha256: str,
) -> tuple[nn.Linear, dict[str, Any]]:
    resolved = path.expanduser().resolve()
    classifier_sha256 = require_file_sha256(
        resolved, expected_sha256, label="frozen Track V linear probe"
    )
    payload = torch.load(resolved, map_location="cpu", weights_only=False)
    expected = (dataset, modality, model_code, seed)
    observed = tuple(payload.get(name) for name in ("dataset", "modality", "model_code", "seed"))
    if observed != expected:
        raise RuntimeError(f"linear-probe checkpoint group changed: {observed} != {expected}")
    classifier = nn.Linear(int(payload["feature_dim"]), int(payload["class_count"]))
    classifier.load_state_dict(payload["classifier"], strict=True)
    return classifier.eval(), {"path": str(resolved), "sha256": classifier_sha256}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    protocol_path = (
        args.protocol.expanduser().resolve()
        if args.protocol.is_absolute()
        else (PROJECT / args.protocol).resolve()
    )
    protocol_sha256 = require_file_sha256(
        protocol_path,
        args.protocol_sha256,
        label="Track V linear-probe protocol",
    )
    protocol = load_json(protocol_path)
    allowed_cache_protocols = {
        protocol_sha256,
        *(
            str(value)
            for value in protocol.get("compatible_feature_cache_protocol_sha256", [])
        ),
    }
    task = [args.dataset, args.modality, args.model]
    if task not in protocol["task_groups"]:
        raise ValueError(f"unregistered Track V linear-probe group: {task}")
    if args.seed not in protocol["seeds"]:
        raise ValueError("linear-probe seed is not preregistered")
    code_audit = {
        "linear_probe_evaluator": require_file_sha256(
            Path(__file__),
            str(protocol["code_sha256"]["linear_probe_evaluator"]),
            label="Track V linear-probe evaluator",
        ),
        "probe_metrics": require_file_sha256(
            PROJECT / "agrimoe/evaluation/linear_probe.py",
            str(protocol["code_sha256"]["probe_metrics"]),
            label="Track V probe metrics",
        ),
    }
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    class_count = int(protocol["data"][args.dataset]["class_count"])
    threshold = float(protocol["linear_probe"]["multilabel_threshold"])
    classifier_audit = None
    history: list[dict[str, float | int]] = []
    train_cache_audit = None
    sealed_lock_audit = None

    if args.evaluation_split == "development":
        if protocol.get("sealed_test_allowed") is not False:
            raise PermissionError("Development probe protocol unexpectedly allows sealed test")
        if args.train_cache_dir is None or args.classifier is not None:
            raise ValueError("Development fitting requires train cache and no classifier")
        if args.comparison_lock is not None or args.comparison_lock_sha256 is not None:
            raise ValueError("Development fitting must not receive a sealed comparison lock")
        train_cache, train_cache_audit = load_feature_cache(
            args.train_cache_dir,
            dataset=args.dataset,
            modality=args.modality,
            model_code=args.model,
            split="train",
            allowed_protocol_sha256=allowed_cache_protocols,
        )
        evaluation_cache, evaluation_cache_audit = load_feature_cache(
            args.evaluation_cache_dir,
            dataset=args.dataset,
            modality=args.modality,
            model_code=args.model,
            split="development",
            allowed_protocol_sha256=allowed_cache_protocols,
        )
        if train_cache["features"].shape[1] != evaluation_cache["features"].shape[1]:
            raise RuntimeError("train and Development feature dimensions differ")
        optimization = protocol["linear_probe"]
        if args.dataset == "bigearthnet":
            classifier, history = fit_multilabel_probe(
                train_cache["features"],
                train_cache["targets"],
                class_count=class_count,
                optimization=optimization,
                seed=args.seed,
                device=device,
            )
        else:
            classifier, history = fit_single_label_probe(
                train_cache["features"],
                train_cache["targets"],
                class_count=class_count,
                optimization=optimization,
                seed=args.seed,
                device=device,
            )
    else:
        if args.train_cache_dir is not None or args.classifier is None:
            raise ValueError("formal-test scoring requires a classifier and no train cache")
        if args.comparison_lock is None or args.comparison_lock_sha256 is None:
            raise PermissionError("formal-test scoring requires the frozen comparison lock")
        lock_path = args.comparison_lock.expanduser().resolve()
        lock_sha256 = require_file_sha256(
            lock_path,
            args.comparison_lock_sha256,
            label="Stage 1 comparison lock",
        )
        lock = load_json(lock_path)
        if lock.get("status") != "frozen-sealed-test-authorized" or not lock.get(
            "sealed_test_allowed"
        ):
            raise PermissionError("comparison lock does not authorize sealed test")
        if lock.get("track_v_protocol_sha256") != protocol_sha256:
            raise RuntimeError("comparison lock and Track V protocol hashes differ")
        checkpoint_key = f"{args.dataset}/{args.modality}/{args.model}/seed_{args.seed}"
        expected_checkpoint = lock["linear_probe_checkpoints"].get(checkpoint_key)
        if expected_checkpoint is None:
            raise KeyError(f"comparison lock contains no linear probe: {checkpoint_key}")
        classifier, classifier_audit = load_frozen_classifier(
            args.classifier,
            dataset=args.dataset,
            modality=args.modality,
            model_code=args.model,
            seed=args.seed,
            expected_sha256=str(expected_checkpoint["sha256"]),
        )
        evaluation_cache, evaluation_cache_audit = load_feature_cache(
            args.evaluation_cache_dir,
            dataset=args.dataset,
            modality=args.modality,
            model_code=args.model,
            split="formal_test",
            allowed_protocol_sha256=allowed_cache_protocols,
        )
        sealed_lock_audit = {"path": str(lock_path), "sha256": lock_sha256}

    evaluation_features = evaluation_cache["features"]
    if (
        classifier.in_features != evaluation_features.shape[1]
        or classifier.out_features != class_count
    ):
        raise RuntimeError("linear-probe checkpoint dimensions differ from frozen features")
    metrics, rows = score_probe(
        classifier,
        evaluation_features,
        evaluation_cache["targets"],
        dataset=args.dataset,
        class_count=class_count,
        threshold=threshold,
    )
    sample_ids = [str(value) for value in evaluation_cache["sample_ids"]]
    for row, sample_id in zip(rows, sample_ids):
        row["sample_id"] = sample_id
    output_dir = args.output_dir.expanduser().resolve()
    evidence = "A-sealed" if args.evaluation_split == "formal_test" else "B-development"
    with LockedOutputDirectory(output_dir) as temporary:
        classifier_path = None
        if args.evaluation_split == "development":
            classifier_path = temporary / "classifier.pt"
            torch.save(
                {
                    "schema_version": 1,
                    "dataset": args.dataset,
                    "modality": args.modality,
                    "model_code": args.model,
                    "seed": args.seed,
                    "feature_dim": classifier.in_features,
                    "class_count": classifier.out_features,
                    "classifier": classifier.state_dict(),
                    "training_rule": "fixed final epoch; no Development checkpoint selection",
                },
                classifier_path,
            )
        rows_path = temporary / "per_sample.jsonl"
        with rows_path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        history_path = temporary / "history.jsonl"
        with history_path.open("w") as stream:
            for row in history:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        report = {
            "schema_version": 1,
            "scope": "Stage 1 Track V frozen linear probe",
            "evidence_level": evidence,
            "formal_result": args.evaluation_split == "formal_test",
            "dataset": args.dataset,
            "modality": args.modality,
            "model_code": args.model,
            "seed": args.seed,
            "split": args.evaluation_split,
            "sample_count": len(sample_ids),
            "ordered_sample_ids_sha256": ordered_ids_sha256(sample_ids),
            "metrics": metrics,
            "protocol_path": str(protocol_path),
            "protocol_sha256": protocol_sha256,
            "code_audit": code_audit,
            "train_cache_audit": train_cache_audit,
            "evaluation_cache_audit": evaluation_cache_audit,
            "classifier_audit": classifier_audit,
            "sealed_lock": sealed_lock_audit,
            "sealed_test_forward_count": len(sample_ids)
            if args.evaluation_split == "formal_test"
            else 0,
        }
        report_path = temporary / "report.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        artifact_paths = [report_path, rows_path, history_path]
        if classifier_path is not None:
            artifact_paths.append(classifier_path)
        (temporary / "artifact_sha256.json").write_text(
            json.dumps(
                {path.name: file_sha256(path) for path in artifact_paths},
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
