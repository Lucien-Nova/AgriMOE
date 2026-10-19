#!/usr/bin/env python3
"""Fit the Train-selected W24 v7 BigEarthNet expert-feature linear probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import (
    atomic_torch_save,
    atomic_write_bytes,
    atomic_write_json,
    sha256_file,
)
from agrimoe.evaluation.linear_probe import multilabel_probe_metrics, ordered_ids_sha256
from scripts.evaluate_track_v_linear_probe import set_seed
from scripts.evaluate_w24_v7_bigearthnet_enhanced_probe import (
    apply_zscore,
    fit_head,
)
from scripts.select_w24_v7_bigearthnet_expert_feature import combine_features

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
STATUS = "W24_V7_BIGEARTHNET_SELECTED_EXPERT_PROBE_NON_TEST_PREREGISTERED"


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


def validate_data_boundary(protocol: dict[str, Any]) -> None:
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_fit_split") != "train"
        or boundary.get("allowed_score_split") != "development"
        or boundary.get("formal_evaluation_authorized") is not False
        or int(boundary.get("formal_or_test_forwards", -1)) != 0
        or int(boundary.get("model_parameter_updates", -1)) != 0
        or int(boundary.get("new_visual_forwards", -1)) != 0
    ):
        raise PermissionError("selected expert-probe protocol does not fail closed")


def validate_selected_feature(
    protocol: dict[str, Any], selection: dict[str, Any]
) -> None:
    selected = str(protocol.get("selected_candidate"))
    names = list(protocol.get("selected_feature_names", []))
    source = selection.get("candidates", {}).get(selected, {})
    if (
        selection.get("selected_candidate") != selected
        or list(source.get("feature_names", [])) != names
        or int(source.get("feature_dim", -1)) != int(protocol.get("selected_feature_dim", -2))
        or selected != "all_atomic"
    ):
        raise ValueError("selected expert feature differs from Train-only selection")


def load_protocol(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    resolved = path.expanduser().resolve() if path.is_absolute() else resolve_path(path)
    observed = require_sha256(resolved, expected_sha256, "selected expert-probe protocol")
    protocol = json.loads(resolved.read_text())
    if protocol.get("format_version") != 1 or protocol.get("status") != STATUS:
        raise ValueError("selected expert-probe protocol identity differs")
    validate_data_boundary(protocol)
    for relative, expected in protocol["implementation_sha256"].items():
        require_sha256(resolve_path(relative), str(expected), f"implementation {relative}")
    selection_record = protocol["selection_report"]
    selection_path = resolve_path(selection_record["path"])
    require_sha256(selection_path, str(selection_record["sha256"]), "Train selection report")
    validate_selected_feature(protocol, json.loads(selection_path.read_text()))
    return protocol, observed


def load_cache(
    protocol: dict[str, Any], split: str
) -> tuple[dict[str, Any], dict[str, str]]:
    record = protocol["feature_caches"][split]
    path = resolve_path(record["path"])
    cache_sha256 = require_sha256(path, str(record["sha256"]), f"expert {split} cache")
    report_path = resolve_path(record["report_path"])
    report_sha256 = require_sha256(
        report_path, str(record["report_sha256"]), f"expert {split} report"
    )
    report = json.loads(report_path.read_text())
    identity = report.get("identity", {})
    if (
        identity.get("protocol_sha256") != record["source_protocol_sha256"]
        or identity.get("dataset") != "bigearthnet"
        or identity.get("split") != split
    ):
        raise ValueError(f"expert {split} cache identity differs")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("identity") != identity:
        raise ValueError(f"expert {split} tensor identity differs")
    features, targets = payload.get("features"), payload.get("targets")
    sample_ids = [str(value) for value in payload.get("sample_ids", [])]
    if not isinstance(features, dict) or not isinstance(targets, torch.Tensor):
        raise TypeError(f"expert {split} cache lacks tensors")
    if any(not isinstance(value, torch.Tensor) for value in features.values()):
        raise TypeError(f"expert {split} feature map contains a non-tensor")
    if any(len(value) != len(targets) for value in features.values()):
        raise ValueError(f"expert {split} feature counts differ")
    if len(sample_ids) != len(targets):
        raise ValueError(f"expert {split} sample count differs")
    if ordered_ids_sha256(sample_ids) != identity["sample_order_sha256"]:
        raise ValueError(f"expert {split} sample order differs")
    return payload, {
        "path": str(path),
        "sha256": cache_sha256,
        "report_path": str(report_path),
        "report_sha256": report_sha256,
    }


def json_lines(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode()


def main() -> None:
    args = parse_args()
    protocol, protocol_sha256 = load_protocol(args.protocol, args.protocol_sha256)
    if args.seed not in protocol["seeds"]:
        raise ValueError("selected expert-probe seed is not preregistered")
    if args.device != protocol["execution"]["device"] or args.device != "cpu":
        raise ValueError("selected expert probe is preregistered for CPU")
    torch.set_num_threads(int(protocol["execution"]["torch_num_threads"]))
    set_seed(args.seed)
    train, train_audit = load_cache(protocol, "train")
    development, development_audit = load_cache(protocol, "development")
    names = list(protocol["selected_feature_names"])
    train_features = combine_features(train["features"], names)
    development_features = combine_features(development["features"], names)
    if train_features.shape[1] != int(protocol["selected_feature_dim"]):
        raise ValueError("selected expert feature dimension differs")
    model, mean, scale, weights, history, optimizer_steps = fit_head(
        "linear",
        train_features,
        train["targets"],
        protocol["optimization"],
        args.seed,
        torch.device("cpu"),
    )
    with torch.inference_mode():
        probabilities = model(
            apply_zscore(development_features, mean, scale)
        ).sigmoid()
    threshold = float(protocol["multilabel_threshold"])
    metrics = multilabel_probe_metrics(
        development["targets"], probabilities, threshold=threshold
    )
    sample_ids = [str(value) for value in development["sample_ids"]]
    rows = [
        {
            "sample_id": sample_ids[index],
            "target_positive_indices": torch.nonzero(development["targets"][index])
            .flatten()
            .tolist(),
            "probabilities": [float(value) for value in probabilities[index].tolist()],
        }
        for index in range(len(sample_ids))
    ]
    result_dir = resolve_path(protocol["execution"]["output_root"]) / f"seed_{args.seed}"
    if result_dir.exists():
        raise FileExistsError(f"refusing to overwrite selected expert result: {result_dir}")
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
            "selected_candidate": protocol["selected_candidate"],
            "selected_feature_names": names,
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
        "status": "W24_V7_BIGEARTHNET_SELECTED_EXPERT_PROBE_DEVELOPMENT_COMPLETE",
        "formal_result": False,
        "evidence_level": "B-development-post-selection",
        "dataset": "bigearthnet",
        "split": "development",
        "selected_candidate": protocol["selected_candidate"],
        "selected_feature_names": names,
        "selected_feature_dim": train_features.shape[1],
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
        "normalization_source": "full Train features only",
        "positive_weight_source": "full Train targets only",
        "development_labels_used_for_fitting": False,
        "new_visual_forwards": 0,
        "model_parameter_updates": 0,
        "formal_or_test_forwards": 0,
    }
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
