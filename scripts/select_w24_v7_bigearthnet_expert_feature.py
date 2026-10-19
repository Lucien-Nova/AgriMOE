#!/usr/bin/env python3
"""Select one W24 v7 BigEarthNet expert feature using Train-only holdout."""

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

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
STATUS = "W24_V7_BIGEARTHNET_EXPERT_FEATURE_SELECTION_TRAIN_ONLY_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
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
        boundary.get("allowed_source_split") != "train"
        or boundary.get("development_features_allowed") is not False
        or boundary.get("formal_evaluation_authorized") is not False
        or int(boundary.get("formal_or_test_forwards", -1)) != 0
        or int(boundary.get("model_parameter_updates", -1)) != 0
    ):
        raise PermissionError("expert-feature selection protocol does not fail closed")


def load_protocol(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    resolved = path.expanduser().resolve() if path.is_absolute() else resolve_path(path)
    observed = require_sha256(resolved, expected_sha256, "feature-selection protocol")
    protocol = json.loads(resolved.read_text())
    if protocol.get("format_version") != 1 or protocol.get("status") != STATUS:
        raise ValueError("feature-selection protocol identity differs")
    validate_data_boundary(protocol)
    for relative, expected in protocol["implementation_sha256"].items():
        require_sha256(resolve_path(relative), str(expected), f"implementation {relative}")
    return protocol, observed


def load_train_cache(protocol: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    record = protocol["train_cache"]
    path = resolve_path(record["path"])
    cache_sha256 = require_sha256(path, str(record["sha256"]), "expert Train cache")
    report_path = resolve_path(record["report_path"])
    report_sha256 = require_sha256(
        report_path, str(record["report_sha256"]), "expert Train report"
    )
    report = json.loads(report_path.read_text())
    identity = report.get("identity", {})
    if (
        identity.get("protocol_sha256") != protocol["parent_extraction_protocol"]["sha256"]
        or identity.get("dataset") != "bigearthnet"
        or identity.get("split") != "train"
    ):
        raise ValueError("expert Train cache identity differs")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("identity") != identity:
        raise ValueError("expert Train tensor identity differs")
    features, targets = payload.get("features"), payload.get("targets")
    sample_ids = [str(value) for value in payload.get("sample_ids", [])]
    if not isinstance(features, dict) or not isinstance(targets, torch.Tensor):
        raise TypeError("expert Train cache lacks features or targets")
    if any(not isinstance(value, torch.Tensor) for value in features.values()):
        raise TypeError("expert Train feature map contains a non-tensor")
    if any(len(value) != len(targets) for value in features.values()):
        raise ValueError("expert Train feature counts differ")
    if len(sample_ids) != len(targets):
        raise ValueError("expert Train sample count differs")
    if ordered_ids_sha256(sample_ids) != identity["sample_order_sha256"]:
        raise ValueError("expert Train sample order differs")
    return payload, {
        "path": str(path),
        "sha256": cache_sha256,
        "report_path": str(report_path),
        "report_sha256": report_sha256,
    }


def combine_features(
    atomic: dict[str, torch.Tensor], names: list[str]
) -> torch.Tensor:
    if not names or len(names) != len(set(names)):
        raise ValueError("candidate feature names are empty or duplicated")
    missing = [name for name in names if name not in atomic]
    if missing:
        raise ValueError(f"candidate feature is missing: {missing}")
    tensors = [atomic[name].float() for name in names]
    if any(value.ndim != 2 or len(value) != len(tensors[0]) for value in tensors):
        raise ValueError("candidate feature tensors do not align")
    combined = torch.cat(tensors, dim=1)
    if not torch.isfinite(combined).all():
        raise FloatingPointError("candidate feature contains NaN or Inf")
    return combined


def select_candidate(results: dict[str, dict[str, Any]]) -> str:
    if not results:
        raise ValueError("feature selection has no candidates")
    return min(
        results,
        key=lambda name: (
            -float(results[name]["metrics"]["macro_map"]),
            -float(results[name]["metrics"]["micro_map"]),
            name,
        ),
    )


def json_lines(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode()


def main() -> None:
    args = parse_args()
    protocol, protocol_sha256 = load_protocol(args.protocol, args.protocol_sha256)
    if args.device != protocol["execution"]["device"] or args.device != "cpu":
        raise ValueError("expert-feature selection is preregistered for CPU")
    torch.set_num_threads(int(protocol["execution"]["torch_num_threads"]))
    payload, cache_audit = load_train_cache(protocol)
    sample_ids = [str(value) for value in payload["sample_ids"]]
    split = protocol["internal_split"]
    split_seed = int(split["seed"])
    permutation = torch.randperm(
        len(sample_ids), generator=torch.Generator().manual_seed(split_seed)
    )
    fit_count = int(split["fit_sample_count"])
    fit_indices = permutation[:fit_count]
    holdout_indices = permutation[fit_count:]
    fit_ids = [sample_ids[index] for index in fit_indices.tolist()]
    holdout_ids = [sample_ids[index] for index in holdout_indices.tolist()]
    if (
        len(holdout_ids) != int(split["holdout_sample_count"])
        or ordered_ids_sha256(fit_ids) != split["fit_sample_order_sha256"]
        or ordered_ids_sha256(holdout_ids) != split["holdout_sample_order_sha256"]
    ):
        raise ValueError("feature-selection internal split identity differs")
    targets = payload["targets"].float()
    fit_targets = targets[fit_indices]
    holdout_targets = targets[holdout_indices]
    optimization = protocol["optimization"]
    seed = int(protocol["seed"])
    threshold = float(protocol["multilabel_threshold"])
    fitted: dict[str, dict[str, Any]] = {}
    models: dict[str, torch.nn.Module] = {}
    statistics: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    histories: dict[str, list[dict[str, float | int]]] = {}
    for name, feature_names in protocol["candidates"].items():
        combined = combine_features(payload["features"], list(feature_names))
        fit_features = combined[fit_indices]
        holdout_features = combined[holdout_indices]
        set_seed(seed)
        model, mean, scale, weights, history, optimizer_steps = fit_head(
            "linear",
            fit_features,
            fit_targets,
            optimization,
            seed,
            torch.device("cpu"),
        )
        with torch.inference_mode():
            probabilities = model(apply_zscore(holdout_features, mean, scale)).sigmoid()
        metrics = multilabel_probe_metrics(
            holdout_targets, probabilities, threshold=threshold
        )
        fitted[name] = {
            "feature_names": list(feature_names),
            "feature_dim": int(combined.shape[1]),
            "metrics": metrics,
            "optimizer_steps": optimizer_steps,
            "final_train_loss": history[-1]["train_loss"],
        }
        models[name] = model
        statistics[name] = (mean, scale, weights)
        histories[name] = history
        print(json.dumps({"candidate": name, **fitted[name]}, allow_nan=False), flush=True)
    selected = select_candidate(fitted)
    output_root = resolve_path(protocol["execution"]["output_root"])
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite feature-selection output: {output_root}")
    output_root.mkdir(parents=True)
    artifacts = {}
    for name in fitted:
        candidate_root = output_root / name
        candidate_root.mkdir()
        classifier_path = candidate_root / "classifier.pt"
        history_path = candidate_root / "history.jsonl"
        mean, scale, weights = statistics[name]
        atomic_torch_save(
            classifier_path,
            {
                "format_version": 1,
                "protocol_sha256": protocol_sha256,
                "candidate": name,
                "seed": seed,
                "normalization_mean": mean,
                "normalization_scale": scale,
                "positive_weights": weights,
                "classifier": models[name].state_dict(),
            },
        )
        atomic_write_bytes(history_path, json_lines(histories[name]))
        artifacts[name] = {
            "classifier_path": str(classifier_path),
            "classifier_sha256": sha256_file(classifier_path),
            "history_path": str(history_path),
            "history_sha256": sha256_file(history_path),
        }
    report = {
        "format_version": 1,
        "status": "W24_V7_BIGEARTHNET_EXPERT_FEATURE_TRAIN_SELECTION_COMPLETE",
        "formal_result": False,
        "evidence_level": "C-train-internal-holdout",
        "protocol_sha256": protocol_sha256,
        "train_cache": cache_audit,
        "internal_split": split,
        "candidates": fitted,
        "selected_candidate": selected,
        "selection_metric": "macro_map",
        "tie_break_metric": "micro_map",
        "artifacts": artifacts,
        "development_features_used": 0,
        "test_records_used": 0,
        "new_visual_forwards": 0,
        "model_parameter_updates": 0,
    }
    report_path = output_root / "report.json"
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
