#!/usr/bin/env python3
"""Evaluate frozen RGB-to-MSI retrieval for Stage 1 Track V."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from agrimoe.evaluation import LockedOutputDirectory, file_sha256, require_file_sha256
from agrimoe.evaluation.linear_probe import ordered_ids_sha256
from agrimoe.evaluation.track_v import exact_bidirectional_retrieval_metrics

PROJECT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("V2", "V3", "V7"), required=True)
    parser.add_argument("--split", choices=("development", "formal_test"), required=True)
    parser.add_argument("--rgb-cache-dir", type=Path, required=True)
    parser.add_argument("--msi-cache-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=PROJECT.parent)
    parser.add_argument("--comparison-lock", type=Path)
    parser.add_argument("--comparison-lock-sha256")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def load_cache(
    cache_dir: Path,
    *,
    modality: str,
    model_code: str,
    split: str,
    allowed_protocol_sha256: set[str],
) -> tuple[dict[str, Any], dict[str, str]]:
    resolved = cache_dir.expanduser().resolve()
    artifacts = load_json(resolved / "artifact_sha256.json")
    for name, expected in artifacts.items():
        require_file_sha256(resolved / name, str(expected), label=f"retrieval cache {name}")
    report = load_json(resolved / "report.json")
    expected_group = ("bigearthnet", modality, model_code, split)
    observed_group = tuple(
        report.get(name) for name in ("dataset", "modality", "model_code", "split")
    )
    if observed_group != expected_group:
        raise RuntimeError(f"retrieval cache group changed: {observed_group} != {expected_group}")
    if report.get("protocol_sha256") not in allowed_protocol_sha256:
        raise RuntimeError("retrieval cache was produced by an incompatible Track V protocol")
    cache = torch.load(resolved / "features.pt", map_location="cpu", weights_only=False)
    sample_ids = [str(value) for value in cache["sample_ids"]]
    if ordered_ids_sha256(sample_ids) != report["ordered_sample_ids_sha256"]:
        raise RuntimeError("retrieval cache sample IDs changed")
    return cache, {
        "path": str(resolved),
        "features_sha256": str(artifacts["features.pt"]),
        "report_sha256": str(artifacts["report.json"]),
    }


def apply_agrimoe_alignment_projector(
    features: torch.Tensor,
    checkpoint_path: Path,
) -> torch.Tensor:
    """Apply the exact Stage 1 projector trained by the RGB-MSI contrastive loss."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    projector_state = {
        key.removeprefix("alignment_projector."): value
        for key, value in state.items()
        if key.startswith("alignment_projector.")
    }
    if set(projector_state) != {"0.weight", "0.bias", "1.weight", "1.bias"}:
        raise RuntimeError("AgriMoE checkpoint has an unexpected alignment projector")
    output_dim, input_dim = projector_state["1.weight"].shape
    projector = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, output_dim))
    projector.load_state_dict(projector_state, strict=True)
    projector.eval()
    with torch.inference_mode():
        return projector(features.float())


def main() -> None:
    args = parse_args()
    workspace = args.workspace.expanduser().resolve()
    protocol_path = (
        args.protocol.expanduser().resolve()
        if args.protocol.is_absolute()
        else (PROJECT / args.protocol).resolve()
    )
    protocol_sha256 = require_file_sha256(
        protocol_path,
        args.protocol_sha256,
        label="Track V protocol",
    )
    protocol = load_json(protocol_path)
    allowed_cache_protocols = {
        protocol_sha256,
        *(
            str(value)
            for value in protocol.get("compatible_feature_cache_protocol_sha256", [])
        ),
    }
    if args.model not in protocol["retrieval"]["models"]:
        raise ValueError("retrieval model is not preregistered")
    code_audit = {
        "retrieval_evaluator": require_file_sha256(
            Path(__file__),
            str(protocol["code_sha256"]["retrieval_evaluator"]),
            label="Track V retrieval evaluator",
        ),
        "retrieval_scorer": require_file_sha256(
            PROJECT / "agrimoe/evaluation/track_v.py",
            str(protocol["code_sha256"]["retrieval_scorer"]),
            label="Track V retrieval scorer",
        ),
    }
    cache_split = args.split
    rgb_cache, rgb_audit = load_cache(
        args.rgb_cache_dir,
        modality="rgb",
        model_code=args.model,
        split=cache_split,
        allowed_protocol_sha256=allowed_cache_protocols,
    )
    msi_cache, msi_audit = load_cache(
        args.msi_cache_dir,
        modality="msi",
        model_code=args.model,
        split=cache_split,
        allowed_protocol_sha256=allowed_cache_protocols,
    )
    rgb_ids = [str(value) for value in rgb_cache["sample_ids"]]
    msi_ids = [str(value) for value in msi_cache["sample_ids"]]
    if rgb_ids != msi_ids:
        raise RuntimeError("RGB and MSI retrieval caches do not contain identical ordered pairs")
    rgb_features = rgb_cache["features"].float()
    msi_features = msi_cache["features"].float()
    projector_audit = None
    if args.model == "V7":
        registry_path = workspace / protocol["model_registry"]
        registry = load_json(registry_path)
        record = registry["models"]["V7"]["weights"]
        checkpoint_path = workspace / record["path"]
        checkpoint_sha256 = require_file_sha256(
            checkpoint_path,
            str(record["sha256"]),
            label="AgriMoE Stage 1 retrieval checkpoint",
        )
        rgb_features = apply_agrimoe_alignment_projector(rgb_features, checkpoint_path)
        msi_features = apply_agrimoe_alignment_projector(msi_features, checkpoint_path)
        projector_audit = {"checkpoint": str(checkpoint_path), "sha256": checkpoint_sha256}
    lock_audit = None
    if args.split == "development":
        if args.comparison_lock is not None or args.comparison_lock_sha256 is not None:
            raise ValueError("Development retrieval must not receive a comparison lock")
        if protocol.get("sealed_test_allowed") is not False:
            raise PermissionError("Development protocol unexpectedly allows sealed test")
    else:
        if args.comparison_lock is None or args.comparison_lock_sha256 is None:
            raise PermissionError("formal-test retrieval requires the comparison lock")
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
            raise PermissionError("comparison lock does not authorize sealed retrieval")
        if lock.get("track_v_protocol_sha256") != protocol_sha256:
            raise RuntimeError("comparison lock and Track V protocol hashes differ")
        lock_audit = {"path": str(lock_path), "sha256": lock_sha256}
    pair_ids = [f"sentinel2-derived:{sample_id}" for sample_id in rgb_ids]
    retrieval = exact_bidirectional_retrieval_metrics(
        rgb_features,
        msi_features,
        pair_ids,
        pair_ids,
        k_values=tuple(int(value) for value in protocol["retrieval"]["k_values"]),
        chunk_size=int(protocol["retrieval"]["similarity_chunk_size"]),
    )
    report = {
        "schema_version": 1,
        "scope": "Stage 1 Track V frozen RGB-MSI retrieval",
        "evidence_level": "A-sealed" if args.split == "formal_test" else "B-development",
        "formal_result": args.split == "formal_test",
        "model_code": args.model,
        "dataset": "bigearthnet",
        "split": args.split,
        "sample_count": len(pair_ids),
        "ordered_pair_ids_sha256": ordered_ids_sha256(pair_ids),
        "feature_protocol": (
            "native frozen pooled features; V7 uses its frozen Stage 1 alignment projector"
        ),
        "metrics": retrieval["metrics"],
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_sha256,
        "code_audit": code_audit,
        "rgb_cache_audit": rgb_audit,
        "msi_cache_audit": msi_audit,
        "projector_audit": projector_audit,
        "sealed_lock": lock_audit,
        "sealed_test_forward_count": len(pair_ids) * 2 if args.split == "formal_test" else 0,
    }
    output_dir = args.output_dir.expanduser().resolve()
    with LockedOutputDirectory(output_dir) as temporary:
        rows_path = temporary / "per_query.jsonl"
        with rows_path.open("w") as stream:
            for row in retrieval["per_query"]:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        report_path = temporary / "report.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        (temporary / "artifact_sha256.json").write_text(
            json.dumps(
                {
                    "report.json": file_sha256(report_path),
                    "per_query.jsonl": file_sha256(rows_path),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
