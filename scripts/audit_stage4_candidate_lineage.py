#!/usr/bin/env python3
"""Freeze and audit the completed Stage-4 unified-training candidate lineage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("../实验方案/Stage4_三Seed正式训练预注册协议.md"),
    )
    parser.add_argument(
        "--cache-audit",
        type=Path,
        default=Path("outputs/stage4_cache_v1/final_cache_audit_v2.json"),
    )
    parser.add_argument(
        "--aggregate", type=Path, default=Path("outputs/stage4_formal/three_seed_summary.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def checkpoint_record(item: dict[str, Any]) -> dict[str, Any]:
    path = Path(str(item["checkpoint"]))
    if not path.is_file():
        raise FileNotFoundError(path)
    observed = sha256_file(path)
    if observed != item["checkpoint_sha256"]:
        raise ValueError(f"Stage-4 checkpoint SHA mismatch: {path}")
    routing_path = path.parent / f"routing_evaluation_epoch_{int(item['selected_epoch']):03d}.json"
    routing = json.loads(routing_path.read_text())
    expert_load = [float(value) for value in routing["expert_load"]]
    if (
        min(expert_load) < 0.10
        or max(expert_load) > 0.60
        or float(routing["load_cv"]) > 0.50
        or float(routing["normalized_entropy"]) < 0.50
    ):
        raise ValueError(f"expert-collapse gate failed: {routing_path}")
    return {
        "seed": int(item["seed"]),
        "selected_epoch": int(item["selected_epoch"]),
        "path": str(path.resolve()),
        "sha256": observed,
        "macro_dataset_task_token_f1": float(item["macro_dataset_task_token_f1"]),
        "macro_dataset_task_loss": float(item["macro_dataset_task_loss"]),
        "routing_entropy": float(item["routing_entropy"]),
        "nonempty_rate": float(item["nonempty_rate"]),
        "routing": {
            "path": str(routing_path.resolve()),
            "sha256": sha256_file(routing_path),
            "expert_load": expert_load,
            "load_cv": float(routing["load_cv"]),
            "normalized_entropy": float(routing["normalized_entropy"]),
            "task_expert_mutual_information": float(
                routing["task_expert_mutual_information"]
            ),
            "modality_expert_mutual_information": float(
                routing["modality_expert_mutual_information"]
            ),
            "concept_expert_mutual_information": float(
                routing["concept_expert_mutual_information"]
            ),
        },
    }


def main() -> None:
    args = parse_args()
    protocol_sha = sha256_file(args.protocol)
    cache_sha = sha256_file(args.cache_audit)
    aggregate_sha = sha256_file(args.aggregate)
    cache = json.loads(args.cache_audit.read_text())
    aggregate = json.loads(args.aggregate.read_text())
    if not cache.get("passed"):
        raise ValueError("Stage-4 cache audit did not pass")
    if not aggregate.get("passed") or len(aggregate.get("seeds", [])) != 3:
        raise ValueError("Stage-4 three-seed aggregate is incomplete")
    expected_datasets = {"AgroInstruct", "CDDM", "EarthVQA", "PlantExpertVQA"}
    observed_datasets = set(cache["visual"]["dataset_counts"])
    if observed_datasets != expected_datasets:
        raise ValueError(f"unexpected Stage-4 unified datasets: {sorted(observed_datasets)}")
    if cache["visual"]["partition_counts"] != {"development": 4683, "train": 48000}:
        raise ValueError("Stage-4 cache partition counts drifted")
    checkpoints = [checkpoint_record(item) for item in aggregate["seeds"]]
    report = {
        "format_version": 1,
        "scope": "Stage-4 unified-training candidate lineage audit",
        "status": "STAGE4_CANDIDATE_LINEAGE_AUDIT_PASSED",
        "protocol": {"path": str(args.protocol.resolve()), "sha256": protocol_sha},
        "cache_audit": {"path": str(args.cache_audit.resolve()), "sha256": cache_sha},
        "aggregate": {"path": str(args.aggregate.resolve()), "sha256": aggregate_sha},
        "unified_training_datasets": sorted(expected_datasets),
        "in_domain_after_unified_training": ["CDDM", "PlantExpertVQA", "EarthVQA"],
        "transfer_zero_shot_after_unified_training": ["AgMMU", "AgroMind"],
        "dataset_specific_finetuning_on_retained": "forbidden",
        "checkpoints": checkpoints,
        "development_summary": aggregate["metrics"],
        "checks": {
            "cache_passed": True,
            "three_seed_aggregate_passed": True,
            "all_expected_unified_datasets_present": True,
            "train_development_counts_frozen": True,
            "retained_test_feedback_used": False,
        },
    }
    atomic_write_json(args.output, report)
    print(json.dumps({"status": report["status"], "checkpoints": checkpoints}, indent=2))


if __name__ == "__main__":
    main()
