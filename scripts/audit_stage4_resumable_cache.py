#!/usr/bin/env python3
"""Audit every Stage-4 cache shard before long-training preflight."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--spectral-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def audit_visual_shards(state: dict[str, Any]) -> dict[str, Any]:
    question_ids: set[tuple[str, str]] = set()
    duplicate_ids = 0
    task_counts: Counter[int] = Counter()
    dataset_counts: Counter[str] = Counter()
    partition_counts: Counter[str] = Counter()
    finite = True
    aligned = True
    shard_hashes = {}
    for name, item in sorted(state["visual_shards"].items()):
        path = Path(item["path"])
        actual_sha = sha256_file(path)
        shard_hashes[name] = actual_sha
        if actual_sha != item["sha256"]:
            raise ValueError(f"visual shard SHA mismatch: {name}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        count = len(payload["samples"])
        aligned &= count == len(payload["question_ids"]) == len(payload["task_ids"])
        aligned &= count == len(payload["datasets"]) == item["record_count"]
        for question_id, dataset, task_id, sample in zip(
            payload["question_ids"],
            payload["datasets"],
            payload["task_ids"],
            payload["samples"],
        ):
            key = (dataset, question_id)
            duplicate_ids += key in question_ids
            question_ids.add(key)
            dataset_counts[dataset] += 1
            task_counts[int(task_id)] += 1
            partition_counts[payload["partition"]] += 1
            finite &= bool(torch.isfinite(sample.stage2.visual_tokens).all())
            finite &= bool(torch.isfinite(sample.stage2.text_embedding).all())
    return {
        "record_count": len(question_ids),
        "partition_counts": dict(partition_counts),
        "dataset_counts": dict(dataset_counts),
        "task_counts": {str(key): value for key, value in sorted(task_counts.items())},
        "duplicate_dataset_question_ids": duplicate_ids,
        "finite_encoded_tensors": finite,
        "aligned_payload_fields": aligned,
        "shard_hashes": shard_hashes,
    }


def spectral_task_ids(index: dict[str, Any]) -> set[int]:
    return {
        int(reference["task_id"])
        for partition in index["partitions"].values()
        for references in partition.values()
        for reference in references
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError("Stage-4 cache audit output already exists")
    state_path = args.cache_dir / "build_state.json"
    state = json.loads(state_path.read_text())
    spectral = json.loads(args.spectral_index.read_text())
    visual = audit_visual_shards(state)
    all_tasks = {int(task) for task in visual["task_counts"]} | spectral_task_ids(spectral)
    checks = {
        "build_state_complete": state["complete"],
        "all_expected_shards_present": len(state["visual_shards"])
        == state["expected_shard_count"],
        "record_count_matches_lock": visual["partition_counts"]
        == state["partition_counts"],
        "question_ids_unique_within_dataset": visual[
            "duplicate_dataset_question_ids"
        ]
        == 0,
        "payload_fields_aligned": visual["aligned_payload_fields"],
        "encoded_tensors_finite": visual["finite_encoded_tensors"],
        "spectral_sources_read_only": spectral["passed"]
        and all(item["read_only"] for item in spectral["sources"].values()),
        "tasks_zero_through_twelve_present": all_tasks == set(range(13)),
    }
    report = {
        "format_version": 1,
        "scope": "Stage-4 resumable cache hard-gate audit",
        "build_state": str(state_path),
        "build_state_sha256": sha256_file(state_path),
        "spectral_index": str(args.spectral_index),
        "spectral_index_sha256": sha256_file(args.spectral_index),
        "visual": visual,
        "observed_task_ids": sorted(all_tasks),
        "checks": checks,
        "passed": all(checks.values()),
    }
    atomic_write_json(args.output, report)
    print(json.dumps({"checks": checks, "passed": report["passed"]}, indent=2))


if __name__ == "__main__":
    main()
