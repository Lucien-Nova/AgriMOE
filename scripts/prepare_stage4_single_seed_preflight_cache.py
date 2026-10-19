#!/usr/bin/env python3
"""Materialize a balanced Stage-4 cache for the single-seed long preflight."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-audit", type=Path, required=True)
    parser.add_argument("--spectral-index", type=Path, required=True)
    parser.add_argument("--rgb-train-per-bucket", type=int, default=16)
    parser.add_argument("--rgb-development-per-bucket", type=int, default=4)
    parser.add_argument("--spectral-train-groups-per-bucket", type=int, default=8)
    parser.add_argument("--spectral-development-groups-per-bucket", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def select_rgb(
    audit: dict[str, Any], limits: dict[str, int]
) -> tuple[dict[str, list[Any]], dict[str, list[dict[str, Any]]]]:
    samples = {partition: [] for partition in limits}
    metadata = {partition: [] for partition in limits}
    counts: dict[tuple[str, str, int], int] = defaultdict(int)
    for name, expected_sha in sorted(audit["visual"]["shard_hashes"].items()):
        path = Path(audit["build_state"]).parent / "visual" / f"{name}.pt"
        if sha256_file(path) != expected_sha:
            raise ValueError(f"RGB/remote shard changed after audit: {name}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        partition = payload["partition"]
        for dataset, task_id, sample in zip(
            payload["datasets"], payload["task_ids"], payload["samples"]
        ):
            key = (partition, dataset, int(task_id))
            if counts[key] >= limits[partition]:
                continue
            counts[key] += 1
            samples[partition].append(sample)
            metadata[partition].append({"dataset": dataset, "task_id": int(task_id)})
    return samples, metadata


def select_spectral(
    index: dict[str, Any], limits: dict[str, int]
) -> tuple[dict[str, list[Any]], dict[str, list[dict[str, Any]]]]:
    samples = {partition: [] for partition in limits}
    metadata = {partition: [] for partition in limits}
    sources = {
        Path(path): torch.load(path, map_location="cpu", weights_only=False)
        for path in index["sources"]
    }
    source_markers = {
        "BigEarthNet-S2": "bigearthnet_vlm_cache.pt",
        "SICKLE": "train_calibration_test_cache.pt",
        "WHU-Hi-HongHu": "honghu_development_cache.pt",
    }
    for partition, datasets in index["partitions"].items():
        for dataset, references in datasets.items():
            matches = [
                path for path in sources if path.name == source_markers[dataset]
            ]
            if len(matches) != 1:
                raise ValueError(f"cannot resolve spectral cache for {dataset}")
            source_payload = sources[matches[0]]
            grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
            for reference in references:
                grouped[(int(reference["task_id"]), reference["source_index"])].append(
                    reference
                )
            task_counts: dict[int, int] = defaultdict(int)
            for (task_id, _), group in grouped.items():
                if task_counts[task_id] >= limits[partition]:
                    continue
                task_counts[task_id] += 1
                for reference in group:
                    sample = source_payload[reference["source_key"]][
                        reference["source_index"]
                    ]
                    if sample.stage2.sample_id != reference["sample_id"]:
                        raise ValueError("spectral read-only reference alignment changed")
                    samples[partition].append(sample)
                    metadata[partition].append({"dataset": dataset, "task_id": task_id})
    return samples, metadata


def coverage(metadata: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = defaultdict(int)
    for item in metadata:
        counts[f"{item['dataset']}::task_{item['task_id']}"] += 1
    return {
        "bucket_counts": dict(sorted(counts.items())),
        "task_ids": sorted({item["task_id"] for item in metadata}),
        "datasets": sorted({item["dataset"] for item in metadata}),
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError("single-seed preflight cache already exists")
    audit = json.loads(args.cache_audit.read_text())
    spectral_index = json.loads(args.spectral_index.read_text())
    if not audit["passed"] or not spectral_index["passed"]:
        raise ValueError("Stage-4 cache hard gates have not passed")
    rgb, rgb_metadata = select_rgb(
        audit,
        {
            "train": args.rgb_train_per_bucket,
            "development": args.rgb_development_per_bucket,
        },
    )
    spectral, spectral_metadata = select_spectral(
        spectral_index,
        {
            "train": args.spectral_train_groups_per_bucket,
            "development": args.spectral_development_groups_per_bucket,
        },
    )
    payload: dict[str, Any] = {
        "format_version": 1,
        "scope": "Stage-4 non-formal single-seed long-training preflight",
        "cache_audit_sha256": sha256_file(args.cache_audit),
        "spectral_index_sha256": sha256_file(args.spectral_index),
    }
    for partition in ("train", "development"):
        payload[partition] = rgb[partition] + spectral[partition]
        payload[f"{partition}_metadata"] = (
            rgb_metadata[partition] + spectral_metadata[partition]
        )
        payload[f"{partition}_coverage"] = coverage(
            payload[f"{partition}_metadata"]
        )
        if payload[f"{partition}_coverage"]["task_ids"] != list(range(13)):
            raise ValueError(f"preflight {partition} does not cover task IDs 0 through 12")
    atomic_torch_save(args.output, payload)
    report = {
        "cache": str(args.output),
        "cache_sha256": sha256_file(args.output),
        "train_count": len(payload["train"]),
        "development_count": len(payload["development"]),
        "train_coverage": payload["train_coverage"],
        "development_coverage": payload["development_coverage"],
        "passed": True,
    }
    atomic_write_json(args.output.with_suffix(".json"), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
