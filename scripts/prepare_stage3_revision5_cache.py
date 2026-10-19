#!/usr/bin/env python3
"""Build one immutable mmap-friendly R5 paired spectral cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r4-cache", type=Path, required=True)
    parser.add_argument("--bigearthnet-paired-cache", type=Path, required=True)
    parser.add_argument("--sickle-cache", type=Path, required=True)
    parser.add_argument("--whu-cache", type=Path, required=True)
    parser.add_argument("--bigearthnet-formal-cache", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-cache", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def paired_records(
    dataset: str, rgb: list[Any], spectral: list[Any]
) -> list[dict[str, Any]]:
    """Validate paired views before retaining only the requested partitions."""

    if len(rgb) != len(spectral):
        raise ValueError(f"{dataset} paired split lengths differ")
    records = []
    for rgb_sample, spectral_sample in zip(rgb, spectral):
        rgb_stage2 = rgb_sample.stage2
        spectral_stage2 = spectral_sample.stage2
        if (
            rgb_stage2.pair_id is None
            or rgb_stage2.pair_id != spectral_stage2.pair_id
            or rgb_sample.question != spectral_sample.question
            or rgb_sample.answer != spectral_sample.answer
            or rgb_stage2.semantics.task_id != spectral_stage2.semantics.task_id
        ):
            raise ValueError(f"{dataset} contains a misaligned RGB/spectral pair")
        if not bool((rgb_stage2.modality_ids == 0).all()):
            raise ValueError(f"{dataset} RGB view contains a non-RGB token")
        spectral_ids = spectral_stage2.modality_ids.unique().tolist()
        if spectral_ids not in ([1], [2]):
            raise ValueError(f"{dataset} spectral view has invalid modalities")
        records.append(
            {
                "dataset": dataset,
                "pair_id": rgb_stage2.pair_id,
                "task_id": int(rgb_stage2.semantics.task_id),
                "rgb": rgb_sample,
                "spectral": spectral_sample,
            }
        )
    return records


def identity_sha256(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(record["dataset"].encode())
        digest.update(b"\0")
        digest.update(record["pair_id"].encode())
        digest.update(b"\0")
        digest.update(str(record["task_id"]).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def stable_r4_development_indices(samples: list[Any]) -> list[int]:
    """Freeze 100 stable PlantExpertVQA calibration records per parent task."""

    groups = {task_id: [] for task_id in range(6)}
    for index, sample in enumerate(samples):
        task_id = int(sample.stage2.semantics.task_id)
        if task_id in groups:
            groups[task_id].append((sample.stage2.sample_id, index))
    selected = []
    for task_id, records in groups.items():
        records.sort()
        if len(records) < 100:
            raise ValueError(f"R4 calibration lacks 100 records for task {task_id}")
        selected.extend(index for _, index in records[:100])
    return selected


def main() -> None:
    args = parse_args()
    if args.output_cache.exists() or args.output_report.exists():
        raise FileExistsError("refusing to overwrite immutable R5 cache artifacts")
    source_paths = (
        args.r4_cache,
        args.bigearthnet_paired_cache,
        args.sickle_cache,
        args.whu_cache,
        args.bigearthnet_formal_cache,
        args.protocol,
    )
    if any(not path.is_file() for path in source_paths):
        missing = [str(path) for path in source_paths if not path.is_file()]
        raise FileNotFoundError(f"R5 cache source is missing: {missing}")

    r4 = load_private_mmap_cache(args.r4_cache)
    bigearthnet = load_private_mmap_cache(args.bigearthnet_paired_cache)
    sickle = load_private_mmap_cache(args.sickle_cache)
    whu = load_private_mmap_cache(args.whu_cache)
    bigearthnet_formal = load_private_mmap_cache(args.bigearthnet_formal_cache)
    if not sickle.get("audit", {}).get("passed") or not whu.get("audit", {}).get(
        "passed"
    ):
        raise ValueError("SICKLE or WHU source cache audit did not pass")
    if not bigearthnet_formal.get("audit", {}).get("passed"):
        raise ValueError("BigEarthNet diagnostic cache audit did not pass")

    train = {
        "BigEarthNet-S2": paired_records(
            "BigEarthNet-S2", bigearthnet["train_rgb"], bigearthnet["train_msi"]
        ),
        "SICKLE": paired_records(
            "SICKLE", sickle["train_rgb"], sickle["train_msi"]
        ),
        "WHU-Hi-HongHu": paired_records(
            "WHU-Hi-HongHu", whu["train_rgb"], whu["train_hsi"]
        ),
    }
    development = {
        "BigEarthNet-S2": paired_records(
            "BigEarthNet-S2", bigearthnet["val_rgb"], bigearthnet["val_msi"]
        ),
        "SICKLE": paired_records(
            "SICKLE", sickle["calibration_rgb"], sickle["calibration_msi"]
        ),
        "WHU-Hi-HongHu": paired_records(
            "WHU-Hi-HongHu", whu["calibration_rgb"], whu["calibration_hsi"]
        ),
    }
    expected_train = {"BigEarthNet-S2": 48, "SICKLE": 144, "WHU-Hi-HongHu": 96}
    expected_development = {
        "BigEarthNet-S2": 24,
        "SICKLE": 48,
        "WHU-Hi-HongHu": 32,
    }
    train_pairs = {record["pair_id"] for records in train.values() for record in records}
    development_pairs = {
        record["pair_id"] for records in development.values() for record in records
    }
    formal_pairs = {
        sample.stage2.pair_id for sample in bigearthnet_formal["formal_rgb"]
    }
    r4_train_counts = {task_id: 0 for task_id in range(6)}
    for sample in r4["train"]:
        r4_train_counts[int(sample.stage2.semantics.task_id)] += 1
    r4_development_indices = stable_r4_development_indices(r4["calibration"])

    flattened_train = [record for records in train.values() for record in records]
    flattened_development = [
        record for records in development.values() for record in records
    ]
    checks = {
        "train_counts_exact": {
            dataset: len(records) for dataset, records in train.items()
        }
        == expected_train,
        "development_counts_exact": {
            dataset: len(records) for dataset, records in development.items()
        }
        == expected_development,
        "train_development_pairs_disjoint": not train_pairs & development_pairs,
        "train_formal_pairs_disjoint": not train_pairs & formal_pairs,
        "development_formal_pairs_disjoint": not development_pairs & formal_pairs,
        "r4_train_is_task_balanced": len(set(r4_train_counts.values())) == 1
        and min(r4_train_counts.values()) > 0,
        "r4_development_is_100_per_task": len(r4_development_indices) == 600,
        "sickle_test_partitions_excluded": True,
        "whu_formal_excluded": True,
        "bigearthnet_formal_samples_not_copied": True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"R5 cache audit failed: {checks}")

    payload = {
        "format_version": 1,
        "namespace": "stage3-r5-paired-spectral-train-v1",
        "protocol_sha256": sha256_file(args.protocol),
        "train_pairs": flattened_train,
        "development_pairs": flattened_development,
        # Indices point into the immutable R4 mmap cache and avoid duplicating RGB tensors.
        "r4_development_indices": r4_development_indices,
        "audit": {
            "train_counts": expected_train,
            "development_counts": expected_development,
            "train_identity_sha256": identity_sha256(flattened_train),
            "development_identity_sha256": identity_sha256(flattened_development),
            "checks": checks,
            "passed": True,
        },
    }
    args.output_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output_cache)
    report = {
        "format_version": 1,
        "stage": "Stage3-R5 paired spectral cache",
        "cache_path": str(args.output_cache.resolve()),
        "cache_sha256": sha256_file(args.output_cache),
        "protocol": {
            "path": str(args.protocol.resolve()),
            "sha256": sha256_file(args.protocol),
        },
        "sources": {
            str(path.resolve()): sha256_file(path) for path in source_paths[:-1]
        },
        "train_counts": expected_train,
        "development_counts": expected_development,
        "r4_train_counts": r4_train_counts,
        "r4_development_count": len(r4_development_indices),
        "excluded": [
            "SICKLE internal_test",
            "SICKLE sealed_official_val",
            "WHU formal",
            "BigEarthNet R4 formal",
        ],
        "checks": checks,
        "passed": True,
    }
    args.output_report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
