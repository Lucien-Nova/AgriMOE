#!/usr/bin/env python3
"""Create a class-stratified Train/Development WHU-Hi manifest without Test records."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--development-fraction", type=float, default=0.2)
    return parser.parse_args()


def rank_record(record: dict[str, Any], seed: int) -> str:
    value = f"whu-native-probe-stratified-v1\0{record['sample_id']}\0{seed}".encode()
    return hashlib.sha256(value).hexdigest()


def stratified_non_test_records(
    records: list[dict[str, Any]], seed: int, development_fraction: float
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not 0 < development_fraction < 0.5:
        raise ValueError("Development fraction must be between zero and one half")
    sample_ids = [str(record["sample_id"]) for record in records]
    if not records or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("source WHU records are empty or duplicated")
    if any(record.get("split") not in {"train", "val"} for record in records):
        raise PermissionError("source WHU records include a non-Train/Development split")
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        label = int(record["dominant_label"])
        if label <= 0:
            raise ValueError("WHU native probe requires a positive dominant label")
        grouped[label].append(record)
    if sorted(grouped) != list(range(1, max(grouped) + 1)):
        raise ValueError("WHU native probe classes are not contiguous one-based IDs")

    train: list[dict[str, Any]] = []
    development: list[dict[str, Any]] = []
    class_counts = {}
    for label, class_records in sorted(grouped.items()):
        ordered = sorted(
            class_records,
            key=lambda record: (rank_record(record, seed), record["sample_id"]),
        )
        development_count = max(1, round(len(ordered) * development_fraction))
        if development_count >= len(ordered):
            raise ValueError(f"class {label} is too small for a stratified split")
        development_ids = {
            str(record["sample_id"]) for record in ordered[:development_count]
        }
        class_train = []
        class_development = []
        for record in class_records:
            target = (
                class_development
                if str(record["sample_id"]) in development_ids
                else class_train
            )
            target.append({**record, "split": "val" if target is class_development else "train"})
        train.extend(class_train)
        development.extend(class_development)
        class_counts[str(label)] = {
            "total": len(class_records),
            "train": len(class_train),
            "development": len(class_development),
        }
    output = sorted(train, key=lambda record: record["sample_id"])
    output.extend(sorted(development, key=lambda record: record["sample_id"]))
    if Counter(record["split"] for record in output) != {
        "train": len(train),
        "val": len(development),
    }:
        raise RuntimeError("stratified WHU split accounting failed")
    return output, {
        "split_counts": {"train": len(train), "val": len(development)},
        "class_counts": class_counts,
    }


def build_manifest(
    source: dict[str, Any], source_sha256: str, seed: int, development_fraction: float
) -> dict[str, Any]:
    records = source.get("patches")
    if not isinstance(records, list):
        raise TypeError("source WHU manifest has no patch records")
    patches, audit = stratified_non_test_records(records, seed, development_fraction)
    return {
        **{key: value for key, value in source.items() if key not in {"patches", "split_counts"}},
        "format_version": 2,
        "protocol": "whu-hi-longkou-native-probe-stratified-non-test-v1",
        "scope": "all and only the parent Train/Val patches; no parent Test record",
        "parent_manifest_sha256": source_sha256,
        "split_strategy": (
            "deterministic dominant-label-stratified 80/20 Train/Development over the "
            "parent non-overlapping Train+Val patches"
        ),
        "seed": seed,
        "development_fraction": development_fraction,
        "split_counts": audit["split_counts"],
        "class_split_counts": audit["class_counts"],
        "patches": patches,
    }


def main() -> None:
    args = parse_args()
    source_path = args.source.expanduser().resolve()
    if sha256_file(source_path) != args.source_sha256:
        raise ValueError("source WHU manifest SHA-256 mismatch")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite WHU native-probe manifest: {args.output}")
    source = json.loads(source_path.read_text())
    manifest = build_manifest(
        source, args.source_sha256, args.seed, args.development_fraction
    )
    atomic_write_json(args.output, manifest)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "sha256": sha256_file(args.output),
                "split_counts": manifest["split_counts"],
                "class_split_counts": manifest["class_split_counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
