#!/usr/bin/env python3
"""Convert the frozen Stage 2A token cache into a compact raw-image Stage 2B manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.data import CDDMDataset, PlantExpertVQADataset
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2a-cache", type=Path, required=True)
    parser.add_argument("--expected-stage2a-cache-sha256", required=True)
    parser.add_argument("--cddm-root", type=Path, required=True)
    parser.add_argument("--plant-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def image_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_source_lookup(
    cddm_root: Path, plant_root: Path, split: str
) -> dict[str, dict[str, Any]]:
    """Index source annotations without opening every image during manifest construction."""

    cddm = CDDMDataset(
        cddm_root / "Crop_Disease_train_llava" / "Crop_Disease_train_llava.json",
        cddm_root / "CDDM-images" / "images",
        split,
    )
    lookup = {
        record["sample_id"]: {
            "dataset": "CDDM",
            "question": record["question"],
            "answer": record["answer"],
            "image_path": str((cddm.image_root / record["image_relative"]).resolve()),
        }
        for record in cddm.records
    }
    plant = PlantExpertVQADataset(plant_root, split, require_images=False)
    for row in plant.records:
        sample_id = f"plant-expert-{row['qa_id']}"
        if sample_id in lookup:
            raise ValueError(f"duplicate cross-dataset sample ID: {sample_id}")
        lookup[sample_id] = {
            "dataset": "PlantExpertVQA",
            "question": str(row["question_text"]).strip(),
            "answer": str(row["answer"]).strip(),
            "image_path": str(plant._image_path(row["image_path"]).resolve()),
        }
    return lookup


def compact_records(
    samples: list[Any],
    source_lookup: dict[str, dict[str, Any]],
    split: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    records = []
    bucket_counts: Counter[str] = Counter()
    image_hash_cache: dict[Path, str] = {}
    for sample in samples:
        stage2 = sample.stage2
        source = source_lookup.get(stage2.sample_id)
        if source is None:
            raise KeyError(f"cached sample is absent from source annotations: {stage2.sample_id}")
        if sample.question != source["question"] or sample.answer != source["answer"]:
            raise ValueError(f"cached question/answer changed: {stage2.sample_id}")
        if stage2.text_embedding is None or stage2.semantics.task_id is None:
            raise ValueError(f"Stage 2B requires text and task metadata: {stage2.sample_id}")
        image_path = Path(source["image_path"])
        if not image_path.is_file():
            raise FileNotFoundError(f"selected Stage 2B image is missing: {image_path}")
        if image_path not in image_hash_cache:
            image_hash_cache[image_path] = image_sha256(image_path)
        task_id = int(stage2.semantics.task_id)
        bucket_counts[f"{source['dataset']}::task_{task_id}"] += 1
        records.append(
            {
                "sample_id": stage2.sample_id,
                "pair_id": stage2.pair_id,
                "dataset": source["dataset"],
                "split": split,
                "task_id": task_id,
                "question": sample.question,
                "answer": sample.answer,
                "semantics": stage2.semantics,
                "text_embedding": stage2.text_embedding.contiguous(),
                "image_path": str(image_path),
                "image_sha256": image_hash_cache[image_path],
            }
        )
    return records, dict(sorted(bucket_counts.items()))


def ordered_image_identity_sha256(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        identity = (
            f"{record['sample_id']}\0{record['image_path']}\0{record['image_sha256']}\n"
        )
        digest.update(identity.encode())
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("Stage 2B metadata output already exists; refusing overwrite")
    cache_sha = sha256_file(args.stage2a_cache)
    if cache_sha != args.expected_stage2a_cache_sha256:
        raise ValueError("frozen Stage 2A cache SHA mismatch")
    payload = torch.load(args.stage2a_cache, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 2:
        raise ValueError("Stage 2B requires the audited Stage 2A v2 cache")

    train_lookup = build_source_lookup(args.cddm_root, args.plant_root, "train")
    development_lookup = build_source_lookup(args.cddm_root, args.plant_root, "val")
    train, train_counts = compact_records(payload["train"], train_lookup, "train")
    development, development_counts = compact_records(
        payload["val"], development_lookup, "development"
    )
    expected_train_counts = {
        f"{dataset}::task_{task}": 2000
        for dataset in ("CDDM", "PlantExpertVQA")
        for task in range(6)
    }
    expected_development_counts = {
        f"{dataset}::task_{task}": 200
        for dataset in ("CDDM", "PlantExpertVQA")
        for task in range(6)
    }
    if train_counts != expected_train_counts or development_counts != expected_development_counts:
        raise ValueError("Stage 2B metadata does not preserve the frozen 12 balanced buckets")

    compact = {
        "format_version": 1,
        "source_stage2a_cache_sha256": cache_sha,
        "source_provenance": payload["provenance"],
        "train": train,
        "development": development,
    }
    atomic_torch_save(args.output, compact)
    report = {
        "format_version": 1,
        "scope": "Stage 2B Train/Development metadata only; no retained Test access",
        "source_stage2a_cache": {
            "path": str(args.stage2a_cache.resolve()),
            "sha256": cache_sha,
        },
        "metadata_cache": {
            "path": str(args.output.resolve()),
            "sha256": sha256_file(args.output),
        },
        "train_sample_count": len(train),
        "development_sample_count": len(development),
        "train_bucket_counts": train_counts,
        "development_bucket_counts": development_counts,
        "train_ordered_image_identity_sha256": ordered_image_identity_sha256(train),
        "development_ordered_image_identity_sha256": ordered_image_identity_sha256(development),
        "all_selected_images_hashed": all(record["image_sha256"] for record in train + development),
        "sealed_test_consumed": False,
        "passed": True,
    }
    atomic_write_json(args.report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
