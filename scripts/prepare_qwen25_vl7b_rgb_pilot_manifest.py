#!/usr/bin/env python3
"""Freeze the balanced Train-only RGB manifest shared by A0--A3 pilots."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language import answer_mode_id

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "outputs/cache/stage2b_online_metadata_v1.pt"
DEFAULT_OUTPUT = ROOT / "outputs/qwen25_vl7b_rgb_pilot_manifest_20260920_v1"
SOURCE_SHA256 = "d6a79363b47cd244432efcec16591e1067ba0dace9d0be6db05fc0e5968b0852"
DATASETS = ("CDDM", "PlantExpertVQA")
TASK_IDS = tuple(range(6))
PER_BUCKET = 64
SEED = 20260920


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def mode_for_task(task_id: int) -> str:
    """Map the two-dataset task taxonomy to its supervised output contract."""

    if task_id not in TASK_IDS:
        raise ValueError(f"unsupported RGB pilot task ID: {task_id}")
    return "short" if task_id in {1, 2, 3} else "generation"


def select_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Take an equal deterministic prefix per dataset-task and shuffle it once."""

    buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        dataset = str(record.get("dataset"))
        task_id = int(record.get("task_id", -1))
        split = str(record.get("split"))
        if dataset not in DATASETS or task_id not in TASK_IDS or split != "train":
            continue
        buckets[(dataset, task_id)].append(record)
    expected = {(dataset, task_id) for dataset in DATASETS for task_id in TASK_IDS}
    if set(buckets) != expected:
        raise ValueError("source metadata lacks a required RGB Train bucket")

    selected = []
    for key in sorted(expected):
        candidates = buckets[key]
        if len(candidates) < PER_BUCKET:
            raise ValueError(f"insufficient Train rows in bucket {key}")
        for source in candidates[:PER_BUCKET]:
            answer_mode = mode_for_task(int(source["task_id"]))
            selected.append(
                {
                    key: value
                    for key, value in source.items()
                    if key != "text_embedding"
                }
                | {
                    "answer_mode": answer_mode,
                    "answer_mode_id": answer_mode_id(answer_mode),
                }
            )
    random.Random(SEED).shuffle(selected)
    sample_ids = [str(record["sample_id"]) for record in selected]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("RGB pilot selection contains duplicate sample IDs")
    return selected


def ordered_identity(records: list[dict[str, Any]]) -> str:
    rows = [
        "\t".join(
            (
                str(record["sample_id"]),
                str(record["image_sha256"]),
                str(record["dataset"]),
                str(record["task_id"]),
                str(record["answer_mode"]),
            )
        )
        for record in records
    ]
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    if not source.is_file() or sha256_file(source) != SOURCE_SHA256:
        raise ValueError("Stage 2B Train metadata identity differs")
    output_dir = args.output_dir.expanduser().resolve()
    manifest_path = output_dir / "manifest.pt"
    report_path = output_dir / "report.json"
    if manifest_path.exists() or report_path.exists():
        raise FileExistsError(f"refusing to overwrite RGB pilot manifest: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = torch.load(source, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1 or not isinstance(payload.get("train"), list):
        raise ValueError("unsupported Stage 2B metadata payload")
    selected = select_records(payload["train"])
    bucket_counts = Counter(
        f"{record['dataset']}::task_{record['task_id']}" for record in selected
    )
    mode_counts = Counter(str(record["answer_mode"]) for record in selected)
    manifest = {
        "format_version": 1,
        "status": "QWEN25_VL7B_RGB_PILOT_TRAIN_MANIFEST_FROZEN",
        "scope": "Train-only RGB A0-A3 pilot; no Development/Test examples",
        "source_metadata_sha256": SOURCE_SHA256,
        "seed": SEED,
        "per_bucket": PER_BUCKET,
        "records": selected,
        "ordered_identity_sha256": ordered_identity(selected),
        "development_records_selected": 0,
        "test_records_selected": 0,
    }
    atomic_torch_save(manifest_path, manifest)
    report = {
        key: value for key, value in manifest.items() if key != "records"
    } | {
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "record_count": len(selected),
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "answer_mode_counts": dict(sorted(mode_counts.items())),
        "legacy_text_embeddings_copied": 0,
        "all_records_train": all(record["split"] == "train" for record in selected),
        "all_images_present": all(Path(record["image_path"]).is_file() for record in selected),
    }
    if set(bucket_counts.values()) != {PER_BUCKET} or len(selected) != 768:
        raise RuntimeError("RGB pilot manifest balance differs from registration")
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
