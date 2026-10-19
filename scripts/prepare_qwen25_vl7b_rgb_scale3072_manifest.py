#!/usr/bin/env python3
"""Freeze the corrected 3,072-row Train-only RGB scale cohort."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language import answer_mode_id
from scripts.prepare_qwen25_vl7b_rgb_answer_mode_repair_manifest import (
    development_contract_mode,
    identity_without_answer_mode,
    ordered_identity,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "outputs/cache/stage2b_online_metadata_v1.pt"
DEFAULT_PILOT = (
    ROOT / "outputs/qwen25_vl7b_rgb_answer_mode_repair_manifest_20260920_v1/manifest.pt"
)
DEFAULT_OUTPUT = ROOT / "outputs/qwen25_vl7b_rgb_scale3072_manifest_20260920_v1"
SOURCE_SHA256 = "d6a79363b47cd244432efcec16591e1067ba0dace9d0be6db05fc0e5968b0852"
PILOT_SHA256 = "d4c7fdab3b53b2a9a94c2f585860e76f4c43c6de2a80f2efc85d50b800d31b7a"
OUTPUT_STATUS = "QWEN25_VL7B_RGB_SCALE3072_TRAIN_MANIFEST_FROZEN"
DATASETS = ("CDDM", "PlantExpertVQA")
TASK_IDS = tuple(range(6))
PER_BUCKET = 256
SEED = 20260920


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--pilot-manifest", type=Path, default=DEFAULT_PILOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def select_scale_records(
    records: list[dict[str, Any]], *, per_bucket: int = PER_BUCKET
) -> list[dict[str, Any]]:
    """Select an equal deterministic Train prefix per dataset-task bucket."""

    if per_bucket <= 0:
        raise ValueError("per_bucket must be positive")
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        dataset = str(record.get("dataset"))
        task_id = int(record.get("task_id", -1))
        if (
            dataset in DATASETS
            and task_id in TASK_IDS
            and record.get("split") == "train"
        ):
            buckets[(dataset, task_id)].append(record)
    expected = {(dataset, task_id) for dataset in DATASETS for task_id in TASK_IDS}
    if set(buckets) != expected:
        raise ValueError("source metadata lacks a required RGB Train bucket")

    selected = []
    for key in sorted(expected):
        candidates = buckets[key]
        if len(candidates) < per_bucket:
            raise ValueError(f"insufficient Train rows in bucket {key}")
        for source in candidates[:per_bucket]:
            mode = development_contract_mode(str(source["dataset"]), int(source["task_id"]))
            selected.append(
                {
                    name: value
                    for name, value in source.items()
                    if name != "text_embedding"
                }
                | {
                    "answer_mode": mode,
                    "answer_mode_id": answer_mode_id(mode),
                }
            )
    random.Random(SEED).shuffle(selected)
    sample_ids = [str(record["sample_id"]) for record in selected]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("RGB scale selection contains duplicate sample IDs")
    return selected


def checked_pilot_ids(path: Path) -> set[str]:
    if sha256_file(path) != PILOT_SHA256:
        raise ValueError("repaired RGB pilot manifest identity differs")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    records = payload.get("records")
    if (
        payload.get("status")
        != "QWEN25_VL7B_RGB_ANSWER_MODE_REPAIR_MANIFEST_FROZEN"
        or not isinstance(records, list)
        or len(records) != 768
        or any(record.get("split") != "train" for record in records)
    ):
        raise ValueError("repaired RGB pilot manifest contract differs")
    return {str(record["sample_id"]) for record in records}


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    if not source.is_file() or sha256_file(source) != SOURCE_SHA256:
        raise ValueError("Stage 2B Train metadata identity differs")
    pilot_path = args.pilot_manifest.expanduser().resolve()
    pilot_ids = checked_pilot_ids(pilot_path)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1 or not isinstance(payload.get("train"), list):
        raise ValueError("unsupported Stage 2B metadata payload")
    selected = select_scale_records(payload["train"])
    selected_ids = {str(record["sample_id"]) for record in selected}
    if not pilot_ids <= selected_ids:
        raise RuntimeError("expanded RGB cohort does not contain the frozen pilot cohort")

    bucket_counts = Counter(
        f"{record['dataset']}::task_{record['task_id']}" for record in selected
    )
    mode_counts = Counter(str(record["answer_mode"]) for record in selected)
    if (
        len(selected) != 3_072
        or set(bucket_counts.values()) != {PER_BUCKET}
        or mode_counts != {"generation": 2_560, "short": 512}
    ):
        raise RuntimeError("RGB scale cohort differs from the registered design")
    if any(record.get("split") != "train" for record in selected):
        raise PermissionError("RGB scale cohort contains a non-Train row")

    output_dir = args.output_dir.expanduser().resolve()
    manifest_path = output_dir / "manifest.pt"
    report_path = output_dir / "report.json"
    if manifest_path.exists() or report_path.exists():
        raise FileExistsError(f"refusing to overwrite RGB scale manifest: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1,
        "status": OUTPUT_STATUS,
        "scope": (
            "Corrected 3,072-row RGB Train-only scale cohort; 256 rows per "
            "dataset-task; no Development/Test examples"
        ),
        "source_metadata_sha256": SOURCE_SHA256,
        "parent_pilot_manifest_sha256": PILOT_SHA256,
        "seed": SEED,
        "per_bucket": PER_BUCKET,
        "records": selected,
        "ordered_identity_sha256": ordered_identity(selected),
        "identity_without_answer_mode_sha256": identity_without_answer_mode(selected),
        "pilot_subset_count": len(pilot_ids),
        "development_records_selected": 0,
        "test_records_selected": 0,
    }
    atomic_torch_save(manifest_path, manifest)
    report = {
        key: value for key, value in manifest.items() if key != "records"
    } | {
        "manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
            "record_count": len(selected),
        },
        "source": {"path": str(source), "sha256": SOURCE_SHA256},
        "parent_pilot": {"path": str(pilot_path), "sha256": PILOT_SHA256},
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "answer_mode_counts": dict(sorted(mode_counts.items())),
        "checks": {
            "record_count_3072": len(selected) == 3_072,
            "twelve_balanced_buckets": len(bucket_counts) == 12
            and set(bucket_counts.values()) == {PER_BUCKET},
            "frozen_pilot_is_subset": pilot_ids <= selected_ids,
            "pilot_subset_count_768": len(pilot_ids) == 768,
            "all_rows_train": all(record["split"] == "train" for record in selected),
            "development_rows_zero": True,
            "test_rows_zero": True,
            "legacy_text_embeddings_copied_zero": all(
                "text_embedding" not in record for record in selected
            ),
            "all_images_present": all(
                Path(record["image_path"]).is_file() for record in selected
            ),
        },
    }
    if not all(report["checks"].values()):
        raise RuntimeError("RGB scale manifest audit failed")
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
