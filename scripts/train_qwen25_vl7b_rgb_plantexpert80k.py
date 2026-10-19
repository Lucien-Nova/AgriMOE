#!/usr/bin/env python3
"""Train the preregistered Qwen2.5-VL AgriMoE on PlantExpertVQA-80k."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import sha256_file
from scripts import train_qwen25_vl7b_rgb_pilot as pilot
from scripts import train_qwen25_vl7b_rgb_warmstart_screen as warmstart

EXPECTED_MANIFEST_STATUS = (
    "QWEN25_VL7B_RGB_PLANTEXPERT80K_TRAIN_MANIFEST_FROZEN"
)
EXPECTED_PROTOCOL_STATUS = "QWEN25_VL7B_RGB_PLANTEXPERT80K_PREREGISTERED"
EXPECTED_RECORDS = 80_000
EXPECTED_TASK_COUNTS = {
    0: 10_000,
    1: 9_220,
    2: 9_780,
    3: 12_000,
    4: 17_000,
    5: 22_000,
}
EXPECTED_MODE_COUNTS = {"generation": 61_000, "short": 19_000}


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


def load_plantexpert80k_manifest(
    path: Path, expected_sha256: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if sha256_file(path) != expected_sha256:
        raise ValueError("PlantExpertVQA-80k manifest SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    records = payload.get("records")
    if (
        payload.get("status") != EXPECTED_MANIFEST_STATUS
        or not isinstance(records, list)
        or len(records) != EXPECTED_RECORDS
        or int(payload.get("development_records_selected", -1)) != 0
        or int(payload.get("test_records_selected", -1)) != 0
    ):
        raise ValueError("manifest is not the frozen PlantExpertVQA-80k Train cohort")
    if any(
        record.get("dataset") != "PlantExpertVQA"
        or record.get("split") != "train"
        for record in records
    ):
        raise PermissionError("PlantExpertVQA-80k manifest contains a non-Train row")
    task_counts = Counter(int(record["task_id"]) for record in records)
    mode_counts = Counter(str(record["answer_mode"]) for record in records)
    visual_groups = {str(record["visual_group_id"]) for record in records}
    image_hashes = {str(record["image_sha256"]) for record in records}
    if (
        dict(task_counts) != EXPECTED_TASK_COUNTS
        or dict(mode_counts) != EXPECTED_MODE_COUNTS
        or len(visual_groups) != EXPECTED_RECORDS
        or len(image_hashes) != EXPECTED_RECORDS
    ):
        raise ValueError("PlantExpertVQA-80k manifest balance or uniqueness differs")
    identity = ordered_identity(records)
    if identity != payload.get("ordered_identity_sha256"):
        raise ValueError("PlantExpertVQA-80k ordered identity differs")
    return records, {
        "path": str(path),
        "sha256": expected_sha256,
        "ordered_identity_sha256": identity,
        "record_count": len(records),
        "task_counts": {str(key): value for key, value in sorted(task_counts.items())},
        "answer_mode_counts": dict(sorted(mode_counts.items())),
        "unique_visual_group_count": len(visual_groups),
        "unique_image_hash_count": len(image_hashes),
    }


def main() -> None:
    pilot.load_manifest = load_plantexpert80k_manifest
    warmstart.EXPECTED_STATUS = EXPECTED_PROTOCOL_STATUS
    warmstart.main()


if __name__ == "__main__":
    main()
