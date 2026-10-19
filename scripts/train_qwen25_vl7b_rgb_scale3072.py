#!/usr/bin/env python3
"""Run the preregistered 3,072-row RGB scale arm with a strict Train loader."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import sha256_file
from scripts import train_qwen25_vl7b_rgb_pilot as pilot
from scripts import train_qwen25_vl7b_rgb_warmstart_screen as warmstart

EXPECTED_STATUS = "QWEN25_VL7B_RGB_SCALE3072_TRAIN_MANIFEST_FROZEN"


def load_scale_manifest(
    path: Path, expected_sha256: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if sha256_file(path) != expected_sha256:
        raise ValueError("RGB scale manifest SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    records = payload.get("records")
    if (
        payload.get("status") != EXPECTED_STATUS
        or not isinstance(records, list)
        or len(records) != 3_072
        or int(payload.get("per_bucket", -1)) != 256
        or int(payload.get("pilot_subset_count", -1)) != 768
        or int(payload.get("development_records_selected", -1)) != 0
        or int(payload.get("test_records_selected", -1)) != 0
    ):
        raise ValueError("manifest is not the frozen 3,072-row RGB scale cohort")
    if any(record.get("split") != "train" for record in records):
        raise PermissionError("RGB scale manifest contains a non-Train row")
    bucket_counts = Counter(
        f"{record['dataset']}::task_{record['task_id']}" for record in records
    )
    mode_counts = Counter(str(record["answer_mode"]) for record in records)
    if (
        len(bucket_counts) != 12
        or set(bucket_counts.values()) != {256}
        or mode_counts != {"generation": 2_560, "short": 512}
    ):
        raise ValueError("RGB scale manifest balance differs")
    identity_rows = [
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
    observed_identity = hashlib.sha256("\n".join(identity_rows).encode()).hexdigest()
    if observed_identity != payload.get("ordered_identity_sha256"):
        raise ValueError("RGB scale manifest ordered identity differs")
    return records, {
        "path": str(path),
        "sha256": expected_sha256,
        "ordered_identity_sha256": observed_identity,
        "identity_without_answer_mode_sha256": payload[
            "identity_without_answer_mode_sha256"
        ],
        "record_count": len(records),
        "per_bucket": int(payload["per_bucket"]),
        "pilot_subset_count": int(payload["pilot_subset_count"]),
        "answer_mode_counts": dict(sorted(mode_counts.items())),
    }


def main() -> None:
    pilot.load_manifest = load_scale_manifest
    warmstart.main()


if __name__ == "__main__":
    main()
