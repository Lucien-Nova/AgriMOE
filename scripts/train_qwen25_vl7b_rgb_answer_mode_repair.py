#!/usr/bin/env python3
"""Run the preregistered B1 repair with its identity-checked Train manifest."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import sha256_file
from scripts import train_qwen25_vl7b_rgb_pilot as pilot
from scripts import train_qwen25_vl7b_rgb_warmstart_screen as warmstart

EXPECTED_STATUS = "QWEN25_VL7B_RGB_ANSWER_MODE_REPAIR_MANIFEST_FROZEN"


def load_repaired_manifest(
    path: Path, expected_sha256: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if sha256_file(path) != expected_sha256:
        raise ValueError("answer-mode repair manifest SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    records = payload.get("records")
    if (
        payload.get("status") != EXPECTED_STATUS
        or not isinstance(records, list)
        or len(records) != 768
        or int(payload.get("changed_record_count", -1)) != 256
        or payload.get("changed_fields") != ["answer_mode", "answer_mode_id"]
        or int(payload.get("development_records_selected", -1)) != 0
        or int(payload.get("test_records_selected", -1)) != 0
    ):
        raise ValueError("manifest is not the frozen answer-mode repair cohort")
    if any(record.get("split") != "train" for record in records):
        raise PermissionError("answer-mode repair manifest contains a non-Train row")
    mode_counts = Counter(str(record["answer_mode"]) for record in records)
    if mode_counts != {"generation": 640, "short": 128}:
        raise ValueError("answer-mode repair counts differ")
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
        raise ValueError("answer-mode repair ordered identity differs")
    return records, {
        "path": str(path),
        "sha256": expected_sha256,
        "ordered_identity_sha256": observed_identity,
        "identity_without_answer_mode_sha256": payload[
            "identity_without_answer_mode_sha256"
        ],
        "record_count": len(records),
        "changed_record_count": int(payload["changed_record_count"]),
        "answer_mode_counts": dict(sorted(mode_counts.items())),
    }


def main() -> None:
    pilot.load_manifest = load_repaired_manifest
    warmstart.main()


if __name__ == "__main__":
    main()
