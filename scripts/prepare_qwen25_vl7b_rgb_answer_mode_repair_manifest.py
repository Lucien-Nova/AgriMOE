#!/usr/bin/env python3
"""Repair only the answer-mode contract in the frozen 768-row RGB Train cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language import answer_mode_id

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "outputs/qwen25_vl7b_rgb_pilot_manifest_20260920_v1/manifest.pt"
DEFAULT_OUTPUT = (
    ROOT / "outputs/qwen25_vl7b_rgb_answer_mode_repair_manifest_20260920_v1"
)
SOURCE_SHA256 = "dc6d08432ea8d92f02f1d6891161fa11777ebe89cd269a8338bb30159d88c316"
EXPECTED_SOURCE_STATUS = "QWEN25_VL7B_RGB_PILOT_TRAIN_MANIFEST_FROZEN"
OUTPUT_STATUS = "QWEN25_VL7B_RGB_ANSWER_MODE_REPAIR_MANIFEST_FROZEN"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def development_contract_mode(dataset: str, task_id: int) -> str:
    """Return the frozen Development answer mode for the shared RGB taxonomy."""

    if task_id not in range(6):
        raise ValueError(f"unsupported RGB task ID: {task_id}")
    if dataset == "CDDM":
        return "generation"
    if dataset == "PlantExpertVQA":
        return "short" if task_id in {1, 2} else "generation"
    raise ValueError(f"unsupported RGB dataset: {dataset}")


def identity_without_answer_mode(records: list[dict[str, Any]]) -> str:
    rows = [
        "\t".join(
            (
                str(record["sample_id"]),
                str(record["image_sha256"]),
                str(record["dataset"]),
                str(record["task_id"]),
            )
        )
        for record in records
    ]
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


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


def repair_records(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    repaired = []
    changes = []
    for position, source in enumerate(records):
        mode = development_contract_mode(
            str(source["dataset"]), int(source["task_id"])
        )
        target = {
            **source,
            "answer_mode": mode,
            "answer_mode_id": answer_mode_id(mode),
        }
        changed_fields = sorted(
            key for key in set(source) | set(target) if source.get(key) != target.get(key)
        )
        if changed_fields:
            if changed_fields != ["answer_mode", "answer_mode_id"]:
                raise RuntimeError(
                    f"answer-mode repair changed forbidden fields: {changed_fields}"
                )
            changes.append(
                {
                    "position": position,
                    "sample_id": str(source["sample_id"]),
                    "dataset": str(source["dataset"]),
                    "task_id": int(source["task_id"]),
                    "from": str(source["answer_mode"]),
                    "to": mode,
                }
            )
        repaired.append(target)
    return repaired, changes


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    if not source.is_file() or sha256_file(source) != SOURCE_SHA256:
        raise ValueError("frozen RGB pilot manifest identity differs")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    records = payload.get("records")
    if (
        payload.get("status") != EXPECTED_SOURCE_STATUS
        or not isinstance(records, list)
        or len(records) != 768
        or int(payload.get("development_records_selected", -1)) != 0
        or int(payload.get("test_records_selected", -1)) != 0
    ):
        raise ValueError("source is not the frozen 768-row Train-only cohort")
    repaired, changes = repair_records(records)
    mode_counts = Counter(str(record["answer_mode"]) for record in repaired)
    if len(changes) != 256 or mode_counts != {"generation": 640, "short": 128}:
        raise RuntimeError("answer-mode repair count differs from the registered contract")
    if identity_without_answer_mode(records) != identity_without_answer_mode(repaired):
        raise RuntimeError("answer-mode repair changed sample identity or ordering")
    if any(record.get("split") != "train" for record in repaired):
        raise PermissionError("answer-mode repair contains a non-Train row")

    output_dir = args.output_dir.expanduser().resolve()
    manifest_path = output_dir / "manifest.pt"
    report_path = output_dir / "report.json"
    if manifest_path.exists() or report_path.exists():
        raise FileExistsError(f"refusing to overwrite repaired manifest: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    repaired_payload = {
        **{key: value for key, value in payload.items() if key != "records"},
        "status": OUTPUT_STATUS,
        "scope": (
            "Train-only answer-mode contract repair; identical 768 rows and order; "
            "no Development/Test examples"
        ),
        "parent_manifest_sha256": SOURCE_SHA256,
        "records": repaired,
        "ordered_identity_sha256": ordered_identity(repaired),
        "identity_without_answer_mode_sha256": identity_without_answer_mode(repaired),
        "changed_record_count": len(changes),
        "changed_fields": ["answer_mode", "answer_mode_id"],
    }
    atomic_torch_save(manifest_path, repaired_payload)
    report = {
        key: value for key, value in repaired_payload.items() if key != "records"
    } | {
        "manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
            "record_count": len(repaired),
        },
        "source": {"path": str(source), "sha256": SOURCE_SHA256},
        "answer_mode_counts": dict(sorted(mode_counts.items())),
        "change_counts": dict(
            sorted(
                Counter(
                    f"{row['dataset']}::task_{row['task_id']}::{row['from']}->{row['to']}"
                    for row in changes
                ).items()
            )
        ),
        "checks": {
            "record_count_768": len(repaired) == 768,
            "exactly_256_rows_changed": len(changes) == 256,
            "only_answer_mode_fields_changed": True,
            "sample_identity_and_order_unchanged": True,
            "generation_count_640": mode_counts["generation"] == 640,
            "short_count_128": mode_counts["short"] == 128,
            "all_rows_train": all(record["split"] == "train" for record in repaired),
            "development_rows_zero": int(
                repaired_payload["development_records_selected"]
            )
            == 0,
            "test_rows_zero": int(repaired_payload["test_records_selected"]) == 0,
        },
    }
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
