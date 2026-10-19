#!/usr/bin/env python3
"""Materialize the frozen Track B Train/Calibration rows for native RSGPT.

The RSGPT environment intentionally does not depend on PyArrow or the AgriMoE
training package.  This one-time converter therefore resolves the already
frozen manifests in the GFM environment and writes only the two authorized
partitions.  It never opens a retained Test or Independent-Holdout manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from agrimoe.data.track_b import load_track_b_manifest
from agrimoe.evaluation.formal_vlm import build_formal_prompt


ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (ROOT / candidate).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-contract", type=Path, required=True)
    parser.add_argument("--data-contract-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def convert_rows(samples: list[Any], *, dataset: str, split: str) -> list[dict[str, Any]]:
    rows = []
    for sample in samples:
        formal = build_formal_prompt(sample.question, answer_mode=sample.answer_mode)
        rows.append(
            {
                "sample_id": sample.question_id,
                "dataset": dataset,
                "split": split,
                "task": sample.task,
                "answer_mode": sample.answer_mode,
                "image_path": str(sample.image_path),
                "question": sample.question,
                "answer": sample.answer,
                # RSGPT has no chat-template system channel.  Keep the frozen
                # system instruction as a deterministic native text prefix.
                "text_input": f"{formal.system}\n\n{formal.user}",
            }
        )
    return rows


def load_partition(entries: list[dict[str, Any]], *, split: str) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for entry in entries:
        manifest = resolve(str(entry["path"]))
        if file_sha256(manifest) != entry["sha256"]:
            raise ValueError(f"frozen Track B manifest drifted: {manifest}")
        samples = load_track_b_manifest(manifest, dataset=str(entry["dataset"]))
        if len(samples) != int(entry["records"]):
            raise ValueError(f"Track B record count drifted: {manifest}")
        converted.extend(convert_rows(samples, dataset=str(entry["dataset"]), split=split))
    ids = [row["sample_id"] for row in converted]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate Track B sample IDs in {split}")
    return converted


def write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return file_sha256(path)


def main() -> None:
    args = parse_args()
    contract_path = args.data_contract.resolve()
    if file_sha256(contract_path) != args.data_contract_sha256:
        raise ValueError("Track B data contract SHA-256 mismatch")
    contract = json.loads(contract_path.read_text())
    if contract.get("sealed_test_allowed") is not False:
        raise PermissionError("RSGPT conversion refuses a Test-authorizing contract")

    training = contract["training"]["manifests"]
    calibration = contract["calibration"]["manifests"]
    train_rows = load_partition(training, split="train")
    calibration_rows = load_partition(calibration, split="calibration")
    output = args.output_dir.resolve()
    metadata = {
        "schema_version": 1,
        "scope": "RSGPT Track B native adaptation data conversion",
        "data_contract": str(contract_path),
        "data_contract_sha256": args.data_contract_sha256,
        "sealed_test_forward_count": 0,
        "partitions": {
            "train": {"records": len(train_rows)},
            "calibration": {"records": len(calibration_rows)},
        },
    }
    train_path = output / "train.json"
    calibration_path = output / "calibration.json"
    train_sha = write_json(train_path, {**metadata, "split": "train", "records": train_rows})
    calibration_sha = write_json(
        calibration_path,
        {**metadata, "split": "calibration", "records": calibration_rows},
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "train": {"path": str(train_path), "sha256": train_sha, "records": len(train_rows)},
                "calibration": {
                    "path": str(calibration_path),
                    "sha256": calibration_sha,
                    "records": len(calibration_rows),
                },
                "sealed_test_forward_count": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
