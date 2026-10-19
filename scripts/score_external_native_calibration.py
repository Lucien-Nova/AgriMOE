#!/usr/bin/env python3
"""Replay reference-free native predictions through the frozen common scorer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from agrimoe.data.track_b import load_track_b_manifest
from agrimoe.evaluation.formal_runner import from_track_b_sample, run_calibration

ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (ROOT / candidate).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-contract", type=Path, required=True)
    parser.add_argument("--data-contract-sha256", required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


class ReplayAdapter:
    """Return precomputed native predictions without exposing references to workers."""

    native_multi_image = True

    def __init__(self, model_id: str, predictions: dict[str, str]) -> None:
        self.model_id = model_id
        self.predictions = predictions

    def generate(self, sample: Any, prompt: Any) -> str:
        del prompt
        return self.predictions[sample.sample_id]


def main() -> None:
    args = parse_args()
    if file_sha256(args.data_contract.resolve()) != args.data_contract_sha256:
        raise ValueError("native scorer data contract SHA-256 mismatch")
    contract = json.loads(args.data_contract.read_text())
    if contract.get("state") != "FROZEN_TEST_SEALED":
        raise PermissionError("native scorer refuses an unsealed data contract")
    job = json.loads(args.job.read_text())
    if job.get("split") != "calibration" or job.get("sealed_test_forward_count") != 0:
        raise PermissionError("native scorer accepts only reference-free Calibration jobs")
    if job["data_contract"]["sha256"] != args.data_contract_sha256:
        raise ValueError("native prediction job used a different data contract")

    samples = []
    for entry in contract["calibration"]["manifests"]:
        manifest = resolve(entry["path"])
        if file_sha256(manifest) != entry["sha256"]:
            raise ValueError(f"Calibration manifest drifted: {manifest}")
        loaded = load_track_b_manifest(manifest, dataset=entry["dataset"])
        samples.extend(from_track_b_sample(sample, split="calibration") for sample in loaded)
    samples.sort(key=lambda sample: (sample.dataset, sample.sample_id))
    sample_ids = [sample.sample_id for sample in samples]
    job_ids = [record["sample_id"] for record in job["records"]]
    if sample_ids != job_ids:
        raise ValueError("native Calibration job order differs from the frozen manifests")

    rows = [json.loads(line) for line in args.predictions.read_text().splitlines() if line]
    if len(rows) != len(samples):
        raise ValueError(f"native predictions are incomplete: {len(rows)} != {len(samples)}")
    if [row.get("sample_id") for row in rows] != sample_ids:
        raise ValueError("native prediction order differs from the frozen job")
    if any(row.get("model_id") != args.model_id for row in rows):
        raise ValueError("native prediction model identity drifted")
    predictions = {row["sample_id"]: str(row["prediction"]) for row in rows}
    if len(predictions) != len(rows):
        raise ValueError("native prediction file contains duplicate sample IDs")

    report = run_calibration(
        ReplayAdapter(args.model_id, predictions),
        samples,
        output_dir=args.output_dir,
        bertscore_model=resolve(
            "../models/baselines/runtime_dependencies/google-bert--bert-base-uncased"
        ),
        nltk_data_root=resolve("../models/baselines/runtime_dependencies/nltk_data"),
        metadata={
            "track": "C_best_weight_native",
            "native_job": str(args.job.resolve()),
            "native_job_sha256": file_sha256(args.job),
            "native_predictions": str(args.predictions.resolve()),
            "native_predictions_sha256": file_sha256(args.predictions),
            "parameter_updates": 0,
            "sealed_test_used": False,
        },
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
