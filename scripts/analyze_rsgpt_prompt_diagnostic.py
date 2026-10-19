#!/usr/bin/env python3
"""Compare paired RSGPT prompts without loading any reference answer."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    return parser.parse_args()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text))


def question_text(record: dict[str, Any]) -> str:
    parts = record["prompt"]["user"].rsplit("\n\n", 1)
    if len(parts) != 2:
        raise ValueError(f"RSGPT diagnostic cannot recover question: {record['sample_id']}")
    return parts[0].strip()


def load_predictions(path: Path, *, expected_mode: str) -> dict[str, str]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    predictions = {}
    for row in rows:
        mode = row.get("prompt_mode", "shared")
        if mode != expected_mode:
            raise ValueError(f"RSGPT diagnostic prediction mode drifted: {mode}")
        predictions[row["sample_id"]] = str(row.get("prediction", "")).strip()
    return predictions


def summarize(records: list[dict[str, Any]], predictions: dict[str, str]) -> dict[str, Any]:
    values = []
    for record in records:
        sample_id = record["sample_id"]
        if sample_id not in predictions:
            raise ValueError(f"RSGPT diagnostic prediction missing: {sample_id}")
        prediction = predictions[sample_id]
        normalized_prediction = normalize(prediction)
        normalized_question = normalize(question_text(record))
        values.append(
            {
                "sample_id": sample_id,
                "empty": not normalized_prediction,
                "exact_echo": normalized_prediction == normalized_question,
                "question_form": prediction.rstrip().endswith("?"),
                "prediction": prediction,
            }
        )
    count = len(values)
    return {
        "records": count,
        "empty_rate": sum(row["empty"] for row in values) / count,
        "exact_echo_rate": sum(row["exact_echo"] for row in values) / count,
        "question_form_rate": sum(row["question_form"] for row in values) / count,
        "unique_ratio": len({normalize(row["prediction"]) for row in values}) / count,
        "samples": values,
    }


def main() -> None:
    args = parse_args()
    if file_sha256(args.config.resolve()) != args.config_sha256:
        raise ValueError("RSGPT diagnostic config SHA-256 mismatch")
    config = json.loads(args.config.read_text())
    job_path = Path(config["outputs"]["job"])
    job = json.loads(job_path.read_text())
    if job.get("sealed_test_forward_count") != 0 or job.get("split") != "calibration":
        raise PermissionError("RSGPT diagnostic analyzer accepts only Calibration")
    records = job["records"]
    shared = summarize(
        records,
        load_predictions(
            Path(config["shared_predictions"]["path"]), expected_mode="shared"
        ),
    )
    direct = summarize(
        records,
        load_predictions(
            Path(config["outputs"]["official_direct_predictions"]),
            expected_mode="official_direct",
        ),
    )
    gate = config["selection_gate"]
    checks = {
        "exact_echo_reduction": (
            shared["exact_echo_rate"] - direct["exact_echo_rate"]
            >= float(gate["minimum_exact_echo_rate_reduction"])
        ),
        "question_form_reduction": (
            shared["question_form_rate"] - direct["question_form_rate"]
            >= float(gate["minimum_question_form_rate_reduction"])
        ),
        "empty_rate": direct["empty_rate"] <= float(gate["maximum_empty_rate"]),
        "unique_ratio": direct["unique_ratio"] >= float(gate["minimum_unique_ratio"]),
    }
    report = {
        "schema_version": 1,
        "scope": config["scope"],
        "selection_metrics_use_references": False,
        "shared": shared,
        "official_direct": direct,
        "checks": checks,
        "winner": "P1_official_direct" if all(checks.values()) else None,
        "sealed_test_forward_count": 0,
    }
    output_path = Path(config["outputs"]["report"])
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "shared": {key: value for key, value in shared.items() if key != "samples"},
                "official_direct": {
                    key: value for key, value in direct.items() if key != "samples"
                },
                "checks": checks,
                "winner": report["winner"],
                "output": str(output_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
