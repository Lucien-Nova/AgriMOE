#!/usr/bin/env python3
"""Select an RSGPT prompt repair on Calibration without accessing sealed Test data."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from agrimoe.evaluation.formal_vlm import rouge_l_f1, token_f1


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


def source_question(record: dict[str, Any]) -> str:
    parts = record["prompt"]["user"].rsplit("\n\n", 1)
    if len(parts) != 2:
        raise ValueError(f"Cannot recover source question: {record['sample_id']}")
    return parts[0].strip()


def load_rows(path: Path, *, expected_mode: str | None = None) -> dict[str, str]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    predictions = {}
    for row in rows:
        if expected_mode is not None and row.get("prompt_mode", "shared") != expected_mode:
            raise ValueError(f"Prediction mode drifted in {path}")
        predictions[row["sample_id"]] = str(row.get("prediction", "")).strip()
    return predictions


def summarize(
    records: list[dict[str, Any]],
    predictions: dict[str, str],
    references: dict[str, str],
) -> dict[str, Any]:
    samples = []
    for record in records:
        sample_id = record["sample_id"]
        if sample_id not in predictions or sample_id not in references:
            raise ValueError(f"RSGPT prompt-repair sample missing: {sample_id}")
        prediction = predictions[sample_id]
        question = source_question(record)
        normalized_prediction = normalize(prediction)
        samples.append(
            {
                "sample_id": sample_id,
                "empty": not normalized_prediction,
                "exact_echo": normalized_prediction == normalize(question),
                "question_form": prediction.rstrip().endswith("?"),
                "token_f1": token_f1(prediction, references[sample_id]),
                "rouge_l": rouge_l_f1(prediction, references[sample_id]),
                "prediction": prediction,
            }
        )
    count = len(samples)
    return {
        "records": count,
        "empty_rate": sum(row["empty"] for row in samples) / count,
        "exact_echo_rate": sum(row["exact_echo"] for row in samples) / count,
        "question_form_rate": sum(row["question_form"] for row in samples) / count,
        "unique_ratio": len({normalize(row["prediction"]) for row in samples}) / count,
        "token_f1": sum(row["token_f1"] for row in samples) / count,
        "rouge_l": sum(row["rouge_l"] for row in samples) / count,
        "samples": samples,
    }


def main() -> None:
    args = parse_args()
    if file_sha256(args.config.resolve()) != args.config_sha256:
        raise ValueError("RSGPT prompt-repair config SHA-256 mismatch")
    config = json.loads(args.config.read_text())
    source_path = Path(config["source_job"]["path"])
    if file_sha256(source_path) != config["source_job"]["sha256"]:
        raise ValueError("RSGPT source diagnostic job drifted")
    source = json.loads(source_path.read_text())
    if source.get("split") != "calibration" or source.get("sealed_test_forward_count") != 0:
        raise PermissionError("RSGPT prompt-repair analysis accepts only Calibration")
    records = source["records"]

    calibration_report = json.loads(Path(config["calibration_report"]["path"]).read_text())
    if calibration_report.get("sealed_test_forward_count") != 0:
        raise PermissionError("RSGPT Calibration report unexpectedly accessed sealed Test")
    references = {
        row["sample_id"]: row["parsed_reference"]
        for row in calibration_report["metrics"]["per_sample"]
    }
    source_ids = {record["sample_id"] for record in records}
    shared_all = load_rows(
        Path(config["shared_predictions"]["path"]), expected_mode="shared"
    )
    shared = summarize(
        records,
        {sample_id: shared_all[sample_id] for sample_id in source_ids},
        references,
    )
    official_direct = summarize(
        records,
        load_rows(
            Path(config["official_direct_predictions"]["path"]),
            expected_mode="official_direct",
        ),
        references,
    )

    gate = config["selection_gate"]
    candidates = {}
    winner = None
    winning_score = float("-inf")
    for candidate in config["candidates"]:
        result = summarize(
            records,
            load_rows(Path(candidate["predictions"]), expected_mode="official_direct"),
            references,
        )
        checks = {
            "exact_echo_rate": result["exact_echo_rate"]
            <= float(gate["maximum_exact_echo_rate"]),
            "question_form_rate": result["question_form_rate"]
            <= float(gate["maximum_question_form_rate"]),
            "empty_rate": result["empty_rate"] <= float(gate["maximum_empty_rate"]),
            "unique_ratio": result["unique_ratio"] >= float(gate["minimum_unique_ratio"]),
            "token_f1_gain": result["token_f1"] - official_direct["token_f1"]
            >= float(gate["minimum_token_f1_gain_over_official_direct"]),
        }
        result["checks"] = checks
        result["eligible"] = all(checks.values())
        candidates[candidate["candidate_id"]] = result
        if result["eligible"] and result["token_f1"] > winning_score:
            winner = candidate["candidate_id"]
            winning_score = result["token_f1"]

    report = {
        "schema_version": 2,
        "scope": config["scope"],
        "selection_uses_calibration_references": True,
        "sealed_test_forward_count": 0,
        "shared": shared,
        "official_direct": official_direct,
        "candidates": candidates,
        "winner": winner,
        "decision": (
            "PROMPT_REPAIR_SELECTED" if winner else "PROMPT_ONLY_INSUFFICIENT"
        ),
    }
    output_path = Path(config["outputs"]["report"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    compact = {
        "shared": {key: value for key, value in shared.items() if key != "samples"},
        "official_direct": {
            key: value for key, value in official_direct.items() if key != "samples"
        },
        "candidates": {
            candidate_id: {
                key: value for key, value in result.items() if key != "samples"
            }
            for candidate_id, result in candidates.items()
        },
        "winner": winner,
        "decision": report["decision"],
        "output": str(output_path),
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
