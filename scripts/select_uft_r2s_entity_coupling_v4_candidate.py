#!/usr/bin/env python3
"""Select a preregistered V4 entity-coupling candidate against V0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def metrics(result: dict[str, Any]) -> dict[str, float | bool]:
    calibration = result["calibration"]
    diagnostics = calibration["semantic_diagnostics"]
    classification = calibration["entity_classification"]
    per_task = calibration["per_task"]
    plant_mention = float(diagnostics["plant_expected_label_mention_rate"])
    disease_mention = float(diagnostics["disease_expected_label_mention_rate"])
    return {
        "macro_task_token_f1": float(calibration["macro_task_token_f1"]),
        "mean_language_loss": float(calibration["mean_language_loss"]),
        "non_empty_rate": float(calibration["non_empty_rate"]),
        "plant_mention": plant_mention,
        "disease_mention": disease_mention,
        "entity_mention_mean": 0.5 * (plant_mention + disease_mention),
        "identification_token_f1_mean": 0.5
        * (
            float(per_task["plant_identification"]["token_f1"])
            + float(per_task["disease_identification"]["token_f1"])
        ),
        "crop_top1_accuracy": float(classification["crop"]["top1_accuracy"]),
        "disease_top1_accuracy": float(
            classification["disease"]["top1_accuracy"]
        ),
        "finite": bool(result["training"]["finite"]),
    }


def main() -> None:
    args = parse_args()
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("V4 selection protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "FACTOR_SCREENING":
        raise ValueError("only the formal V4 protocol authorizes selection")
    results = {}
    for candidate in protocol["candidates"]:
        path = args.candidate_root / candidate / "result.json"
        result = json.loads(path.read_text())
        if result["status"] != "CANDIDATE_COMPLETE":
            raise ValueError(f"candidate is incomplete: {candidate}")
        if result["candidate"]["candidate"] != candidate:
            raise ValueError(f"candidate identity mismatch: {candidate}")
        if result["protocol_sha256"] != args.protocol_sha256:
            raise ValueError(f"candidate protocol mismatch: {candidate}")
        results[candidate] = metrics(result)
    control_name = "v0_control"
    control = results[control_name]
    thresholds = protocol["selection"]
    comparisons = {}
    eligible = []
    for candidate, observed in results.items():
        if candidate == control_name:
            continue
        checks = {
            "minimum_entity_mention_gain": observed["entity_mention_mean"]
            - control["entity_mention_mean"]
            >= float(thresholds["minimum_entity_mention_gain_vs_v0"]),
            "minimum_identification_f1_gain": observed[
                "identification_token_f1_mean"
            ]
            - control["identification_token_f1_mean"]
            >= float(thresholds["minimum_identification_f1_gain_vs_v0"]),
            "maximum_macro_f1_drop": observed["macro_task_token_f1"]
            >= control["macro_task_token_f1"]
            - float(thresholds["maximum_macro_task_token_f1_drop_vs_v0"]),
            "entity_top1_not_both_lower": not (
                observed["crop_top1_accuracy"] < control["crop_top1_accuracy"]
                and observed["disease_top1_accuracy"]
                < control["disease_top1_accuracy"]
            ),
            "finite": observed["finite"],
            "non_empty": observed["non_empty_rate"]
            >= float(thresholds["minimum_non_empty_rate"]),
        }
        deltas = {
            key: float(observed[key]) - float(control[key])
            for key in (
                "entity_mention_mean",
                "identification_token_f1_mean",
                "macro_task_token_f1",
                "crop_top1_accuracy",
                "disease_top1_accuracy",
            )
        }
        comparisons[candidate] = {
            "metrics": observed,
            "deltas_vs_v0": deltas,
            "checks": checks,
        }
        if all(checks.values()):
            eligible.append(candidate)

    def rank(candidate: str) -> tuple[float, ...]:
        observed = results[candidate]
        entity_top1 = 0.5 * (
            observed["crop_top1_accuracy"] + observed["disease_top1_accuracy"]
        )
        return (
            -observed["entity_mention_mean"],
            -observed["identification_token_f1_mean"],
            -observed["macro_task_token_f1"],
            -entity_top1,
            observed["mean_language_loss"],
        )

    winner = min(eligible, key=rank) if eligible else None
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S V4 explicit entity-coupling factor selection",
        "status": "FACTOR_SCREENING_PASSED" if winner else "FACTOR_SCREENING_FAILED",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "control": control_name,
        "winner": winner,
        "eligible_candidates": eligible,
        "results": results,
        "comparisons": comparisons,
        "policy": {
            "formal_test_or_holdout_forwards": 0,
            "multi_seed_authorized": False,
            "winner_authorized_for_single_seed_full_training": winner is not None,
        },
    }
    if not np.isfinite(
        [
            float(value)
            for candidate_metrics in results.values()
            for value in candidate_metrics.values()
            if not isinstance(value, bool)
        ]
    ).all():
        raise ValueError("V4 selection contains non-finite metrics")
    atomic_write_json(args.output, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
