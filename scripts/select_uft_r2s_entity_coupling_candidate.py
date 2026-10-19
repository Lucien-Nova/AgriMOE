#!/usr/bin/env python3
"""Select the preregistered V3 entity-coupling candidate against E0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def compact_metrics(result: dict[str, Any]) -> dict[str, Any]:
    calibration = result["calibration"]
    semantics = calibration["semantic_diagnostics"]
    classification = calibration["entity_classification"]
    plant_mention = float(semantics["plant_expected_label_mention_rate"])
    disease_mention = float(semantics["disease_expected_label_mention_rate"])
    return {
        "macro_task_token_f1": float(calibration["macro_task_token_f1"]),
        "mean_language_loss": float(calibration["mean_language_loss"]),
        "non_empty_rate": float(calibration["non_empty_rate"]),
        "plant_label_mention_rate": plant_mention,
        "disease_label_mention_rate": disease_mention,
        "entity_mention_mean": 0.5 * (plant_mention + disease_mention),
        "crop_top1_accuracy": float(classification["crop"]["top1_accuracy"]),
        "crop_top5_accuracy": float(classification["crop"]["top5_accuracy"]),
        "disease_top1_accuracy": float(
            classification["disease"]["top1_accuracy"]
        ),
        "disease_top5_accuracy": float(
            classification["disease"]["top5_accuracy"]
        ),
        "training_finite": bool(result["training"]["finite"]),
    }


def main() -> None:
    args = parse_args()
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("V3 factor-selection protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "FACTOR_SCREENING":
        raise ValueError("protocol does not authorize factor selection")
    expected = list(protocol["candidates"])
    results = {}
    for candidate in expected:
        path = args.candidate_root / candidate / "result.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing V3 candidate result: {path}")
        result = json.loads(path.read_text())
        if result.get("status") != "CANDIDATE_COMPLETE":
            raise ValueError(f"incomplete V3 candidate: {candidate}")
        if result.get("candidate", {}).get("candidate") != candidate:
            raise ValueError(f"candidate identity mismatch: {candidate}")
        if result.get("protocol_sha256") != args.protocol_sha256:
            raise ValueError(f"candidate protocol mismatch: {candidate}")
        results[candidate] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "checkpoint": result["checkpoint"],
            "metrics": compact_metrics(result),
        }

    control = results["e0_continued_control"]["metrics"]
    thresholds = protocol["selection"]
    eligible = []
    for candidate in expected:
        metrics = results[candidate]["metrics"]
        checks = {
            "minimum_entity_mention_gain": metrics["entity_mention_mean"]
            - control["entity_mention_mean"]
            >= float(thresholds["minimum_entity_mention_gain_vs_e0"]),
            "maximum_macro_f1_drop": control["macro_task_token_f1"]
            - metrics["macro_task_token_f1"]
            <= float(thresholds["maximum_macro_task_token_f1_drop_vs_e0"]),
            "entity_top1_not_both_lower": not (
                metrics["crop_top1_accuracy"] < control["crop_top1_accuracy"]
                and metrics["disease_top1_accuracy"]
                < control["disease_top1_accuracy"]
            ),
            "finite": metrics["training_finite"],
            "non_empty": metrics["non_empty_rate"]
            >= float(thresholds["minimum_non_empty_rate"]),
        }
        results[candidate]["delta_vs_e0"] = {
            "entity_mention_mean": metrics["entity_mention_mean"]
            - control["entity_mention_mean"],
            "macro_task_token_f1": metrics["macro_task_token_f1"]
            - control["macro_task_token_f1"],
            "crop_top1_accuracy": metrics["crop_top1_accuracy"]
            - control["crop_top1_accuracy"],
            "disease_top1_accuracy": metrics["disease_top1_accuracy"]
            - control["disease_top1_accuracy"],
        }
        results[candidate]["checks"] = checks
        if candidate != "e0_continued_control" and all(checks.values()):
            eligible.append(candidate)

    def rank(candidate: str) -> tuple[float, float, float, float, str]:
        metrics = results[candidate]["metrics"]
        entity_top1 = 0.5 * (
            metrics["crop_top1_accuracy"] + metrics["disease_top1_accuracy"]
        )
        return (
            -metrics["entity_mention_mean"],
            -metrics["macro_task_token_f1"],
            -entity_top1,
            metrics["mean_language_loss"],
            candidate,
        )

    eligible.sort(key=rank)
    winner = eligible[0] if eligible else None
    decision = {
        "format_version": 1,
        "scope": "UFT-R2-S V3 entity-coupling factor selection",
        "status": "FACTOR_WINNER_SELECTED" if winner else "FACTOR_SCREENING_FAILED",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "control": "e0_continued_control",
        "winner": winner,
        "eligible_candidates": eligible,
        "results": results,
        "policy": {
            "formal_test_or_holdout_forwards": 0,
            "multi_seed_authorized": False,
            "winner_authorized_for_single_seed_full_training": winner is not None,
        },
    }
    atomic_write_json(args.output, decision)
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
