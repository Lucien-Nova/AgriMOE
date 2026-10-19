#!/usr/bin/env python3
"""Apply the frozen UFT-R2-S C0-C3 visual-causal selection rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

CANDIDATE_ORDER = ("C0", "C1", "C2", "C3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def condition_passes(
    condition: dict[str, Any],
    *,
    minimum_loss_increase: float,
    minimum_token_f1_drop: float,
) -> bool:
    delta = condition["delta_vs_matched"]
    return bool(
        delta["language_loss_increase"] >= minimum_loss_increase
        or delta["token_f1_drop"] >= minimum_token_f1_drop
    )


def candidate_summary(
    report: dict[str, Any], thresholds: dict[str, Any]
) -> dict[str, Any]:
    conditions = report["evaluation"]["conditions"]
    matched = conditions["matched"]
    shuffled_pass = condition_passes(
        conditions["same_task_shuffled"],
        minimum_loss_increase=float(thresholds["minimum_wrong_image_loss_increase"]),
        minimum_token_f1_drop=float(thresholds["minimum_wrong_image_token_f1_drop"]),
    )
    question_pass = condition_passes(
        conditions["question_only"],
        minimum_loss_increase=float(thresholds["minimum_question_only_loss_increase"]),
        minimum_token_f1_drop=float(thresholds["minimum_question_only_token_f1_drop"]),
    )
    matched_pass = matched["token_f1"] >= float(
        thresholds["minimum_matched_token_f1"]
    )
    return {
        "candidate": report["candidate"],
        "matched_token_f1": matched["token_f1"],
        "matched_mean_language_loss": matched["mean_language_loss"],
        "matched_rouge_l": matched["rouge_l"],
        "same_task_shuffled": conditions["same_task_shuffled"]["delta_vs_matched"],
        "blank": conditions["blank"]["delta_vs_matched"],
        "question_only": conditions["question_only"]["delta_vs_matched"],
        "matched_gate": matched_pass,
        "same_task_shuffled_gate": shuffled_pass,
        "question_only_gate": question_pass,
        "visual_causal_gate": matched_pass and shuffled_pass and question_pass,
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite R2-S analysis: {args.output}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("R2-S analysis protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "CALIBRATION_CANDIDATE_SELECTION_ONLY":
        raise ValueError("protocol does not authorize R2-S candidate selection")
    reports = []
    sample_order_sha = None
    for candidate in CANDIDATE_ORDER:
        path = args.candidate_root / candidate.lower() / "result.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing R2-S candidate result: {path}")
        report = json.loads(path.read_text())
        expected_flags = protocol["candidates"][candidate]
        checks = {
            "candidate": report.get("candidate") == candidate,
            "seed": report.get("seed") == protocol["seed"],
            "protocol": report.get("protocol_sha256") == args.protocol_sha256,
            "cache": report.get("cache_sha256")
            == protocol["inputs"]["shared_cache"]["sha256"],
            "candidate_flags": report["model"]["candidate"] == expected_flags,
            "calibration_not_training": report["policy"]["calibration_used_for_training"]
            is False,
            "formal_test_or_holdout_forwards": report["policy"][
                "formal_test_or_holdout_forwards"
            ]
            == 0,
            "moe_bypassed": report["policy"]["moe_sparse_residuals_bypassed"] is True,
            "dofa_frozen": report["policy"]["dofa_parameter_updates"] == 0,
            "finite_training": report["training"]["finite"] is True,
        }
        if not all(checks.values()):
            failed = [name for name, passed in checks.items() if not passed]
            raise ValueError(f"R2-S candidate {candidate} failed audit: {failed}")
        current_order = report["training"]["sample_order_sha256"]
        sample_order_sha = sample_order_sha or current_order
        if current_order != sample_order_sha:
            raise ValueError("R2-S candidates used different training sample orders")
        reports.append((path, report, checks))

    summaries = [
        candidate_summary(report, protocol["selection"])
        for _, report, _ in reports
    ]
    passed = [summary for summary in summaries if summary["visual_causal_gate"]]
    order_index = {candidate: index for index, candidate in enumerate(CANDIDATE_ORDER)}
    passed.sort(
        key=lambda summary: (
            -summary["matched_token_f1"],
            summary["matched_mean_language_loss"],
            -summary["matched_rouge_l"],
            order_index[summary["candidate"]],
        )
    )
    winner = passed[0]["candidate"] if passed else None
    analysis = {
        "format_version": 1,
        "scope": "UFT-R2-S C0-C3 factor-screen selection",
        "status": "CANDIDATE_SELECTED" if winner else "NO_CANDIDATE_PASSED",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "sample_order_sha256": sample_order_sha,
        "candidates": summaries,
        "winner": winner,
        "next_step": (
            "Freeze a new full R2-S protocol for the winner; do not access Test/Holdout."
            if winner
            else "Revise R2-S on Train/Calibration only; do not access Test/Holdout."
        ),
        "candidate_files": [
            {
                "candidate": report["candidate"],
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
            }
            for path, report, _ in reports
        ],
        "formal_test_or_holdout_forwards": 0,
    }
    atomic_write_json(args.output, analysis)
    print(json.dumps(analysis, indent=2), flush=True)


if __name__ == "__main__":
    main()
