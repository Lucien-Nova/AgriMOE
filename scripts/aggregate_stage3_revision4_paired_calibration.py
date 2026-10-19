#!/usr/bin/env python3
"""Freeze one functional spectral expert per R4 Seed from Calibration only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from agrimoe.data.stage4_cache import sha256_file

REGISTERED_SEEDS = (20260861, 20260862, 20260863)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-lock", type=Path, required=True)
    parser.add_argument("--protocol-lock-sha256", required=True)
    parser.add_argument("--b0-summary", type=Path, required=True)
    parser.add_argument("--r4-summary", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def cell(
    summary: dict[str, Any], intervention: str, task: str, view: str
) -> dict[str, Any]:
    return summary["evaluations"][intervention][task][view]


def expert_evidence(
    summary: dict[str, Any], tasks: tuple[str, ...], spectral_view: str
) -> dict[int, dict[str, Any]]:
    """Compute route shift and zero-route spectral specificity per expert."""

    evidence = {}
    for expert in range(4):
        task_evidence = {}
        for task in tasks:
            baseline_rgb = cell(summary, "baseline", task, "rgb")
            baseline_spectral = cell(summary, "baseline", task, spectral_view)
            zero_rgb = cell(summary, f"zero_expert_{expert}", task, "rgb")
            zero_spectral = cell(
                summary, f"zero_expert_{expert}", task, spectral_view
            )
            load_shift = (
                baseline_spectral["routing"]["expert_load"][expert]
                - baseline_rgb["routing"]["expert_load"][expert]
            )
            spectral_effect = (
                zero_spectral["mean_language_loss"]
                - baseline_spectral["mean_language_loss"]
            )
            rgb_effect = (
                zero_rgb["mean_language_loss"] - baseline_rgb["mean_language_loss"]
            )
            task_evidence[task] = {
                "load_shift_spectral_minus_rgb": load_shift,
                "zero_route_spectral_effect": spectral_effect,
                "zero_route_rgb_effect": rgb_effect,
                "zero_route_specificity": spectral_effect - rgb_effect,
            }
        evidence[expert] = {
            "tasks": task_evidence,
            "mean_load_shift_spectral_minus_rgb": mean(
                record["load_shift_spectral_minus_rgb"]
                for record in task_evidence.values()
            ),
            "mean_zero_route_specificity": mean(
                record["zero_route_specificity"]
                for record in task_evidence.values()
            ),
        }
    return evidence


def choose_expert(
    evidence: dict[int, dict[str, Any]], minimum_effect: float
) -> tuple[int, int, list[int]]:
    """Choose a candidate by the frozen positive-shift and specificity rule."""

    eligible = [
        expert
        for expert, record in evidence.items()
        if record["mean_load_shift_spectral_minus_rgb"] > 0
        and record["mean_zero_route_specificity"] >= minimum_effect
    ]
    ranking_pool = eligible or list(evidence)
    candidate = max(
        ranking_pool,
        key=lambda expert: evidence[expert]["mean_zero_route_specificity"],
    )
    comparison = min(
        (expert for expert in evidence if expert != candidate),
        key=lambda expert: evidence[expert]["mean_zero_route_specificity"],
    )
    return candidate, comparison, eligible


def permutation_invariant_gate(
    summaries: list[dict[str, Any]],
    tasks: tuple[str, ...],
    spectral_view: str,
    minimum_effect: float,
    minimum_eligible_seeds: int,
) -> tuple[dict[str, Any], dict[int, dict[int, dict[str, Any]]]]:
    """Freeze functional experts without comparing arbitrary numeric Seed labels."""

    per_seed = {
        int(summary["seed"]): expert_evidence(summary, tasks, spectral_view)
        for summary in summaries
    }
    experts_by_seed = {}
    for seed in REGISTERED_SEEDS:
        candidate, comparison, eligible = choose_expert(
            per_seed[seed], minimum_effect
        )
        experts_by_seed[str(seed)] = {
            "candidate_expert": candidate,
            "comparison_expert": comparison,
            "eligible_experts": eligible,
            "candidate_is_calibration_eligible": candidate in eligible,
            "candidate_mean_load_shift_spectral_minus_rgb": per_seed[seed][candidate][
                "mean_load_shift_spectral_minus_rgb"
            ],
            "candidate_mean_zero_route_specificity": per_seed[seed][candidate][
                "mean_zero_route_specificity"
            ],
        }
    eligible_seed_count = sum(
        record["candidate_is_calibration_eligible"]
        for record in experts_by_seed.values()
    )
    selected_mean_specificity = mean(
        record["candidate_mean_zero_route_specificity"]
        for record in experts_by_seed.values()
    )
    checks = {
        "minimum_seeds_have_eligible_functional_candidate": eligible_seed_count
        >= minimum_eligible_seeds,
        "selected_candidate_mean_specificity_positive": selected_mean_specificity
        >= minimum_effect,
        "every_candidate_and_comparison_are_distinct": all(
            record["candidate_expert"] != record["comparison_expert"]
            for record in experts_by_seed.values()
        ),
        "ineligible_seed_not_relabelled_as_eligible": all(
            record["candidate_is_calibration_eligible"]
            == bool(record["eligible_experts"])
            for record in experts_by_seed.values()
        ),
    }
    return (
        {
            "experts_by_seed": experts_by_seed,
            "eligible_seed_count": eligible_seed_count,
            "selected_candidate_mean_specificity": selected_mean_specificity,
            "checks": checks,
            "passed": all(checks.values()),
        },
        per_seed,
    )


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite candidate freeze: {args.output}")
    if sha256_file(args.protocol_lock) != args.protocol_lock_sha256:
        raise ValueError("protocol lock SHA-256 mismatch")
    protocol_lock = json.loads(args.protocol_lock.read_text())
    protocol = protocol_lock["protocol"]
    tasks = tuple(protocol["tasks"]["calibration"])
    spectral_view = str(protocol["spectral_view"])
    gate_config = protocol["calibration_gate"]
    minimum_effect = float(gate_config["minimum_positive_effect"])

    b0 = json.loads(args.b0_summary.read_text())
    r4 = [json.loads(path.read_text()) for path in args.r4_summary]
    r4.sort(key=lambda summary: int(summary["seed"]))
    seeds = [int(summary["seed"]) for summary in r4]
    all_summaries = [b0, *r4]
    if seeds != list(REGISTERED_SEEDS):
        raise ValueError(f"unexpected Calibration Seeds: {seeds}")
    if any(summary.get("phase") != "calibration" for summary in all_summaries):
        raise ValueError("candidate freeze accepts only Calibration summaries")
    if any(summary.get("smoke") is not False for summary in all_summaries):
        raise ValueError("smoke results cannot freeze a spectral expert")
    if b0.get("model_role") != "B0" or any(
        summary.get("model_role") != "R4" for summary in r4
    ):
        raise ValueError("Calibration model roles are incomplete")
    if any(summary.get("dataset_id") != protocol["dataset_id"] for summary in all_summaries):
        raise ValueError("Calibration summaries reference another dataset")

    gate, per_seed = permutation_invariant_gate(
        r4,
        tasks,
        spectral_view,
        minimum_effect,
        int(gate_config["minimum_eligible_seed_count"]),
    )
    engineering_checks = {
        "all_model_runs_passed": all(
            summary.get("passed") is True for summary in all_summaries
        ),
        "all_protocol_locks_match": all(
            summary.get("protocol_lock_sha256") == args.protocol_lock_sha256
            for summary in all_summaries
        ),
        "b0_present_once": b0.get("model_role") == "B0",
        "three_registered_r4_seeds_present": seeds == list(REGISTERED_SEEDS),
        "no_model_training": all(
            summary["engineering_checks"].get("no_training_performed") is True
            for summary in all_summaries
        ),
    }
    output = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 paired spectral Calibration expert freeze",
        "dataset_id": protocol["dataset_id"],
        "spectral_view": spectral_view,
        "tasks": list(tasks),
        "protocol_lock_sha256": args.protocol_lock_sha256,
        "minimum_positive_effect": minimum_effect,
        "candidate_checkpoints": {
            str(summary["seed"]): {
                "path": summary["candidate_checkpoint"]["path"],
                "sha256": summary["candidate_checkpoint"]["sha256"],
            }
            for summary in r4
        },
        "b0_evidence": expert_evidence(b0, tasks, spectral_view),
        "r4_per_seed_evidence": per_seed,
        "experts_by_seed": gate["experts_by_seed"],
        "eligible_seed_count": gate["eligible_seed_count"],
        "selected_candidate_mean_specificity": gate[
            "selected_candidate_mean_specificity"
        ],
        "permutation_invariant": True,
        "engineering_checks": engineering_checks,
        "calibration_checks": gate["checks"],
        "calibration_passed": gate["passed"] and all(engineering_checks.values()),
        "formal_forward_authorized": gate["passed"]
        and all(engineering_checks.values()),
        "formal_forward_count_at_freeze": 0,
    }
    output["decision"] = (
        f"{protocol['dataset_id']}_CALIBRATION_PASS"
        if output["formal_forward_authorized"]
        else f"{protocol['dataset_id']}_CALIBRATION_FAIL"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        json.dumps(
            {
                "decision": output["decision"],
                "eligible_seed_count": gate["eligible_seed_count"],
                "experts_by_seed": gate["experts_by_seed"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
