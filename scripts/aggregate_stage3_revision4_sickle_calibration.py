#!/usr/bin/env python3
"""Freeze one R4 SICKLE spectral expert from Calibration-only interventions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from agrimoe.data.stage4_cache import sha256_file

REGISTERED_SEEDS = (20260861, 20260862, 20260863)
TASKS = ("crop", "transplant")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-lock", type=Path, required=True)
    parser.add_argument("--protocol-lock-sha256", required=True)
    parser.add_argument("--b0-summary", type=Path, required=True)
    parser.add_argument("--r4-summary", type=Path, nargs=3, required=True)
    parser.add_argument("--permutation-amendment", type=Path)
    parser.add_argument("--permutation-amendment-sha256")
    parser.add_argument("--source-v1-failure", type=Path)
    parser.add_argument("--source-v1-failure-sha256")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _cell(
    summary: dict[str, Any], intervention: str, task: str, view: str
) -> dict[str, Any]:
    return summary["evaluations"][intervention][task][view]


def expert_evidence(summary: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Compute paired route shift and zero-route specificity for every expert."""

    evidence: dict[int, dict[str, Any]] = {}
    for expert in range(4):
        task_evidence = {}
        for task in TASKS:
            baseline_rgb = _cell(summary, "baseline", task, "rgb")
            baseline_msi = _cell(summary, "baseline", task, "msi")
            zero_rgb = _cell(summary, f"zero_expert_{expert}", task, "rgb")
            zero_msi = _cell(summary, f"zero_expert_{expert}", task, "msi")
            load_shift = (
                baseline_msi["routing"]["expert_load"][expert]
                - baseline_rgb["routing"]["expert_load"][expert]
            )
            msi_effect = (
                zero_msi["mean_language_loss"] - baseline_msi["mean_language_loss"]
            )
            rgb_effect = (
                zero_rgb["mean_language_loss"] - baseline_rgb["mean_language_loss"]
            )
            task_evidence[task] = {
                "load_shift_msi_minus_rgb": load_shift,
                "zero_route_msi_effect": msi_effect,
                "zero_route_rgb_effect": rgb_effect,
                "zero_route_specificity": msi_effect - rgb_effect,
            }
        evidence[expert] = {
            "tasks": task_evidence,
            "mean_load_shift_msi_minus_rgb": mean(
                record["load_shift_msi_minus_rgb"]
                for record in task_evidence.values()
            ),
            "mean_zero_route_specificity": mean(
                record["zero_route_specificity"] for record in task_evidence.values()
            ),
        }
    return evidence


def choose_expert(
    aggregate_evidence: dict[int, dict[str, Any]], minimum_effect: float
) -> tuple[int, int, list[int]]:
    """Apply the preregistered eligibility, candidate, and comparison rules."""

    eligible = [
        expert
        for expert, record in aggregate_evidence.items()
        if record["mean_load_shift_msi_minus_rgb"] > 0
        and record["mean_zero_route_specificity"] >= minimum_effect
    ]
    ranking_pool = eligible or list(aggregate_evidence)
    candidate = max(
        ranking_pool,
        key=lambda expert: aggregate_evidence[expert]["mean_zero_route_specificity"],
    )
    comparison = min(
        (expert for expert in aggregate_evidence if expert != candidate),
        key=lambda expert: aggregate_evidence[expert]["mean_zero_route_specificity"],
    )
    return candidate, comparison, eligible


def calibration_gate(
    summaries: list[dict[str, Any]], minimum_effect: float, minimum_agreement: int
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], dict[int, int]]:
    """Aggregate three frozen Seeds and determine whether official Val may open."""

    per_seed = {int(summary["seed"]): expert_evidence(summary) for summary in summaries}
    aggregate = {}
    for expert in range(4):
        aggregate[expert] = {
            "mean_load_shift_msi_minus_rgb": mean(
                per_seed[seed][expert]["mean_load_shift_msi_minus_rgb"]
                for seed in REGISTERED_SEEDS
            ),
            "mean_zero_route_specificity": mean(
                per_seed[seed][expert]["mean_zero_route_specificity"]
                for seed in REGISTERED_SEEDS
            ),
            "tasks": {
                task: {
                    field: mean(
                        per_seed[seed][expert]["tasks"][task][field]
                        for seed in REGISTERED_SEEDS
                    )
                    for field in (
                        "load_shift_msi_minus_rgb",
                        "zero_route_msi_effect",
                        "zero_route_rgb_effect",
                        "zero_route_specificity",
                    )
                }
                for task in TASKS
            },
        }
    candidate, comparison, eligible = choose_expert(aggregate, minimum_effect)
    seed_candidates = {}
    for seed in REGISTERED_SEEDS:
        seed_candidate, _, _ = choose_expert(per_seed[seed], minimum_effect)
        seed_candidates[seed] = seed_candidate
    agreement = sum(expert == candidate for expert in seed_candidates.values())
    checks = {
        "candidate_is_eligible": candidate in eligible,
        "candidate_has_positive_load_shift": aggregate[candidate][
            "mean_load_shift_msi_minus_rgb"
        ]
        > 0,
        "candidate_has_positive_specificity": aggregate[candidate][
            "mean_zero_route_specificity"
        ]
        >= minimum_effect,
        "candidate_identity_agrees_at_least_two_seeds": agreement >= minimum_agreement,
        "candidate_and_comparison_are_distinct": candidate != comparison,
    }
    result = {
        "candidate_expert": candidate,
        "comparison_expert": comparison,
        "eligible_experts": eligible,
        "seed_candidates": {str(seed): expert for seed, expert in seed_candidates.items()},
        "candidate_seed_agreement": agreement,
        "checks": checks,
        "passed": all(checks.values()),
    }
    return result, aggregate, seed_candidates


def permutation_invariant_calibration_gate(
    summaries: list[dict[str, Any]], minimum_effect: float, minimum_eligible_seeds: int
) -> tuple[dict[str, Any], dict[int, dict[int, dict[str, Any]]]]:
    """Freeze a functional expert per Seed without comparing arbitrary numeric labels."""

    per_seed = {int(summary["seed"]): expert_evidence(summary) for summary in summaries}
    experts_by_seed = {}
    for seed in REGISTERED_SEEDS:
        candidate, comparison, eligible = choose_expert(per_seed[seed], minimum_effect)
        experts_by_seed[str(seed)] = {
            "candidate_expert": candidate,
            "comparison_expert": comparison,
            "eligible_experts": eligible,
            "candidate_is_calibration_eligible": candidate in eligible,
            "candidate_mean_load_shift_msi_minus_rgb": per_seed[seed][candidate][
                "mean_load_shift_msi_minus_rgb"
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
        "at_least_two_seeds_have_eligible_functional_candidate": eligible_seed_count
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
    result = {
        "experts_by_seed": experts_by_seed,
        "eligible_seed_count": eligible_seed_count,
        "selected_candidate_mean_specificity": selected_mean_specificity,
        "checks": checks,
        "passed": all(checks.values()),
    }
    return result, per_seed


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite SICKLE candidate freeze: {args.output}")
    if sha256_file(args.protocol_lock) != args.protocol_lock_sha256:
        raise ValueError("SICKLE protocol lock SHA-256 mismatch")
    protocol_lock = json.loads(args.protocol_lock.read_text())
    protocol = protocol_lock["protocol"]
    minimum_effect = float(protocol["calibration_gate"]["minimum_positive_effect"])
    minimum_agreement = int(
        protocol["calibration_gate"]["minimum_identity_seed_agreement"]
    )
    amendment_args = (
        args.permutation_amendment,
        args.permutation_amendment_sha256,
        args.source_v1_failure,
        args.source_v1_failure_sha256,
    )
    if any(value is not None for value in amendment_args) and not all(
        value is not None for value in amendment_args
    ):
        raise ValueError("permutation amendment requires all amendment and V1 failure arguments")
    amendment = None
    if args.permutation_amendment is not None:
        if sha256_file(args.permutation_amendment) != args.permutation_amendment_sha256:
            raise ValueError("permutation amendment SHA-256 mismatch")
        if sha256_file(args.source_v1_failure) != args.source_v1_failure_sha256:
            raise ValueError("source V1 Calibration failure SHA-256 mismatch")
        amendment = json.loads(args.permutation_amendment.read_text())
        if (
            amendment.get("source_protocol_lock_sha256") != args.protocol_lock_sha256
            or amendment.get("source_calibration_failure_sha256")
            != args.source_v1_failure_sha256
            or amendment.get("official_val_forward_count_at_amendment") != 0
        ):
            raise ValueError("permutation amendment provenance is inconsistent")

    b0 = json.loads(args.b0_summary.read_text())
    r4 = [json.loads(path.read_text()) for path in args.r4_summary]
    r4.sort(key=lambda summary: int(summary["seed"]))
    expected_seeds = [int(summary["seed"]) for summary in r4]
    if expected_seeds != list(REGISTERED_SEEDS):
        raise ValueError(f"unexpected R4 Calibration Seeds: {expected_seeds}")
    all_summaries = [b0, *r4]
    if any(summary.get("phase") != "calibration" for summary in all_summaries):
        raise ValueError("SICKLE candidate freeze accepts only Calibration summaries")
    if any(summary.get("smoke") is not False for summary in all_summaries):
        raise ValueError("smoke results cannot freeze a SICKLE expert")
    if b0.get("model_role") != "B0" or any(
        summary.get("model_role") != "R4" for summary in r4
    ):
        raise ValueError("SICKLE Calibration model roles are incomplete")

    aggregate_evidence = None
    per_seed_evidence = None
    if amendment is None:
        gate, aggregate_evidence, _ = calibration_gate(
            r4, minimum_effect, minimum_agreement
        )
    else:
        gate, per_seed_evidence = permutation_invariant_calibration_gate(
            r4,
            minimum_effect,
            int(amendment["changed_rule"]["minimum_eligible_seed_count"]),
        )
    engineering_checks = {
        "all_model_runs_passed": all(summary.get("passed") is True for summary in all_summaries),
        "all_protocol_locks_match": all(
            summary.get("protocol_lock_sha256") == args.protocol_lock_sha256
            for summary in all_summaries
        ),
        "b0_present_once": b0.get("model_role") == "B0",
        "three_registered_r4_seeds_present": expected_seeds == list(REGISTERED_SEEDS),
        "no_model_training": all(
            summary["engineering_checks"].get("no_training_performed") is True
            for summary in all_summaries
        ),
    }
    checkpoint_freeze = {
        str(summary["seed"]): {
            "path": summary["candidate_checkpoint"]["path"],
            "sha256": summary["candidate_checkpoint"]["sha256"],
        }
        for summary in r4
    }
    output: dict[str, Any] = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 SICKLE Calibration expert freeze",
        "protocol_lock_sha256": args.protocol_lock_sha256,
        "minimum_positive_effect": minimum_effect,
        "minimum_identity_seed_agreement": minimum_agreement,
        "b0_evidence": expert_evidence(b0),
        "r4_aggregate_evidence": aggregate_evidence,
        "r4_per_seed_evidence": per_seed_evidence,
        "candidate_checkpoints": checkpoint_freeze,
        "engineering_checks": engineering_checks,
        "calibration_checks": gate["checks"],
        "calibration_passed": gate["passed"] and all(engineering_checks.values()),
        "official_val_forward_authorized": gate["passed"]
        and all(engineering_checks.values()),
        "official_val_forward_count_at_freeze": 0,
    }
    if amendment is None:
        output.update(
            {
                "candidate_expert": gate["candidate_expert"],
                "comparison_expert": gate["comparison_expert"],
                "eligible_experts": gate["eligible_experts"],
                "seed_candidates": gate["seed_candidates"],
                "candidate_seed_agreement": gate["candidate_seed_agreement"],
            }
        )
    else:
        output.update(
            {
                "amendment": {
                    "path": str(args.permutation_amendment.resolve()),
                    "sha256": args.permutation_amendment_sha256,
                    "document": amendment,
                },
                "source_v1_failure": {
                    "path": str(args.source_v1_failure.resolve()),
                    "sha256": args.source_v1_failure_sha256,
                },
                "experts_by_seed": gate["experts_by_seed"],
                "eligible_seed_count": gate["eligible_seed_count"],
                "selected_candidate_mean_specificity": gate[
                    "selected_candidate_mean_specificity"
                ],
                "permutation_invariant": True,
            }
        )
    output["decision"] = (
        "SICKLE_CALIBRATION_PASS"
        if output["official_val_forward_authorized"]
        else "SICKLE_CALIBRATION_FAIL"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"decision": output["decision"], **gate}, indent=2))


if __name__ == "__main__":
    main()
