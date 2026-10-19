#!/usr/bin/env python3
"""Aggregate one independent frozen R4 paired spectral Formal diagnostic."""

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
    parser.add_argument("--candidate-freeze", type=Path, required=True)
    parser.add_argument("--candidate-freeze-sha256", required=True)
    parser.add_argument("--b0-summary", type=Path, required=True)
    parser.add_argument("--r4-summary", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def cell(
    summary: dict[str, Any], intervention: str, task: str, view: str
) -> dict[str, Any]:
    return summary["evaluations"][intervention][task][view]


def macro_loss(
    summary: dict[str, Any], intervention: str, view: str, tasks: tuple[str, ...]
) -> float:
    return mean(
        cell(summary, intervention, task, view)["mean_language_loss"]
        for task in tasks
    )


def intervention_effect(
    summary: dict[str, Any], intervention: str, task: str, view: str
) -> float:
    return (
        cell(summary, intervention, task, view)["mean_language_loss"]
        - cell(summary, "baseline", task, view)["mean_language_loss"]
    )


def formal_gate(
    b0: dict[str, Any],
    r4: list[dict[str, Any]],
    experts_by_seed: dict[str, dict[str, Any]],
    protocol: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Apply the same causal requirements independently to one spectral dataset."""

    gate = protocol["formal_gate"]
    tasks = tuple(protocol["tasks"]["formal"])
    spectral_view = str(protocol["spectral_view"])
    minimum = float(gate["minimum_positive_effect"])

    def expert_pair(summary: dict[str, Any]) -> tuple[int, int]:
        record = experts_by_seed[str(summary["seed"])]
        return int(record["candidate_expert"]), int(record["comparison_expert"])

    b0_spectral_loss = macro_loss(b0, "baseline", spectral_view, tasks)
    r4_spectral_losses = [
        macro_loss(summary, "baseline", spectral_view, tasks) for summary in r4
    ]
    loss_ratio = mean(r4_spectral_losses) / b0_spectral_loss
    candidate_task_effects = {
        task: mean(
            intervention_effect(
                summary,
                f"zero_expert_{expert_pair(summary)[0]}",
                task,
                spectral_view,
            )
            for summary in r4
        )
        for task in tasks
    }
    candidate_task_specificity = {
        task: mean(
            intervention_effect(
                summary,
                f"zero_expert_{expert_pair(summary)[0]}",
                task,
                spectral_view,
            )
            - intervention_effect(
                summary,
                f"zero_expert_{expert_pair(summary)[0]}",
                task,
                "rgb",
            )
            for summary in r4
        )
        for task in tasks
    }
    candidate_seed_specificity = {
        int(summary["seed"]): mean(
            intervention_effect(
                summary,
                f"zero_expert_{expert_pair(summary)[0]}",
                task,
                spectral_view,
            )
            - intervention_effect(
                summary,
                f"zero_expert_{expert_pair(summary)[0]}",
                task,
                "rgb",
            )
            for task in tasks
        )
        for summary in r4
    }
    comparison_specificity = mean(
        intervention_effect(
            summary,
            f"zero_expert_{expert_pair(summary)[1]}",
            task,
            spectral_view,
        )
        - intervention_effect(
            summary,
            f"zero_expert_{expert_pair(summary)[1]}",
            task,
            "rgb",
        )
        for summary in r4
        for task in tasks
    )
    candidate_specificity = mean(candidate_task_specificity.values())
    random_spectral_effect = mean(
        macro_loss(summary, "random_routing", spectral_view, tasks)
        - macro_loss(summary, "baseline", spectral_view, tasks)
        for summary in r4
    )
    swap_spectral_effect = mean(
        macro_loss(summary, "swap_candidate_comparison", spectral_view, tasks)
        - macro_loss(summary, "baseline", spectral_view, tasks)
        for summary in r4
    )
    minimum_entropy = min(
        cell(summary, "baseline", task, view)["routing"]["normalized_entropy"]
        for summary in r4
        for task in tasks
        for view in ("rgb", spectral_view)
    )
    positive_seed_count = sum(
        value >= minimum for value in candidate_seed_specificity.values()
    )
    checks = {
        "r4_spectral_loss_noninferior_to_b0": loss_ratio
        <= float(gate["maximum_r4_to_b0_spectral_loss_ratio"]),
        "candidate_zero_damages_each_spectral_task": all(
            value >= minimum for value in candidate_task_effects.values()
        ),
        "candidate_specificity_positive_each_task": all(
            value >= minimum for value in candidate_task_specificity.values()
        ),
        "candidate_specificity_positive_minimum_seeds": positive_seed_count
        >= int(gate["minimum_positive_specificity_seed_count"]),
        "candidate_more_specific_than_comparison": candidate_specificity
        > comparison_specificity,
        "random_or_swap_damages_spectral": max(
            random_spectral_effect, swap_spectral_effect
        )
        >= minimum,
        "experts_do_not_collapse": minimum_entropy
        >= float(gate["minimum_normalized_entropy"]),
    }
    evidence = {
        "spectral_view": spectral_view,
        "b0_macro_spectral_language_loss": b0_spectral_loss,
        "r4_macro_spectral_language_loss": {
            str(summary["seed"]): value
            for summary, value in zip(r4, r4_spectral_losses)
        },
        "r4_mean_to_b0_loss_ratio": loss_ratio,
        "candidate_task_spectral_effect": candidate_task_effects,
        "candidate_task_specificity": candidate_task_specificity,
        "candidate_seed_specificity": {
            str(seed): value for seed, value in candidate_seed_specificity.items()
        },
        "candidate_positive_seed_count": positive_seed_count,
        "candidate_mean_specificity": candidate_specificity,
        "comparison_mean_specificity": comparison_specificity,
        "random_macro_spectral_effect": random_spectral_effect,
        "swap_macro_spectral_effect": swap_spectral_effect,
        "minimum_baseline_routing_entropy": minimum_entropy,
        "experts_by_seed": experts_by_seed,
    }
    return checks, evidence


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite Formal aggregate: {args.output}")
    if sha256_file(args.protocol_lock) != args.protocol_lock_sha256:
        raise ValueError("protocol lock SHA-256 mismatch")
    if sha256_file(args.candidate_freeze) != args.candidate_freeze_sha256:
        raise ValueError("candidate freeze SHA-256 mismatch")
    protocol_lock = json.loads(args.protocol_lock.read_text())
    protocol = protocol_lock["protocol"]
    candidate_freeze = json.loads(args.candidate_freeze.read_text())
    if candidate_freeze.get("formal_forward_authorized") is not True:
        raise ValueError("candidate freeze did not authorize Formal evaluation")

    b0 = json.loads(args.b0_summary.read_text())
    r4 = [json.loads(path.read_text()) for path in args.r4_summary]
    r4.sort(key=lambda summary: int(summary["seed"]))
    seeds = [int(summary["seed"]) for summary in r4]
    all_summaries = [b0, *r4]
    tasks = tuple(protocol["tasks"]["formal"])
    spectral_view = str(protocol["spectral_view"])
    if seeds != list(REGISTERED_SEEDS):
        raise ValueError(f"unexpected Formal Seeds: {seeds}")
    if any(summary.get("phase") != "formal" for summary in all_summaries):
        raise ValueError("Formal aggregate accepts only Formal summaries")
    if any(summary.get("dataset_id") != protocol["dataset_id"] for summary in all_summaries):
        raise ValueError("Formal summaries reference another dataset")
    if b0.get("model_role") != "B0" or any(
        summary.get("model_role") != "R4" for summary in r4
    ):
        raise ValueError("Formal model roles are incomplete")

    experts_by_seed = candidate_freeze.get("experts_by_seed")
    if not isinstance(experts_by_seed, dict) or set(experts_by_seed) != {
        str(seed) for seed in REGISTERED_SEEDS
    }:
        raise ValueError("candidate freeze has no complete expert map")
    checks, evidence = formal_gate(b0, r4, experts_by_seed, protocol)
    engineering_checks = {
        "all_model_runs_passed": all(
            summary.get("passed") is True for summary in all_summaries
        ),
        "all_protocol_locks_match": all(
            summary.get("protocol_lock_sha256") == args.protocol_lock_sha256
            for summary in all_summaries
        ),
        "all_candidate_freezes_match": all(
            summary.get("spectral_candidate_freeze_sha256")
            == args.candidate_freeze_sha256
            for summary in all_summaries
        ),
        "three_registered_r4_seeds_present": seeds == list(REGISTERED_SEEDS),
        "candidate_identity_unchanged": all(
            summary.get("candidate_expert")
            == int(experts_by_seed[str(summary["seed"])]["candidate_expert"])
            for summary in r4
        ),
        "comparison_identity_unchanged": all(
            summary.get("comparison_expert")
            == int(experts_by_seed[str(summary["seed"])]["comparison_expert"])
            for summary in r4
        ),
        "all_baseline_generations_nonempty": all(
            cell(summary, "baseline", task, view)["nonempty_rate"] == 1.0
            for summary in all_summaries
            for task in tasks
            for view in ("rgb", spectral_view)
        ),
        "no_model_training": all(
            summary["engineering_checks"].get("no_training_performed") is True
            for summary in all_summaries
        ),
        "single_formal_evaluation": True,
    }
    passed = all(checks.values()) and all(engineering_checks.values())
    output = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 independent paired spectral Formal diagnostic",
        "dataset_id": protocol["dataset_id"],
        "protocol_lock_sha256": args.protocol_lock_sha256,
        "candidate_freeze_sha256": args.candidate_freeze_sha256,
        "experts_by_seed": experts_by_seed,
        "evidence": evidence,
        "formal_checks": checks,
        "engineering_checks": engineering_checks,
        "decision": (
            f"{protocol['dataset_id']}_PASS"
            if passed
            else f"{protocol['dataset_id']}_FAIL"
        ),
        "independent_parallel_evidence": True,
        "does_not_override_sickle_failure": True,
        "formal_forward_ordinal": 1,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"decision": output["decision"], "evidence": evidence}, indent=2))


if __name__ == "__main__":
    main()
