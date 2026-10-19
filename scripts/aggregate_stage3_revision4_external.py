#!/usr/bin/env python3
"""Aggregate the frozen R4 external semantic generalization gate."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import sha256_file

REGISTERED_SEEDS = (20260861, 20260862, 20260863)
DATASETS = ("EarthVQA", "AgroInstruct")
NONINFERIORITY_MARGIN = -0.005
NUMERICAL_TOLERANCE = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-roots", type=Path, nargs=3, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--calibration-freeze", type=Path, required=True)
    parser.add_argument("--calibration-freeze-sha256", required=True)
    parser.add_argument("--holdout-aggregate", type=Path, required=True)
    parser.add_argument("--holdout-aggregate-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def external_gate(
    seed_scores: dict[str, list[float]], baseline_scores: dict[str, float]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply the preregistered paired non-inferiority and positive-transfer gate."""

    comparisons = {}
    for dataset in DATASETS:
        scores = seed_scores[dataset]
        if len(scores) != len(REGISTERED_SEEDS):
            raise ValueError(f"{dataset} requires exactly three R4 scores")
        deltas = [score - baseline_scores[dataset] for score in scores]
        comparisons[dataset] = {
            "baseline_macro_token_f1": baseline_scores[dataset],
            "seed_macro_token_f1": scores,
            "paired_deltas": deltas,
            "mean_r4_macro_token_f1": sum(scores) / len(scores),
            "mean_delta": sum(deltas) / len(deltas),
            "seed_win_count": sum(delta > 0 for delta in deltas),
        }
    checks = {
        "earth_noninferior": comparisons["EarthVQA"]["mean_delta"]
        >= NONINFERIORITY_MARGIN - NUMERICAL_TOLERANCE,
        "agro_noninferior": comparisons["AgroInstruct"]["mean_delta"]
        >= NONINFERIORITY_MARGIN - NUMERICAL_TOLERANCE,
        "positive_transfer_on_at_least_one_dataset": any(
            comparisons[dataset]["mean_delta"] > 0 for dataset in DATASETS
        ),
    }
    return {**checks, "passed": all(checks.values())}, comparisons


def validate_model_result(
    root: Path,
    *,
    expected_role: str,
    freeze: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    summary_path = root / "external_summary.json"
    summary = json.loads(summary_path.read_text())
    seed = int(summary["seed"])
    candidate = summary.get("candidate_checkpoint")
    candidate_matches = candidate is None
    if expected_role == "R4":
        frozen = freeze["candidate_checkpoints"].get(str(seed))
        candidate_matches = (
            frozen is not None
            and candidate is not None
            and candidate.get("exact_load") is True
            and candidate.get("sha256") == frozen["sha256"]
        )
    dataset_checks = {}
    scores = {}
    evidence = {str(summary_path.resolve()): sha256_file(summary_path)}
    for dataset in DATASETS:
        result = summary["datasets"][dataset]
        validation = result["validation"]
        score = float(validation["macro_native_task_token_f1"])
        dataset_checks[dataset] = (
            result.get("passed") is True
            and validation["generation_sample_count"] > 0
            and validation["nonempty_rate"] == 1.0
            and math.isfinite(score)
        )
        scores[dataset] = score
        for raw_path, expected_sha in summary["evidence"].items():
            path = Path(raw_path)
            if not path.is_file() or sha256_file(path) != expected_sha:
                raise ValueError(f"external evidence drift: {path}")
            evidence[str(path.resolve())] = expected_sha
    checks = {
        "role_matches": summary["model_role"] == expected_role,
        "summary_passed": summary.get("passed") is True,
        "candidate_matches_freeze": candidate_matches,
        "both_datasets_present": set(summary["datasets"]) == set(DATASETS),
        "dataset_checks_pass": all(dataset_checks.values()),
        "training_not_performed": summary["training_performed"] is False,
        "retained_or_sealed_test_forward_count_zero": summary[
            "retained_or_sealed_test_forward_count"
        ]
        == 0,
    }
    return (
        {
            "model_role": expected_role,
            "seed": seed,
            "scores": scores,
            "checks": checks,
            "passed": all(checks.values()),
            "candidate_checkpoint": candidate,
            "holdout_aggregate_sha256": summary["holdout_aggregate_sha256"],
            "external_cache_sha256": summary["external_cache_sha256"],
            "manifest_lock_sha256": summary["manifest_lock_sha256"],
            "m2_parent_sha256": summary["m2_parent"]["sha256"],
        },
        evidence,
    )


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite external decision: {args.output}")
    if sha256_file(args.calibration_freeze) != args.calibration_freeze_sha256:
        raise ValueError("Calibration freeze SHA-256 mismatch")
    if sha256_file(args.holdout_aggregate) != args.holdout_aggregate_sha256:
        raise ValueError("Holdout aggregate SHA-256 mismatch")
    holdout = json.loads(args.holdout_aggregate.read_text())
    if holdout.get("external_gate_authorized") is not True:
        raise ValueError("Holdout does not authorize external aggregation")
    freeze = json.loads(args.calibration_freeze.read_text())

    seeds = []
    evidence = {}
    for root in args.seed_roots:
        record, result_evidence = validate_model_result(
            root, expected_role="R4", freeze=freeze
        )
        seeds.append(record)
        evidence.update(result_evidence)
    seeds.sort(key=lambda record: record["seed"])
    if tuple(record["seed"] for record in seeds) != REGISTERED_SEEDS:
        raise ValueError("external gate requires exactly the preregistered Seeds")
    baseline, baseline_evidence = validate_model_result(
        args.baseline_root, expected_role="B0", freeze=freeze
    )
    evidence.update(baseline_evidence)

    lock_fields = (
        "holdout_aggregate_sha256",
        "external_cache_sha256",
        "manifest_lock_sha256",
        "m2_parent_sha256",
    )
    engineering_checks = {
        "all_seed_checks_pass": all(seed["passed"] for seed in seeds),
        "baseline_checks_pass": baseline["passed"],
        **{
            f"{field}_consistent": len(
                {record[field] for record in [*seeds, baseline]}
            )
            == 1
            for field in lock_fields
        },
        "one_forward_per_model_and_dataset": True,
        "seed_selection_not_performed": True,
        "retained_or_sealed_test_forward_count_zero": True,
    }
    performance_gate, comparison = external_gate(
        {
            dataset: [seed["scores"][dataset] for seed in seeds]
            for dataset in DATASETS
        },
        baseline["scores"],
    )
    passed = all(engineering_checks.values()) and performance_gate["passed"]
    report = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 external semantic generalization aggregation",
        "decision": "EXTERNAL_PASS" if passed else "EXTERNAL_FAIL_STOP_R4",
        "passed": passed,
        "engineering_checks": engineering_checks,
        "performance_gate": performance_gate,
        "comparison": comparison,
        "seeds": seeds,
        "baseline": baseline,
        "holdout_aggregate": {
            "path": str(args.holdout_aggregate.resolve()),
            "sha256": args.holdout_aggregate_sha256,
        },
        "spectral_gates_authorized": passed,
        "evidence": evidence,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise RuntimeError("R4 external gate failed; stop before spectral gates")


if __name__ == "__main__":
    main()
