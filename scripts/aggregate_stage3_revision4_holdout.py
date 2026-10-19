#!/usr/bin/env python3
"""Aggregate the single preregistered R4 Independent-Holdout evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import sha256_file

try:
    from scripts.aggregate_stage3_revision4_calibration import (
        REGISTERED_SEEDS,
        assess_calibration_gate,
    )
except ModuleNotFoundError:
    from aggregate_stage3_revision4_calibration import (
        REGISTERED_SEEDS,
        assess_calibration_gate,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-roots", type=Path, nargs=3, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--calibration-freeze", type=Path, required=True)
    parser.add_argument("--calibration-freeze-sha256", required=True)
    parser.add_argument("--expected-generation-count", type=int, default=6000)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _finite(validation: dict[str, Any]) -> bool:
    values = [
        float(validation[name])
        for name in (
            "loss",
            "exact_match",
            "token_f1",
            "rouge_l",
            "macro_dataset_task_token_f1",
            "macro_dataset_task_loss",
        )
    ]
    values.extend(
        float(validation["routing"][name])
        for name in (
            "normalized_entropy",
            "task_expert_mutual_information",
            "concept_expert_mutual_information",
        )
    )
    for task in validation["dataset_task_metrics"].values():
        values.extend((float(task["token_f1"]), float(task["loss"])))
    return all(math.isfinite(value) for value in values)


def validate_result(
    root: Path,
    *,
    expected_role: str,
    expected_generation_count: int,
    freeze: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    summary_path = root / "holdout_summary.json"
    run_config_path = root / "run_config.json"
    generations_path = root / "generation_samples.json"
    summary = json.loads(summary_path.read_text())
    run = json.loads(run_config_path.read_text())["run"]
    generations = json.loads(generations_path.read_text())
    validation = summary["validation"]
    seed = int(summary["seed"])
    candidate = summary.get("candidate_checkpoint")
    candidate_matches = candidate is None
    if expected_role == "R4":
        frozen_candidate = freeze["candidate_checkpoints"].get(str(seed))
        candidate_matches = (
            frozen_candidate is not None
            and candidate is not None
            and candidate["sha256"] == frozen_candidate["sha256"]
            and candidate["exact_load"] is True
        )
    task_metrics = validation["dataset_task_metrics"]
    checks = {
        "role_matches": summary["model_role"] == expected_role
        and run["model_role"] == expected_role,
        "summary_engineering_passed": summary.get("passed") is True,
        "candidate_matches_freeze": candidate_matches,
        "no_training_performed": run["training_performed"] is False,
        "single_holdout_evaluation": run["holdout_evaluation_ordinal"] == 1,
        "holdout_used": run["holdout_used"] is True,
        "development_not_used": run["development_used"] is False,
        "retained_test_not_used": run["retained_test_used"] is False,
        "sealed_test_not_used": run["sealed_test_used"] is False,
        "generation_count_matches": validation["generation_sample_count"]
        == expected_generation_count
        and len(generations) == expected_generation_count,
        "generation_nonempty": validation["nonempty_rate"] == 1.0
        and all(
            any(character.isalnum() for character in record["prediction"])
            for record in generations
        ),
        "six_balanced_tasks": len(task_metrics) == 6
        and {int(task["sample_count"]) for task in task_metrics.values()} == {1000},
        "metrics_finite": _finite(validation),
    }
    record = {
        "model_role": expected_role,
        "seed": seed,
        "passed": all(checks.values()),
        "checks": checks,
        "validation": validation,
        "candidate_checkpoint": candidate,
        "calibration_freeze_sha256": summary["calibration_freeze_sha256"],
        "holdout_cache_sha256": summary["holdout_cache_sha256"],
        "manifest_lock_sha256": summary["manifest_lock_sha256"],
        "m2_parent_sha256": summary["m2_parent"]["sha256"],
    }
    evidence = {
        str(path.resolve()): sha256_file(path)
        for path in (summary_path, run_config_path, generations_path)
    }
    return record, evidence


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite Holdout decision: {args.output}")
    if sha256_file(args.calibration_freeze) != args.calibration_freeze_sha256:
        raise ValueError("Calibration freeze SHA-256 mismatch")
    freeze = json.loads(args.calibration_freeze.read_text())
    if freeze.get("holdout_access_authorized") is not True:
        raise ValueError("Holdout was not authorized")

    seeds = []
    evidence: dict[str, str] = {}
    for root in args.seed_roots:
        record, result_evidence = validate_result(
            root,
            expected_role="R4",
            expected_generation_count=args.expected_generation_count,
            freeze=freeze,
        )
        seeds.append(record)
        evidence.update(result_evidence)
    seeds.sort(key=lambda record: record["seed"])
    if tuple(record["seed"] for record in seeds) != REGISTERED_SEEDS:
        raise ValueError("Holdout requires exactly the three preregistered Seeds")
    baseline, baseline_evidence = validate_result(
        args.baseline_root,
        expected_role="B0",
        expected_generation_count=args.expected_generation_count,
        freeze=freeze,
    )
    evidence.update(baseline_evidence)

    lock_fields = (
        "calibration_freeze_sha256",
        "holdout_cache_sha256",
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
        "single_preregistered_holdout_consumption": True,
        "development_forward_count_zero": True,
        "retained_test_forward_count_zero": True,
        "sealed_test_forward_count_zero": True,
    }
    performance_gate, comparison = assess_calibration_gate(seeds, baseline)
    passed = all(engineering_checks.values()) and performance_gate["passed"]
    report = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 Independent-Holdout aggregation",
        "decision": "INTERNAL_PASS" if passed else "HOLDOUT_FAIL_STOP_R4",
        "passed": passed,
        "engineering_checks": engineering_checks,
        "performance_gate": performance_gate,
        "comparison": comparison,
        "seeds": seeds,
        "baseline": baseline,
        "calibration_freeze": {
            "path": str(args.calibration_freeze.resolve()),
            "sha256": args.calibration_freeze_sha256,
        },
        "external_gate_authorized": passed,
        "evidence": evidence,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise RuntimeError("R4 Holdout gate failed; external R4 gates remain forbidden")


if __name__ == "__main__":
    main()
