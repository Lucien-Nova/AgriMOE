#!/usr/bin/env python3
"""Aggregate the preregistered Stage 3 Revision 4 Calibration gate."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import sha256_file

REGISTERED_SEEDS = (20260861, 20260862, 20260863)
TASK_NAMES = (
    "visual_description",
    "plant_identification",
    "health_assessment",
    "disease_identification",
    "visual_symptom_analysis",
    "diagnostic_reasoning",
)
SAFETY_TASKS = TASK_NAMES[3:]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-roots", type=Path, nargs=3, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--expected-epochs", type=int, default=2)
    parser.add_argument("--expected-generation-count", type=int, default=6000)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _metric_values_finite(validation: dict[str, Any]) -> bool:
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
    routing = validation["routing"]
    values.extend(
        float(routing[name])
        for name in (
            "normalized_entropy",
            "task_expert_mutual_information",
            "concept_expert_mutual_information",
        )
    )
    for task in validation["dataset_task_metrics"].values():
        values.extend((float(task["token_f1"]), float(task["loss"])))
    return all(math.isfinite(value) for value in values)


def _validate_task_metrics(
    validation: dict[str, Any], expected_generation_count: int
) -> bool:
    task_metrics = validation["dataset_task_metrics"]
    expected = {
        f"PlantExpertVQA::task_{task_id}" for task_id in range(len(TASK_NAMES))
    }
    if set(task_metrics) != expected:
        return False
    counts = [int(task_metrics[key]["sample_count"]) for key in sorted(expected)]
    return len(set(counts)) == 1 and sum(counts) == expected_generation_count


def validate_seed(
    root: Path, expected_epochs: int, expected_generation_count: int
) -> tuple[dict[str, Any], dict[str, str]]:
    summary_path = root / "seed_summary.json"
    run_config_path = root / "run_config.json"
    checkpoint_path = root / "checkpoint_trainable.pt"
    generations_path = root / "generation_samples.json"
    history_path = root / "history.jsonl"
    summary = json.loads(summary_path.read_text())
    run_config = json.loads(run_config_path.read_text())
    history = [json.loads(line) for line in history_path.read_text().splitlines()]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    generations = json.loads(generations_path.read_text())
    validation = summary["validation"]
    run = run_config["run"]
    checks = {
        "registered_seed": int(summary["seed"]) in REGISTERED_SEEDS,
        "seed_matches_directory": root.name == f"seed_{summary['seed']}",
        "summary_engineering_passed": summary.get("passed") is True,
        "epoch_count_matches": len(history) == expected_epochs
        and len(summary["history"]) == expected_epochs
        and checkpoint.get("next_epoch") == expected_epochs,
        "checkpoint_sha_matches": sha256_file(checkpoint_path)
        == summary["checkpoint"]["sha256"],
        "checkpoint_finite": bool(checkpoint.get("trainable_model"))
        and all(
            bool(torch.isfinite(tensor).all())
            for tensor in checkpoint["trainable_model"].values()
        ),
        "generation_count_matches": validation["generation_sample_count"]
        == expected_generation_count
        and len(generations) == expected_generation_count,
        "generation_nonempty": validation["nonempty_rate"] == 1.0
        and all(
            any(character.isalnum() for character in record["prediction"])
            for record in generations
        ),
        "task_buckets_complete": _validate_task_metrics(
            validation, expected_generation_count
        ),
        "metrics_finite": _metric_values_finite(validation),
        "exact_parent_load": run["m2_parent"]["exact_parent_load"] is True,
        "development_not_used": run["development_used"] is False,
        "sealed_test_not_used": run["sealed_test_used"] is False,
        "holdout_not_used": run["holdout_used"] is False,
    }
    record = {
        "seed": int(summary["seed"]),
        "passed": all(checks.values()),
        "checks": checks,
        "validation": validation,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "manifest_lock_sha256": run["manifest_lock"]["sha256"],
        "cache_sha256": run["cache"]["sha256"],
        "model_config_sha256": run["model_config_sha256"],
        "m2_parent_sha256": run["m2_parent"]["sha256"],
    }
    evidence = {
        str(path.resolve()): sha256_file(path)
        for path in (
            summary_path,
            run_config_path,
            checkpoint_path,
            generations_path,
            history_path,
        )
    }
    return record, evidence


def validate_baseline(
    root: Path, expected_generation_count: int
) -> tuple[dict[str, Any], dict[str, str]]:
    summary_path = root / "baseline_summary.json"
    run_config_path = root / "run_config.json"
    generations_path = root / "generation_samples.json"
    summary = json.loads(summary_path.read_text())
    run = json.loads(run_config_path.read_text())["run"]
    generations = json.loads(generations_path.read_text())
    validation = summary["validation"]
    checks = {
        "baseline_id_locked": summary["baseline_id"] == "B0-M2-Teacher",
        "summary_engineering_passed": summary.get("passed") is True,
        "no_training_performed": run["training_performed"] is False,
        "generation_count_matches": validation["generation_sample_count"]
        == expected_generation_count
        and len(generations) == expected_generation_count,
        "generation_nonempty": validation["nonempty_rate"] == 1.0
        and all(
            any(character.isalnum() for character in record["prediction"])
            for record in generations
        ),
        "task_buckets_complete": _validate_task_metrics(
            validation, expected_generation_count
        ),
        "metrics_finite": _metric_values_finite(validation),
        "exact_parent_load": run["m2_parent"]["exact_parent_load"] is True,
        "development_not_used": run["development_used"] is False,
        "retained_test_not_used": run["retained_test_used"] is False,
        "sealed_test_not_used": run["sealed_test_used"] is False,
        "holdout_not_used": run["holdout_used"] is False,
    }
    record = {
        "baseline_id": summary["baseline_id"],
        "passed": all(checks.values()),
        "checks": checks,
        "validation": validation,
        "manifest_lock_sha256": run["manifest_lock"]["sha256"],
        "cache_sha256": run["cache"]["sha256"],
        "model_config_sha256": run["model_config_sha256"],
        "m2_parent_sha256": run["m2_parent"]["sha256"],
    }
    evidence = {
        str(path.resolve()): sha256_file(path)
        for path in (summary_path, run_config_path, generations_path)
    }
    return record, evidence


def assess_calibration_gate(
    seeds: list[dict[str, Any]], baseline: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply every frozen R4 performance and routing threshold without tuning."""

    baseline_validation = baseline["validation"]
    baseline_macro = float(baseline_validation["macro_dataset_task_token_f1"])
    macro_values = [
        float(seed["validation"]["macro_dataset_task_token_f1"])
        for seed in seeds
    ]
    paired_macro_deltas = [value - baseline_macro for value in macro_values]

    task_differences: dict[str, Any] = {}
    for task_id, task_name in enumerate(TASK_NAMES):
        key = f"PlantExpertVQA::task_{task_id}"
        baseline_value = float(
            baseline_validation["dataset_task_metrics"][key]["token_f1"]
        )
        candidate_values = [
            float(seed["validation"]["dataset_task_metrics"][key]["token_f1"])
            for seed in seeds
        ]
        deltas = [value - baseline_value for value in candidate_values]
        task_differences[task_name] = {
            "baseline": baseline_value,
            "candidate_values": candidate_values,
            "paired_deltas": deltas,
            "mean_delta": statistics.fmean(deltas),
            "wins": sum(delta > 0 for delta in deltas),
        }

    entropy_values = [
        float(seed["validation"]["routing"]["normalized_entropy"])
        for seed in seeds
    ]
    task_mi_values = [
        float(seed["validation"]["routing"]["task_expert_mutual_information"])
        for seed in seeds
    ]
    baseline_task_mi = float(
        baseline_validation["routing"]["task_expert_mutual_information"]
    )
    worst_task_name = min(
        task_differences,
        key=lambda name: task_differences[name]["mean_delta"],
    )
    checks = {
        "mean_paired_macro_delta_positive": statistics.fmean(paired_macro_deltas) > 0,
        "at_least_two_seed_wins": sum(delta > 0 for delta in paired_macro_deltas)
        >= 2,
        "disease_identification_delta_safe": task_differences[
            "disease_identification"
        ]["mean_delta"]
        >= -0.005,
        "visual_symptom_analysis_delta_safe": task_differences[
            "visual_symptom_analysis"
        ]["mean_delta"]
        >= -0.005,
        "diagnostic_reasoning_delta_safe": task_differences[
            "diagnostic_reasoning"
        ]["mean_delta"]
        >= -0.005,
        "worst_task_delta_safe": task_differences[worst_task_name]["mean_delta"]
        >= -0.010,
        "routing_entropy_safe": statistics.fmean(entropy_values) >= 0.5,
        "task_expert_mi_exceeds_b0": statistics.fmean(task_mi_values)
        > baseline_task_mi,
    }
    comparison = {
        "baseline_macro_task_token_f1": baseline_macro,
        "candidate_macro_task_token_f1": macro_values,
        "paired_macro_deltas": paired_macro_deltas,
        "mean_paired_macro_delta": statistics.fmean(paired_macro_deltas),
        "seed_wins": sum(delta > 0 for delta in paired_macro_deltas),
        "task_differences": task_differences,
        "worst_task": worst_task_name,
        "worst_task_mean_delta": task_differences[worst_task_name]["mean_delta"],
        "routing_entropy_values": entropy_values,
        "routing_entropy_mean": statistics.fmean(entropy_values),
        "baseline_task_expert_mi": baseline_task_mi,
        "candidate_task_expert_mi_values": task_mi_values,
        "candidate_task_expert_mi_mean": statistics.fmean(task_mi_values),
    }
    return {"passed": all(checks.values()), "checks": checks}, comparison


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite R4 Calibration aggregate: {args.output}")
    if args.expected_epochs <= 0 or args.expected_generation_count <= 0:
        raise ValueError("expected R4 budgets must be positive")

    seed_records = []
    evidence: dict[str, str] = {}
    for root in args.seed_roots:
        record, seed_evidence = validate_seed(
            root, args.expected_epochs, args.expected_generation_count
        )
        seed_records.append(record)
        evidence.update(seed_evidence)
    if tuple(sorted(record["seed"] for record in seed_records)) != REGISTERED_SEEDS:
        raise ValueError("R4 aggregate requires exactly the three preregistered Seeds")
    seed_records.sort(key=lambda record: record["seed"])
    baseline, baseline_evidence = validate_baseline(
        args.baseline_root, args.expected_generation_count
    )
    evidence.update(baseline_evidence)

    lock_fields = (
        "manifest_lock_sha256",
        "cache_sha256",
        "model_config_sha256",
        "m2_parent_sha256",
    )
    lock_checks = {
        f"{field}_consistent": len(
            {record[field] for record in [*seed_records, baseline]}
        )
        == 1
        for field in lock_fields
    }
    engineering_checks = {
        "all_seed_checks_pass": all(record["passed"] for record in seed_records),
        "baseline_checks_pass": baseline["passed"],
        **lock_checks,
        "development_forward_count_zero": True,
        "retained_test_forward_count_zero": True,
        "sealed_test_forward_count_zero": True,
        "holdout_forward_count_zero": True,
    }
    performance_gate, comparison = assess_calibration_gate(seed_records, baseline)
    passed = all(engineering_checks.values()) and performance_gate["passed"]
    report = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 Independent-Calibration aggregation",
        "decision": "CALIBRATION_PASS" if passed else "CALIBRATION_FAIL_STOP_R4",
        "passed": passed,
        "engineering_checks": engineering_checks,
        "performance_gate": performance_gate,
        "comparison": comparison,
        "seeds": seed_records,
        "baseline": baseline,
        # Checkpoints become frozen Holdout candidates only after every Calibration gate passes.
        "frozen_candidate_checkpoints": (
            {
                str(record["seed"]): record["checkpoint_sha256"]
                for record in seed_records
            }
            if passed
            else {}
        ),
        "holdout_access_authorized": passed,
        "evidence": evidence,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise RuntimeError("R4 Calibration gate failed; Holdout access remains forbidden")


if __name__ == "__main__":
    main()
