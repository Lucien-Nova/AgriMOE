#!/usr/bin/env python3
"""Aggregate the three pre-registered Stage 3 Revision 3 Train-only folds."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data.stage4_cache import sha256_file

CANDIDATES = ("B0", "S1", "S2")
BASELINE = "B0"
CRITICAL_BUCKETS = (
    "CDDM::task_1",
    "PlantExpertVQA::task_3",
    "PlantExpertVQA::task_4",
    "PlantExpertVQA::task_5",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-roots", type=Path, nargs=3, required=True)
    parser.add_argument("--expected-teacher-epochs", type=int, default=3)
    parser.add_argument("--expected-continuation-epochs", type=int, default=1)
    parser.add_argument("--expected-calibration-count", type=int, default=4800)
    parser.add_argument("--expected-generation-count", type=int, default=1200)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def bootstrap_mean_interval(values: list[float], seed: int = 20260844) -> list[float]:
    generator = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    indices = generator.integers(0, len(array), size=(10_000, len(array)))
    means = array[indices].mean(axis=1)
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def _finite_checkpoint(path: Path) -> bool:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return all(
        bool(torch.isfinite(tensor).all())
        for tensor in payload["trainable_model"].values()
    )


def validate_fold(
    root: Path,
    *,
    expected_teacher_epochs: int,
    expected_continuation_epochs: int,
    expected_calibration_count: int,
    expected_generation_count: int,
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    summary_path = root / "candidate_fold_summary.json"
    summary = json.loads(summary_path.read_text())
    if not summary.get("passed"):
        raise ValueError(f"R3 fold failed engineering checks: {root}")
    if summary.get("development_used") or summary.get("sealed_test_used"):
        raise ValueError(f"R3 fold crossed its data boundary: {root}")
    teacher_history = summary["teacher"]["history"]
    if len(teacher_history) != expected_teacher_epochs:
        raise ValueError(f"R3 Teacher epoch count mismatch: {root}")
    by_id = {result["candidate_id"]: result for result in summary["results"]}
    if tuple(by_id) != CANDIDATES:
        raise ValueError(f"R3 candidate order mismatch: {root}")

    evidence = {str(summary_path.resolve()): sha256_file(summary_path)}
    records: dict[str, Any] = {}
    for candidate_id in CANDIDATES:
        result = by_id[candidate_id]
        run_dir = root / result["mode"]
        history_path = run_dir / "history.jsonl"
        checkpoint_path = run_dir / "checkpoint_trainable.pt"
        history = [json.loads(line) for line in history_path.read_text().splitlines()]
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        validation = result["validation"]
        required_metrics = (
            "loss",
            "macro_dataset_task_token_f1",
            "token_f1",
            "rouge_l",
        )
        checks = {
            "continuation_epoch_count": len(history) == expected_continuation_epochs
            and checkpoint["next_epoch"] == expected_continuation_epochs,
            "checkpoint_finite": _finite_checkpoint(checkpoint_path),
            "metrics_finite": all(
                math.isfinite(float(validation[name])) for name in required_metrics
            ),
            "calibration_count": result["calibration_nll"]["sample_count"]
            == expected_calibration_count,
            "generation_count": validation["generation_sample_count"]
            == expected_generation_count,
            "generation_nonempty": validation["nonempty_rate"] == 1.0,
            "routing_present": "routing" in validation,
            "experts_not_collapsed": validation.get("routing", {}).get(
                "normalized_entropy", 0.0
            )
            >= 0.5,
            "exact_teacher_parent": result["teacher_parent"]["exact_parent_load"],
        }
        records[candidate_id] = {
            "mode": result["mode"],
            "checks": checks,
            "passed": all(checks.values()),
            "validation": validation,
            "calibration_nll": result["calibration_nll"],
            "data_order_sha256": result["data_order_sha256"],
            "initial_trainable_parameter_count": result[
                "initial_trainable_parameter_count"
            ],
            "checkpoint_sha256": sha256_file(checkpoint_path),
        }
        evidence[str(history_path.resolve())] = sha256_file(history_path)
        evidence[str(checkpoint_path.resolve())] = records[candidate_id][
            "checkpoint_sha256"
        ]
    manifest_path = Path(summary["split_audit"]["manifest_path"])
    manifest = json.loads(manifest_path.read_text())
    evidence[str(manifest_path.resolve())] = sha256_file(manifest_path)
    return records, evidence, manifest


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    for candidate_id in CANDIDATES:
        candidate_runs = [run[candidate_id] for run in runs]
        metrics: dict[str, Any] = {}
        for metric in ("loss", "macro_dataset_task_token_f1", "token_f1", "rouge_l"):
            values = [float(run["validation"][metric]) for run in candidate_runs]
            metrics[metric] = {
                "values": values,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "bootstrap_95_ci": bootstrap_mean_interval(values),
            }
        routing: dict[str, Any] = {}
        for metric in (
            "normalized_entropy",
            "task_expert_mutual_information",
            "concept_expert_mutual_information",
        ):
            values = [
                float(run["validation"]["routing"][metric])
                for run in candidate_runs
            ]
            routing[metric] = {"values": values, "mean": float(np.mean(values))}
        aggregate[candidate_id] = {"metrics": metrics, "routing": routing}

    baseline_values = aggregate[BASELINE]["metrics"][
        "macro_dataset_task_token_f1"
    ]["values"]
    bucket_names = sorted(runs[0][BASELINE]["validation"]["dataset_task_metrics"])
    for candidate_id in CANDIDATES[1:]:
        values = aggregate[candidate_id]["metrics"][
            "macro_dataset_task_token_f1"
        ]["values"]
        paired = [value - baseline for value, baseline in zip(values, baseline_values)]
        bucket_differences: dict[str, Any] = {}
        for bucket in bucket_names:
            fold_values = [
                float(run[candidate_id]["validation"]["dataset_task_metrics"][bucket]["token_f1"])
                - float(run[BASELINE]["validation"]["dataset_task_metrics"][bucket]["token_f1"])
                for run in runs
            ]
            bucket_differences[bucket] = {
                "values": fold_values,
                "mean": float(np.mean(fold_values)),
            }
        aggregate[f"paired_{candidate_id}_minus_{BASELINE}"] = {
            "values": paired,
            "mean": float(np.mean(paired)),
            "wins": sum(value > 0 for value in paired),
            "bootstrap_95_ci": bootstrap_mean_interval(paired),
            "dataset_task_differences": bucket_differences,
        }
    return aggregate


def select_candidate(aggregate: dict[str, Any]) -> dict[str, Any]:
    baseline_task_mi = aggregate[BASELINE]["routing"][
        "task_expert_mutual_information"
    ]["mean"]
    assessments: dict[str, Any] = {}
    for candidate_id in CANDIDATES[1:]:
        paired = aggregate[f"paired_{candidate_id}_minus_{BASELINE}"]
        candidate = aggregate[candidate_id]
        bucket_differences = paired["dataset_task_differences"]
        critical = {bucket: bucket_differences[bucket]["mean"] for bucket in CRITICAL_BUCKETS}
        worst_bucket = min(
            bucket_differences, key=lambda bucket: bucket_differences[bucket]["mean"]
        )
        checks = {
            "mean_beats_b0": paired["mean"] > 0,
            "wins_at_least_two_folds": paired["wins"] >= 2,
            "critical_tasks_nonregressed": min(critical.values()) >= -0.005,
            "worst_bucket_nonregressed": bucket_differences[worst_bucket]["mean"]
            >= -0.010,
            "experts_do_not_collapse": candidate["routing"]["normalized_entropy"]["mean"]
            >= 0.5,
            "task_relation_exceeds_b0": candidate["routing"][
                "task_expert_mutual_information"
            ]["mean"]
            > baseline_task_mi,
        }
        assessments[candidate_id] = {
            "passed": all(checks.values()),
            "checks": checks,
            "paired_mean": paired["mean"],
            "critical_task_differences": critical,
            "worst_bucket": {
                "name": worst_bucket,
                "mean_difference": bucket_differences[worst_bucket]["mean"],
            },
        }
    eligible = [
        candidate_id
        for candidate_id, assessment in assessments.items()
        if assessment["passed"]
    ]
    selected = (
        max(eligible, key=lambda candidate_id: assessments[candidate_id]["paired_mean"])
        if eligible
        else None
    )
    return {
        "passed": selected is not None,
        "selected_candidate": selected,
        "selection_rule": "highest paired macro F1 among fully eligible fixed candidates",
        "assessments": assessments,
    }


def validate_fold_manifests(manifests: list[dict[str, Any]]) -> dict[str, bool]:
    fold_indices = [manifest["fold_index"] for manifest in manifests]
    calibration_sets = [set(manifest["calibration_sample_ids"]) for manifest in manifests]
    return {
        "all_three_folds_present": sorted(fold_indices) == [0, 1, 2],
        "calibration_folds_are_disjoint": all(
            calibration_sets[first].isdisjoint(calibration_sets[second])
            for first in range(3)
            for second in range(first + 1, 3)
        ),
        "no_fold_uses_development": all(
            manifest["audit"]["development_used"] is False for manifest in manifests
        ),
        "no_fold_uses_sealed_test": all(
            manifest["audit"]["sealed_test_used"] is False for manifest in manifests
        ),
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite R3 aggregate: {args.output}")
    runs = []
    manifests = []
    evidence: dict[str, str] = {}
    for root in args.run_roots:
        records, run_evidence, manifest = validate_fold(
            root,
            expected_teacher_epochs=args.expected_teacher_epochs,
            expected_continuation_epochs=args.expected_continuation_epochs,
            expected_calibration_count=args.expected_calibration_count,
            expected_generation_count=args.expected_generation_count,
        )
        runs.append(records)
        manifests.append(manifest)
        evidence.update(run_evidence)
    manifest_checks = validate_fold_manifests(manifests)
    engineering_checks = {
        "all_fold_candidates_pass": all(
            record["passed"] for run in runs for record in run.values()
        ),
        "identical_branch_order_within_fold": all(
            len({record["data_order_sha256"] for record in run.values()}) == 1
            for run in runs
        ),
        "student_parameter_counts_match": all(
            run["S1"]["initial_trainable_parameter_count"]
            == run["S2"]["initial_trainable_parameter_count"]
            for run in runs
        ),
        **manifest_checks,
    }
    aggregate = aggregate_runs(runs)
    selection = select_candidate(aggregate)
    report = {
        "format_version": 1,
        "stage": "Stage 3 Revision 3 Train-only candidate aggregation",
        "passed": all(engineering_checks.values()) and selection["passed"],
        "engineering_checks": engineering_checks,
        "selection": selection,
        "runs": runs,
        "aggregate": aggregate,
        "evidence": evidence,
        "development_used": False,
        "sealed_test_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise RuntimeError("Stage 3 Revision 3 Train-only gate failed")


if __name__ == "__main__":
    main()
