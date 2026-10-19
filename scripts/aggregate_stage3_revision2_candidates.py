#!/usr/bin/env python3
"""Aggregate three Train-only Stage 3 Revision 2 candidate-screening seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

CANDIDATES = ("B0", "C1", "C2", "C3")
BASELINE = "B0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-roots", type=Path, nargs=3, required=True)
    parser.add_argument("--expected-epochs", type=int, required=True)
    parser.add_argument("--expected-generation-count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def bootstrap_mean_interval(values: list[float], seed: int = 20260824) -> list[float]:
    generator = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    indices = generator.integers(0, len(array), size=(10_000, len(array)))
    means = array[indices].mean(axis=1)
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def validate_seed(
    root: Path,
    *,
    expected_epochs: int,
    expected_generation_count: int,
) -> tuple[dict[str, Any], dict[str, str], str]:
    summary_path = root / "candidate_seed_summary.json"
    summary = json.loads(summary_path.read_text())
    if not summary.get("passed"):
        raise ValueError(f"candidate seed did not pass engineering checks: {root}")
    if summary.get("development_used") or summary.get("sealed_test_used"):
        raise ValueError(f"candidate seed crossed its data boundary: {root}")
    by_id = {result["candidate_id"]: result for result in summary["results"]}
    if set(by_id) != set(CANDIDATES):
        raise ValueError(f"candidate set mismatch: {root}")
    records = {}
    evidence = {str(summary_path.resolve()): sha256_file(summary_path)}
    for candidate_id in CANDIDATES:
        result = by_id[candidate_id]
        run_dir = root / result["mode"]
        history_path = run_dir / "history.jsonl"
        checkpoint_path = run_dir / "checkpoint_trainable.pt"
        history = [json.loads(line) for line in history_path.read_text().splitlines()]
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        validation = result["validation"]
        checks = {
            "epoch_count_matches": len(history) == expected_epochs
            and checkpoint["next_epoch"] == expected_epochs,
            "checkpoint_finite": all(
                bool(torch.isfinite(tensor).all())
                for tensor in checkpoint["trainable_model"].values()
            ),
            "metrics_finite": all(
                math.isfinite(float(validation[name]))
                for name in ("loss", "macro_dataset_task_token_f1", "token_f1")
            ),
            "generation_count_matches": validation["generation_sample_count"]
            == expected_generation_count,
            "generation_nonempty": validation["nonempty_rate"] == 1.0,
            "routing_present": "routing" in validation,
            "experts_not_collapsed": validation.get("routing", {}).get(
                "normalized_entropy", 0.0
            )
            >= 0.5,
        }
        records[candidate_id] = {
            "mode": result["mode"],
            "checks": checks,
            "passed": all(checks.values()),
            "validation": validation,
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
    return records, evidence, summary["split_audit"]["sha256"]


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate = {}
    for candidate_id in CANDIDATES:
        candidate_runs = [run[candidate_id] for run in runs]
        metrics = {}
        for metric in ("loss", "macro_dataset_task_token_f1", "token_f1", "rouge_l"):
            values = [float(run["validation"][metric]) for run in candidate_runs]
            metrics[metric] = {
                "values": values,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "bootstrap_95_ci": bootstrap_mean_interval(values),
            }
        routing = {}
        for metric in (
            "normalized_entropy",
            "task_expert_mutual_information",
            "concept_expert_mutual_information",
        ):
            values = [
                float(run["validation"]["routing"][metric]) for run in candidate_runs
            ]
            routing[metric] = {"values": values, "mean": float(np.mean(values))}
        aggregate[candidate_id] = {"metrics": metrics, "routing": routing}
    baseline_values = aggregate[BASELINE]["metrics"][
        "macro_dataset_task_token_f1"
    ]["values"]
    for candidate_id in CANDIDATES[1:]:
        values = aggregate[candidate_id]["metrics"][
            "macro_dataset_task_token_f1"
        ]["values"]
        differences = [value - baseline for value, baseline in zip(values, baseline_values)]
        aggregate[f"paired_{candidate_id}_minus_{BASELINE}"] = {
            "values": differences,
            "mean": float(np.mean(differences)),
            "wins": sum(value > 0 for value in differences),
            "bootstrap_95_ci": bootstrap_mean_interval(differences),
        }
    return aggregate


def select_candidate(aggregate: dict[str, Any]) -> dict[str, Any]:
    baseline_task_mi = aggregate[BASELINE]["routing"][
        "task_expert_mutual_information"
    ]["mean"]
    assessments = {}
    for candidate_id in CANDIDATES[1:]:
        paired = aggregate[f"paired_{candidate_id}_minus_{BASELINE}"]
        candidate = aggregate[candidate_id]
        checks = {
            "mean_beats_token_top2": paired["mean"] > 0,
            "wins_at_least_two_seeds": paired["wins"] >= 2,
            "experts_do_not_collapse": candidate["routing"][
                "normalized_entropy"
            ]["mean"]
            >= 0.5,
            "task_relation_exceeds_token_top2": candidate["routing"][
                "task_expert_mutual_information"
            ]["mean"]
            > baseline_task_mi,
        }
        assessments[candidate_id] = {
            "passed": all(checks.values()),
            "checks": checks,
            "paired_mean": paired["mean"],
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
        "selection_rule": "highest three-seed paired mean among fully eligible candidates",
        "assessments": assessments,
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite candidate aggregate: {args.output}")
    runs = []
    evidence = {}
    split_hashes = set()
    for root in args.run_roots:
        records, run_evidence, split_hash = validate_seed(
            root,
            expected_epochs=args.expected_epochs,
            expected_generation_count=args.expected_generation_count,
        )
        runs.append(records)
        evidence.update(run_evidence)
        split_hashes.add(split_hash)
    engineering_checks = {
        "all_seed_candidates_pass": all(
            record["passed"] for run in runs for record in run.values()
        ),
        "identical_train_calibration_split": len(split_hashes) == 1,
        "identical_parameter_counts": len(
            {
                record["initial_trainable_parameter_count"]
                for run in runs
                for record in run.values()
            }
        )
        == 1,
    }
    aggregate = aggregate_runs(runs)
    selection = select_candidate(aggregate)
    report = {
        "format_version": 1,
        "stage": "Stage 3 Revision 2 Train-only candidate aggregation",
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
        raise RuntimeError("Revision 2 candidate aggregation gate failed")


if __name__ == "__main__":
    main()
