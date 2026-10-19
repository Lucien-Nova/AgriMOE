#!/usr/bin/env python3
"""Aggregate the locked three-seed Stage 3 Revision 2 Development comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

MODEL_MODES = {
    "M0": "r2_m0_dense_qwen",
    "M1": "r2_m1_switch_top1",
    "M2": "r2_m2_token_top2",
    "M3": "r2_m3_task_concept_top2",
    "M4": "r2_m4_agrimoe_c2_top2",
}
PARENT_SHA256 = "3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50"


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


def bootstrap_mean_interval(values: list[float], seed: int = 20260827) -> list[float]:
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
) -> tuple[dict[str, Any], dict[str, str]]:
    """Validate one Seed before any cross-Seed performance comparison."""

    summary_path = root / "formal_seed_summary.json"
    summary = json.loads(summary_path.read_text())
    if not summary.get("passed"):
        raise ValueError(f"formal Revision 2 Seed failed engineering checks: {root}")
    if summary.get("development_used") is not True:
        raise ValueError(f"formal Revision 2 Seed did not identify Development use: {root}")
    if summary.get("sealed_test_consumed") is not False:
        raise ValueError(f"formal Revision 2 Seed crossed the sealed Test boundary: {root}")
    by_id = {result["model_id"]: result for result in summary["results"]}
    if set(by_id) != set(MODEL_MODES):
        raise ValueError(f"formal Revision 2 model set mismatch: {root}")

    records: dict[str, Any] = {}
    evidence = {str(summary_path.resolve()): sha256_file(summary_path)}
    for model_id, mode in MODEL_MODES.items():
        result = by_id[model_id]
        if result["mode"] != mode:
            raise ValueError(f"formal Revision 2 mode mismatch for {model_id}: {root}")
        run_dir = root / mode
        run_config_path = run_dir / "run_config.json"
        history_path = run_dir / "history.jsonl"
        checkpoint_path = run_dir / "checkpoint_trainable.pt"
        run_config = json.loads(run_config_path.read_text())
        history = [json.loads(line) for line in history_path.read_text().splitlines()]
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        validation = result["validation"]
        transfer = result["stage2_transfer"]
        checks = {
            "parent_sha_matches": transfer["sha256"] == PARENT_SHA256,
            "parent_bridge_exact": transfer["exact_trainable_tensor_set"] is True,
            "sample_balanced_objective": run_config["run"]["language_objective"]
            == "sample-balanced",
            "epoch_count_matches": len(history) == expected_epochs
            and checkpoint["next_epoch"] == expected_epochs,
            "checkpoint_finite": all(
                bool(torch.isfinite(tensor).all())
                for tensor in checkpoint["trainable_model"].values()
            ),
            "metrics_finite": all(
                math.isfinite(float(validation[name]))
                for name in (
                    "loss",
                    "macro_dataset_task_token_f1",
                    "token_f1",
                    "rouge_l",
                )
            ),
            "generation_count_matches": validation["generation_sample_count"]
            == expected_generation_count,
            "generation_nonempty": validation["nonempty_rate"] == 1.0,
            "development_used": run_config["run"]["development_used"] is True,
            "sealed_test_not_used": run_config["run"]["sealed_test_consumed"]
            is False,
        }
        if model_id != "M0":
            checks["routing_present"] = "routing" in validation
            checks["experts_not_collapsed"] = validation.get("routing", {}).get(
                "normalized_entropy", 0.0
            ) >= 0.5
        if model_id == "M4":
            checks["frozen_candidate_is_c2"] = result["candidate_id"] == "C2"
        records[model_id] = {
            "mode": mode,
            "candidate_id": result["candidate_id"],
            "checks": checks,
            "passed": all(checks.values()),
            "validation": validation,
            "data_order_sha256": result["data_order_sha256"],
            "initial_trainable_parameter_count": result[
                "initial_trainable_parameter_count"
            ],
            "checkpoint_sha256": sha256_file(checkpoint_path),
        }
        for path in (run_config_path, history_path, checkpoint_path):
            evidence[str(path.resolve())] = sha256_file(path)

    if len({record["data_order_sha256"] for record in records.values()}) != 1:
        raise ValueError(f"formal Revision 2 data order differs across models: {root}")
    if len(
        {
            records[model_id]["initial_trainable_parameter_count"]
            for model_id in ("M1", "M2", "M3", "M4")
        }
    ) != 1:
        raise ValueError(f"formal Revision 2 M1-M4 parameter counts differ: {root}")
    return records, evidence


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    for model_id in MODEL_MODES:
        model_runs = [run[model_id] for run in runs]
        metrics = {}
        for metric in ("loss", "macro_dataset_task_token_f1", "token_f1", "rouge_l"):
            values = [float(run["validation"][metric]) for run in model_runs]
            metrics[metric] = {
                "values": values,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "bootstrap_95_ci": bootstrap_mean_interval(values),
            }
        routing = {}
        if model_id != "M0":
            for metric in (
                "normalized_entropy",
                "task_expert_mutual_information",
                "concept_expert_mutual_information",
            ):
                values = [
                    float(run["validation"]["routing"][metric]) for run in model_runs
                ]
                routing[metric] = {"values": values, "mean": float(np.mean(values))}
        aggregate[model_id] = {"metrics": metrics, "routing": routing}

    for baseline in ("M0", "M2"):
        m4_values = aggregate["M4"]["metrics"][
            "macro_dataset_task_token_f1"
        ]["values"]
        baseline_values = aggregate[baseline]["metrics"][
            "macro_dataset_task_token_f1"
        ]["values"]
        differences = [
            value - baseline_value
            for value, baseline_value in zip(m4_values, baseline_values)
        ]
        aggregate[f"paired_M4_minus_{baseline}"] = {
            "values": differences,
            "mean": float(np.mean(differences)),
            "wins": sum(value > 0 for value in differences),
            "bootstrap_95_ci": bootstrap_mean_interval(differences),
        }
    return aggregate


def aggregate_task_differences(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Report every M4-M2 task delta so macro averaging cannot hide regressions."""

    keys = set(runs[0]["M4"]["validation"]["dataset_task_metrics"])
    for run in runs:
        keys &= set(run["M4"]["validation"]["dataset_task_metrics"])
        keys &= set(run["M2"]["validation"]["dataset_task_metrics"])
    differences = {}
    for key in sorted(keys):
        values = [
            float(run["M4"]["validation"]["dataset_task_metrics"][key]["token_f1"])
            - float(run["M2"]["validation"]["dataset_task_metrics"][key]["token_f1"])
            for run in runs
        ]
        differences[key] = {
            "values": values,
            "mean": float(np.mean(values)),
            "wins": sum(value > 0 for value in values),
        }
    ordered = sorted(differences, key=lambda key: differences[key]["mean"])
    return {
        "all_m4_minus_m2": differences,
        "four_largest_regressions": ordered[:4],
        "four_largest_improvements": list(reversed(ordered[-4:])),
    }


def assess_formal_gate(aggregate: dict[str, Any]) -> dict[str, Any]:
    m4 = aggregate["M4"]
    m2 = aggregate["M2"]
    m4_m0 = aggregate["paired_M4_minus_M0"]
    m4_m2 = aggregate["paired_M4_minus_M2"]
    checks = {
        "m4_mean_beats_dense": m4_m0["mean"] > 0,
        "m4_mean_beats_token_top2": m4_m2["mean"] > 0,
        "m4_wins_at_least_two_seeds_vs_top2": m4_m2["wins"] >= 2,
        "m4_experts_do_not_collapse": m4["routing"]["normalized_entropy"]["mean"]
        >= 0.5,
        "m4_task_relation_exceeds_top2": m4["routing"][
            "task_expert_mutual_information"
        ]["mean"]
        > m2["routing"]["task_expert_mutual_information"]["mean"],
    }
    return {"passed": all(checks.values()), "checks": checks}


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite formal Revision 2 aggregate: {args.output}")
    if args.expected_epochs <= 0 or args.expected_generation_count <= 0:
        raise ValueError("formal Revision 2 expected budgets must be positive")

    runs = []
    evidence: dict[str, str] = {}
    for root in args.run_roots:
        records, run_evidence = validate_seed(
            root,
            expected_epochs=args.expected_epochs,
            expected_generation_count=args.expected_generation_count,
        )
        runs.append(records)
        evidence.update(run_evidence)
    engineering_checks = {
        f"seed_{index}_all_models_pass": all(
            record["passed"] for record in run.values()
        )
        for index, run in enumerate(runs)
    }
    aggregate = aggregate_runs(runs)
    performance_gate = assess_formal_gate(aggregate)
    report = {
        "format_version": 1,
        "stage": "Stage 3 Revision 2 formal Development aggregation",
        "passed": all(engineering_checks.values()) and performance_gate["passed"],
        "engineering_checks": engineering_checks,
        "performance_gate": performance_gate,
        "runs": runs,
        "aggregate": aggregate,
        "task_differences": aggregate_task_differences(runs),
        "evidence": evidence,
        "development_used": True,
        "sealed_test_consumed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise RuntimeError("Stage 3 Revision 2 formal Development gate failed")


if __name__ == "__main__":
    main()
