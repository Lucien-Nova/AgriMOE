#!/usr/bin/env python3
"""Aggregate Revision 3 parent-based M0-M4 Stage 3 comparison runs."""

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
    "M0": "m0_dense_qwen",
    "M1": "m1_switch_style_top1",
    "M2": "m2_gshard_style_top2",
    "M3": "m3_task_concept_top2",
    "M4": "m4_agrimoe_semantic_top2",
}
PARENT_SHA256 = "3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--protocol", choices=("preflight", "formal"), required=True)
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


def bootstrap_mean_interval(values: list[float], seed: int = 20260804) -> list[float]:
    generator = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    indices = generator.integers(0, len(array), size=(10_000, len(array)))
    means = array[indices].mean(axis=1)
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def validate_run_root(
    root: Path,
    *,
    expected_epochs: int,
    expected_generation_count: int,
) -> tuple[dict[str, Any], dict[str, str]]:
    summary_path = root / "formal_seed_summary.json"
    if not summary_path.is_file():
        summary_path = root / "acceptance_summary.json"
    summary = json.loads(summary_path.read_text())
    by_mode = {result["mode"]: result for result in summary["results"]}
    if set(by_mode) != set(MODEL_MODES.values()):
        raise ValueError(f"Stage 3 comparison model set mismatch under {root}")
    evidence = {str(summary_path.resolve()): sha256_file(summary_path)}
    records: dict[str, Any] = {}
    data_order_hashes = set()
    for model_id, mode in MODEL_MODES.items():
        result = by_mode[mode]
        if result.get("data_order_sha256"):
            data_order_hashes.add(result["data_order_sha256"])
        transfer = result["stage2_transfer"]
        run_dir = root / mode
        run_config_path = run_dir / "run_config.json"
        history_path = run_dir / "history.jsonl"
        checkpoint_path = run_dir / "checkpoint_trainable.pt"
        run_config = json.loads(run_config_path.read_text())
        history = [json.loads(line) for line in history_path.read_text().splitlines()]
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        validation = result["validation"]
        finite_checkpoint = all(
            bool(torch.isfinite(tensor).all())
            for tensor in checkpoint["trainable_model"].values()
        )
        checks = {
            "parent_sha_matches": transfer["sha256"] == PARENT_SHA256,
            "parent_bridge_exact": transfer["exact_trainable_tensor_set"] is True,
            "parent_tensor_counts_match": transfer["bridge_tensor_count"] == 234
            and transfer["rgb_adapter_tensor_count"] == 6
            and transfer["unknown_tensor_count"] == 0,
            "sample_balanced_objective": run_config["run"]["language_objective"]
            == "sample-balanced",
            "rgb_overlay_enabled": run_config["run"]["rgb_adapter_policy"]
            == "frozen-rgb-only-lazy-cache-overlay-v1",
            "epoch_count_matches": len(history) == expected_epochs
            and checkpoint["next_epoch"] == expected_epochs,
            "checkpoint_finite": finite_checkpoint,
            "metrics_finite": all(
                math.isfinite(float(validation[name]))
                for name in ("loss", "token_f1", "rouge_l", "macro_dataset_task_token_f1")
            ),
            "generation_count_matches": validation["generation_sample_count"]
            == expected_generation_count,
            "generation_nonempty": validation["nonempty_rate"] == 1.0,
        }
        if model_id != "M0":
            checks["routing_present"] = "routing" in validation
            checks["experts_not_collapsed"] = (
                validation.get("routing", {}).get("normalized_entropy", 0.0) >= 0.5
            )
        records[model_id] = {
            "mode": mode,
            "checks": checks,
            "passed": all(checks.values()),
            "validation": validation,
            "reported_trainable_parameters": result.get(
                "initial_trainable_parameter_count",
                result.get("trainable_parameters"),
            ),
            "moe_layer_indices": result["moe_layer_indices"],
            "checkpoint_sha256": sha256_file(checkpoint_path),
        }
        for path in (run_config_path, history_path, checkpoint_path):
            evidence[str(path.resolve())] = sha256_file(path)
    if data_order_hashes and len(data_order_hashes) != 1:
        raise ValueError(f"M0-M4 data-order SHA mismatch under {root}")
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
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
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
        differences = [
            m4 - other
            for m4, other in zip(
                aggregate["M4"]["metrics"]["macro_dataset_task_token_f1"]["values"],
                aggregate[baseline]["metrics"]["macro_dataset_task_token_f1"]["values"],
            )
        ]
        aggregate[f"paired_M4_minus_{baseline}"] = {
            "values": differences,
            "mean": float(np.mean(differences)),
            "wins": sum(value > 0 for value in differences),
            "bootstrap_95_ci": bootstrap_mean_interval(differences),
        }
    return aggregate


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
        raise FileExistsError(f"refusing to overwrite comparison aggregate: {args.output}")
    if args.expected_epochs <= 0 or args.expected_generation_count <= 0:
        raise ValueError("expected budgets must be positive")
    expected_root_count = 1 if args.protocol == "preflight" else 3
    if len(args.run_roots) != expected_root_count:
        raise ValueError(f"{args.protocol} protocol requires {expected_root_count} run roots")
    runs = []
    evidence: dict[str, str] = {}
    for root in args.run_roots:
        records, run_evidence = validate_run_root(
            root,
            expected_epochs=args.expected_epochs,
            expected_generation_count=args.expected_generation_count,
        )
        runs.append(records)
        evidence.update(run_evidence)
    engineering_checks = {
        f"run_{index}_all_models_pass": all(record["passed"] for record in run.values())
        for index, run in enumerate(runs)
    }
    aggregate = aggregate_runs(runs)
    performance_gate = (
        assess_formal_gate(aggregate)
        if args.protocol == "formal"
        else {"passed": None, "evaluated": False, "reason": "preflight has no performance gate"}
    )
    report = {
        "format_version": 1,
        "protocol": args.protocol,
        "passed": all(engineering_checks.values())
        and (performance_gate["passed"] is not False),
        "engineering_checks": engineering_checks,
        "performance_gate": performance_gate,
        "runs": runs,
        "aggregate": aggregate,
        "evidence": evidence,
        "sealed_test_consumed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise RuntimeError("Stage 3 comparison aggregation gate failed")


if __name__ == "__main__":
    main()
