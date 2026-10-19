#!/usr/bin/env python3
"""Combine frozen UFT-v1 evaluations into one diagnostic-only summary."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


EXPECTED_SEEDS = (20260891, 20260892, 20260893)
TASK_NAMES = {
    "0": "visual_description",
    "1": "plant_identification",
    "2": "health_assessment",
    "3": "disease_identification",
    "4": "visual_symptom_analysis",
    "5": "diagnostic_reasoning",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cddm", type=Path, required=True)
    parser.add_argument("--plant", type=Path, required=True)
    parser.add_argument("--earthvqa", type=Path, required=True)
    parser.add_argument("--agmmu", type=Path, required=True)
    parser.add_argument("--agromind", type=Path, required=True)
    parser.add_argument("--spectral", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text())
    if not isinstance(report, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return report


def check_finite(value: Any, label: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            check_finite(child, f"{label}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            check_finite(child, f"{label}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite value at {label}: {value}")


def validate_retained_aggregate(report: dict[str, Any], label: str) -> None:
    if tuple(report.get("seeds", ())) != EXPECTED_SEEDS:
        raise ValueError(f"unexpected seeds in {label}: {report.get('seeds')}")
    if not report.get("complete"):
        raise ValueError(f"incomplete retained aggregate: {label}")
    if int(report.get("sample_count_per_seed", 0)) <= 0:
        raise ValueError(f"invalid sample count in {label}")
    check_finite(report.get("metrics", {}), f"{label}.metrics")


def retained_summary(report: dict[str, Any]) -> dict[str, Any]:
    per_task = {}
    for task_id, values in report.get("per_task", {}).items():
        per_task[TASK_NAMES.get(task_id, f"task_{task_id}")] = values

    macro_task = {}
    if per_task:
        metric_names = tuple(next(iter(per_task.values())).keys())
        for metric in metric_names:
            if metric == "count":
                continue
            means = [float(task[metric]["mean"]) for task in per_task.values()]
            macro_task[metric] = sum(means) / len(means)

    weakest_tasks = sorted(
        (
            {"task": task, "token_f1_mean": float(values["token_f1"]["mean"])}
            for task, values in per_task.items()
            if "token_f1" in values
        ),
        key=lambda item: item["token_f1_mean"],
    )
    return {
        "dataset": report["dataset"],
        "split": report["split"],
        "sample_count_per_seed": report["sample_count_per_seed"],
        "mean_loss": report["mean_loss"],
        "weighted_metrics": report["metrics"],
        "macro_task_metrics": macro_task,
        "per_task": per_task,
        "weakest_tasks_by_token_f1": weakest_tasks,
    }


def agromind_summary(report: dict[str, Any]) -> dict[str, Any]:
    if tuple(report.get("seeds", ())) != EXPECTED_SEEDS:
        raise ValueError("unexpected AgroMind seeds")
    overall = report.get("overall_weighted")
    if not isinstance(overall, dict):
        raise ValueError("AgroMind aggregate lacks overall_weighted")
    check_finite(overall, "agromind.overall_weighted")
    return overall


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite frozen diagnostic: {path}")
    # Write and fsync a temporary file before the atomic rename so the ready marker
    # cannot observe a truncated diagnostic after a host interruption.
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    input_paths = {
        "cddm": args.cddm,
        "plant": args.plant,
        "earthvqa": args.earthvqa,
        "agmmu": args.agmmu,
        "agromind": args.agromind,
        "spectral": args.spectral,
    }
    reports = {name: load_json(path) for name, path in input_paths.items()}
    for name in ("cddm", "plant", "earthvqa", "agmmu"):
        validate_retained_aggregate(reports[name], name)
    if tuple(reports["spectral"].get("seeds", ())) != EXPECTED_SEEDS:
        raise ValueError("unexpected spectral Holdout seeds")
    check_finite(reports["spectral"], "spectral")

    summary = {
        "format_version": 1,
        "scope": "UFT-v1 post-formal diagnostic summary",
        "status": "diagnostic_only_not_candidate_selection",
        "policy": {
            "all_inputs_are_frozen_evaluation_artifacts": True,
            "candidate_selection_allowed": False,
            "retraining_from_these_results_allowed": False,
            "seed_selection_allowed": False,
            "same_test_can_confirm_uft_r2": False,
            "next_required_gate": "UFT-R2 protocol review followed by new Calibration and new independent Holdout",
        },
        "input_artifacts": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in input_paths.items()
        },
        "results": {
            "cddm": retained_summary(reports["cddm"]),
            "plantexpertvqa": retained_summary(reports["plant"]),
            "earthvqa": retained_summary(reports["earthvqa"]),
            "agmmu": retained_summary(reports["agmmu"]),
            "agromind_single_image": agromind_summary(reports["agromind"]),
            "spectral_holdout": {
                "decision": reports["spectral"].get("decision"),
                "all_registered_checks_pass": reports["spectral"].get("all_registered_checks_pass"),
                "check_pass_counts": reports["spectral"].get("check_pass_counts"),
                "causal_statistics": reports["spectral"].get("causal_statistics"),
                "baseline_statistics": reports["spectral"].get("baseline_statistics"),
            },
        },
        "pre_result_hypothesis": {
            "registered_before_plant_results": True,
            "statement": (
                "PlantExpertVQA may remain limited by sparse UFT task coverage, answer-format mismatch, "
                "and long-tail agricultural entities; non-empty generation alone is not evidence of success."
            ),
            "required_follow_up": [
                "report weighted and macro-task generation metrics",
                "audit answer-format compliance without changing raw predictions",
                "use only Train/Calibration for UFT-R2 candidate selection",
            ],
        },
    }
    atomic_write_json(args.output, summary)
    print(json.dumps({"output": str(args.output), "sha256": sha256_file(args.output)}, indent=2))


if __name__ == "__main__":
    main()
