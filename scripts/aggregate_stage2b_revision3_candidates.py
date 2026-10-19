#!/usr/bin/env python3
"""Audit Revision 3 candidates and apply the pre-registered selection rule."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.trainers.vision_language_trainer import has_alphanumeric_text

CANDIDATE_DIRECTORIES = {"R3-A": "r3_a", "R3-B": "r3_b", "R3-C": "r3_c"}
EXPECTED_BUCKETS = {
    f"{dataset}::task_{task_id}"
    for dataset in ("CDDM", "PlantExpertVQA")
    for task_id in range(6)
}
ERROR_PATTERNS = (
    re.compile(r"Traceback \(most recent call last\)"),
    re.compile(r"CUDA out of memory", re.IGNORECASE),
    re.compile(r"\bNCCL\b.*\b(?:error|fail(?:ed|ure)?)\b", re.IGNORECASE),
    re.compile(r"segmentation fault", re.IGNORECASE),
    re.compile(r"^\s*killed\s*$", re.IGNORECASE | re.MULTILINE),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--logs-root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--expected-lock-sha256", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def assert_finite(value: Any, location: str = "root") -> None:
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError(f"non-finite value at {location}: {value}")
        return
    if isinstance(value, dict):
        for key, nested in value.items():
            assert_finite(nested, f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            assert_finite(nested, f"{location}[{index}]")


def load_json(path: Path) -> Any:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"required Revision 3 artifact is missing: {path}")
    payload = json.loads(path.read_text())
    assert_finite(payload, str(path))
    return payload


def choose_candidate(
    records: dict[str, dict[str, Any]],
    configurations: dict[str, dict[str, Any]],
) -> str | None:
    """Select highest F1 and then apply the frozen near-tie efficiency order."""

    qualified = [name for name, record in records.items() if record["qualified"]]
    if not qualified:
        return None
    best_score = max(float(records[name]["macro_token_f1"]) for name in qualified)
    near_tied = [
        name
        for name in qualified
        if best_score - float(records[name]["macro_token_f1"]) < 1e-4
    ]
    return sorted(
        near_tied,
        key=lambda name: (
            int(configurations[name]["adapter_bottleneck"]),
            float(configurations[name]["adapter_lr"]),
            configurations[name]["language_objective"] != "standard",
            name,
        ),
    )[0]


def audit_lock(lock_path: Path, expected_sha256: str) -> dict[str, Any]:
    if sha256_file(lock_path) != expected_sha256:
        raise ValueError("Revision 3 candidate lock SHA mismatch")
    lock = load_json(lock_path)
    if lock.get("status") != "LOCKED_BEFORE_REVISION3_CANDIDATES":
        raise ValueError("Revision 3 candidate lock is not frozen")
    project_root = lock_path.resolve().parents[3]
    for entry in [*lock["inputs"], *lock["frozen_code"]]:
        path = (project_root / entry["path"]).resolve()
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Revision 3 frozen SHA mismatch: {path}")
    return lock


def audit_candidate(
    name: str,
    root: Path,
    log_path: Path,
    configuration: dict[str, Any],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    if not (root / "candidate_complete.marker").is_file():
        raise FileNotFoundError(f"candidate worker is incomplete: {name}")
    summary_path = root / "stage2b_revision3_summary.json"
    retention_path = root / "modality_retention.json"
    summary = load_json(summary_path)
    retention = load_json(retention_path)
    run_payload = load_json(root / "run_config.json")
    run_config = run_payload["run"]
    trainer_config = run_payload["trainer"]
    history = [
        json.loads(line)
        for line in (root / "history.jsonl").read_text().splitlines()
        if line
    ]
    assert_finite(history, str(root / "history.jsonl"))
    if [record["epoch"] for record in history] != list(range(5)):
        raise ValueError(f"candidate history is incomplete: {name}")
    if int(trainer_config["epochs"]) != 5 or not trainer_config["evaluate_final"]:
        raise ValueError(f"candidate trainer configuration mismatch: {name}")
    if summary["candidate_id"] != name or run_config["candidate_id"] != name:
        raise ValueError(f"candidate identity mismatch: {name}")
    if int(summary["seed"]) != 20260805 or int(run_config["seed"]) != 20260805:
        raise ValueError(f"candidate diagnostic seed mismatch: {name}")
    adapter = run_config["adapter"]
    if (
        int(adapter["bottleneck_dim"]) != int(configuration["adapter_bottleneck"])
        or float(adapter["learning_rate"]) != float(configuration["adapter_lr"])
        or run_config["language_objective"] != configuration["language_objective"]
    ):
        raise ValueError(f"candidate hyperparameter mismatch: {name}")
    if run_config["data"]["train_sample_count"] != 24000:
        raise ValueError(f"candidate train sample count mismatch: {name}")
    if run_config["data"]["development_sample_count"] != 2400:
        raise ValueError(f"candidate Development sample count mismatch: {name}")

    vlm = summary["vlm"]
    bucket_metrics = vlm["dataset_task_metrics"]
    buckets_complete = set(bucket_metrics) == EXPECTED_BUCKETS and all(
        int(metric["sample_count"]) == 200 for metric in bucket_metrics.values()
    )
    generation = load_json(root / "generation_samples.json")
    semantic_generation = len(generation) == 2400 and all(
        has_alphanumeric_text(str(record.get("prediction", "")))
        for record in generation
    )
    msi_cosine = float(
        retention["bigearthnet_development"]["representation_cosine"]["1"]["mean"]
    )
    hsi_cosine = float(
        retention["honghu_calibration"]["representation_cosine"]["2"]["mean"]
    )
    alignment_change = float(
        retention["bigearthnet_development"]["paired_rgb_msi_alignment"][
            "adapted_minus_baseline"
        ]
    )
    shared = summary["shared_visual_identity"]
    drift = summary["adapter_drift"]
    if not log_path.is_file() or log_path.stat().st_size == 0:
        raise FileNotFoundError(f"candidate log is missing: {log_path}")
    log = log_path.read_text(errors="replace")
    fatal_markers = [
        match.group(0)
        for pattern in ERROR_PATTERNS
        if (match := pattern.search(log)) is not None
    ]
    checks = {
        "msi_cosine_at_least_0_99999": msi_cosine
        >= float(thresholds["minimum_msi_cosine"]),
        "hsi_cosine_at_least_0_99999": hsi_cosine
        >= float(thresholds["minimum_hsi_cosine"]),
        "rgb_msi_alignment_drop_within_limit": alignment_change
        >= -float(thresholds["maximum_rgb_msi_alignment_drop"]),
        "macro_token_f1_at_least_0_720": float(vlm["macro_dataset_task_token_f1"])
        >= float(thresholds["minimum_macro_dataset_task_token_f1"]),
        "shared_visual_exact_identity": bool(shared["exact_identity"])
        and int(shared["trainable_parameter_count"]) == 0,
        "adapter_update_nonzero_and_finite": bool(
            drift["all_adapter_tensors_finite"]
        )
        and float(drift["absolute_l2_delta"]) > 0,
        "all_generations_semantically_nonempty": semantic_generation
        and float(vlm["nonempty_rate"])
        == float(thresholds["semantic_nonempty_rate"]),
        "all_twelve_buckets_complete": buckets_complete,
        "all_five_training_epochs_complete": log.count("batch=6000/6000") == 5,
        "no_fatal_log_marker": not fatal_markers,
        "sealed_test_not_consumed": not summary["sealed_test_consumed"]
        and not retention["sealed_test_consumed"],
    }
    return {
        "configuration": configuration,
        "macro_token_f1": float(vlm["macro_dataset_task_token_f1"]),
        "nonempty_rate": float(vlm["nonempty_rate"]),
        "msi_cosine": msi_cosine,
        "hsi_cosine": hsi_cosine,
        "rgb_msi_alignment_change": alignment_change,
        "adapter_absolute_l2_delta": float(drift["absolute_l2_delta"]),
        "checks": checks,
        "qualified": all(checks.values()),
        "checkpoint": summary["checkpoint"],
        "summary_sha256": sha256_file(summary_path),
        "retention_sha256": sha256_file(retention_path),
        "log_sha256": sha256_file(log_path),
        "fatal_markers": fatal_markers,
    }


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Stage 2B Revision 3 候选验收报告",
        "",
        f"- 合格候选数：`{report['qualified_candidate_count']}/3`",
        f"- 预注册选择：`{report['selected_candidate'] or 'NONE'}`",
        f"- 是否允许正式训练：`{report['formal_training_authorized']}`",
        "",
        "| Candidate | Token-F1 | MSI | HSI | Alignment Δ | Qualified |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name in CANDIDATE_DIRECTORIES:
        item = report["candidates"][name]
        lines.append(
            f"| {name} | {item['macro_token_f1']:.6f} | {item['msi_cosine']:.6f} | "
            f"{item['hsi_cosine']:.6f} | {item['rgb_msi_alignment_change']:+.6f} | "
            f"{'PASS' if item['qualified'] else 'FAIL'} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.output_json.exists() or args.output_markdown.exists():
        raise FileExistsError("Revision 3 candidate aggregate already exists")
    lock = audit_lock(args.lock, args.expected_lock_sha256)
    records = {
        name: audit_candidate(
            name,
            args.root / directory,
            args.logs_root / f"{directory}.log",
            lock["candidates"][name],
            lock["qualification"],
        )
        for name, directory in CANDIDATE_DIRECTORIES.items()
    }
    selected = choose_candidate(records, lock["candidates"])
    report = {
        "format_version": 1,
        "scope": "Stage 2B Revision 3 pre-registered candidate selection",
        "lock_sha256": args.expected_lock_sha256,
        "candidates": records,
        "qualified_candidate_count": sum(record["qualified"] for record in records.values()),
        "selected_candidate": selected,
        "formal_training_authorized": selected is not None,
        "sealed_test_consumed": False,
    }
    atomic_write_json(args.output_json, report)
    write_markdown(args.output_markdown, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
