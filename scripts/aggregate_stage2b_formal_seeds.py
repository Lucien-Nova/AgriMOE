#!/usr/bin/env python3
"""Audit and aggregate the paired three-seed Stage 2B formal experiment."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

SEEDS = (20260802, 20260803, 20260804)
ARMS = ("joint", "frozen")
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
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--logs-root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--expected-lock-sha256", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def assert_finite_json(value: Any, location: str = "root") -> None:
    """Reject non-finite evidence while reporting its exact JSON location."""

    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError(f"non-finite scalar at {location}: {value}")
        return
    if isinstance(value, dict):
        for key, nested in value.items():
            assert_finite_json(nested, f"{location}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            assert_finite_json(nested, f"{location}[{index}]")


def metric_summary(values: list[float]) -> dict[str, Any]:
    if len(values) != len(SEEDS):
        raise ValueError("Stage 2B formal statistics require exactly three seeds")
    mean = statistics.mean(values)
    sample_std = statistics.stdev(values)
    margin = 4.303 * sample_std / math.sqrt(len(values))
    return {
        "values": values,
        "mean": mean,
        "sample_std": sample_std,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def select_median_seed(scores: dict[int, float]) -> int:
    """Select the median Joint Development run, never the best run."""

    if sorted(scores) != list(SEEDS):
        raise ValueError("median selection requires the registered three seeds")
    return sorted(scores, key=lambda seed: (scores[seed], seed))[1]


def evaluate_acceptance(records: dict[int, dict[str, Any]]) -> dict[str, bool]:
    """Apply every pre-registered gate to paired seed records."""

    if sorted(records) != list(SEEDS):
        raise ValueError("paired acceptance requires the registered three seeds")
    deltas = [
        records[seed]["joint_score"] - records[seed]["frozen_score"]
        for seed in SEEDS
    ]
    return {
        "all_six_runs_complete_and_valid": all(
            records[seed]["joint_valid"] and records[seed]["frozen_valid"]
            for seed in SEEDS
        ),
        "joint_minus_frozen_mean_strictly_positive": statistics.mean(deltas) > 0,
        "joint_minus_frozen_positive_in_at_least_two_seeds": sum(
            delta > 0 for delta in deltas
        )
        >= 2,
        "all_twelve_dataset_task_buckets_reported": all(
            records[seed]["all_buckets_valid"] for seed in SEEDS
        ),
        "all_joint_retention_gates_pass": all(
            records[seed]["retention_passed"] for seed in SEEDS
        ),
        "all_frozen_visual_drift_exactly_zero": all(
            records[seed]["frozen_drift_zero"] for seed in SEEDS
        ),
        "all_joint_visual_updates_nonzero_and_finite": all(
            records[seed]["joint_update_valid"] for seed in SEEDS
        ),
        "all_generation_outputs_semantically_nonempty": all(
            records[seed]["all_generation_outputs_nonempty"] for seed in SEEDS
        ),
        "sealed_test_not_consumed": all(
            not records[seed]["sealed_test_consumed"] for seed in SEEDS
        ),
    }


def _load_json(path: Path) -> Any:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"required artifact is missing or empty: {path}")
    payload = json.loads(path.read_text())
    assert_finite_json(payload, str(path))
    return payload


def _validate_tensor_tree(value: Any, location: str) -> None:
    if torch.is_tensor(value):
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"non-finite tensor at {location}")
        return
    if isinstance(value, dict):
        for key, nested in value.items():
            _validate_tensor_tree(nested, f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _validate_tensor_tree(nested, f"{location}[{index}]")


def _validate_checkpoint(path: Path, epochs: int) -> str:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"required checkpoint is missing: {path}")
    payload = torch.load(path, map_location="cpu")
    if int(payload.get("next_epoch", -1)) != epochs:
        raise ValueError(f"checkpoint epoch mismatch: {path}")
    state = payload.get("trainable_model")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"checkpoint has no trainable model state: {path}")
    _validate_tensor_tree(state, str(path))
    return sha256_file(path)


def _validate_attention(path: Path) -> str:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"attention snapshot is missing: {path}")
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"invalid attention snapshot: {path}")
    for key, value in payload.items():
        # RGB has no physical wavelength; NaN is the intentional metadata sentinel.
        if key != "token_wavelengths":
            _validate_tensor_tree(value, f"{path}.{key}")
    return sha256_file(path)


def _audit_lock(lock_path: Path, expected_sha256: str, project_root: Path) -> dict[str, Any]:
    if sha256_file(lock_path) != expected_sha256:
        raise ValueError("Stage 2B lock SHA-256 mismatch")
    lock = _load_json(lock_path)
    if lock.get("status") != "LOCKED_BEFORE_FORMAL_TRAINING":
        raise ValueError("Stage 2B machine lock is not frozen")
    for entry in [*lock["inputs"], *lock["frozen_code"]]:
        path = (project_root / entry["path"]).resolve()
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"frozen SHA-256 mismatch: {path}")
    return lock


def _expected_stage2a_sha(lock: dict[str, Any], seed: int) -> str:
    marker = f"seed_{seed}/full/checkpoint_trainable.pt"
    matches = [entry["sha256"] for entry in lock["inputs"] if marker in entry["path"]]
    if len(matches) != 1:
        raise ValueError(f"missing unique Stage 2A input for seed {seed}")
    return matches[0]


def _validate_log(path: Path) -> str:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"training log is missing: {path}")
    content = path.read_text(errors="replace")
    failures = [pattern.search(content) for pattern in ERROR_PATTERNS]
    matched = [failure.group(0) for failure in failures if failure]
    if matched:
        raise ValueError(f"fatal marker in {path}: {matched}")
    # Every registered epoch must finish its complete 6,000-batch training pass.
    if content.count("batch=6000/6000") != 3:
        raise ValueError(f"training log is incomplete: {path}")
    return sha256_file(path)


def _validate_run(
    run_root: Path,
    log_path: Path,
    arm: str,
    seed: int,
    lock: dict[str, Any],
) -> dict[str, Any]:
    training = lock["training"]
    epochs = int(training["epochs"])
    required_json = {
        name: _load_json(run_root / name)
        for name in (
            "run_config.json",
            "stage2_evaluation.json",
            "stage2b_summary.json",
            "visual_drift.json",
        )
    }
    run_config = required_json["run_config.json"]
    summary = required_json["stage2b_summary.json"]
    drift = required_json["visual_drift.json"]

    trainer = run_config["trainer"]
    run = run_config["run"]
    expected_trainer = {
        "epochs": epochs,
        "accumulation_steps": training["accumulation_steps"],
        "max_grad_norm": training["gradient_clip"],
        "generation_samples": training["development_per_dataset"] * 2,
        "max_new_tokens": training["max_new_tokens"],
        "evaluate_each_epoch": False,
        "evaluate_final": True,
    }
    if any(trainer.get(key) != value for key, value in expected_trainer.items()):
        raise ValueError(f"trainer configuration mismatch: seed={seed} arm={arm}")
    if run.get("arm") != arm or int(run.get("seed", -1)) != seed:
        raise ValueError(f"run identity mismatch: seed={seed} arm={arm}")
    if run["data"]["train_sample_count"] != training["train_per_dataset"] * 2:
        raise ValueError(f"training sample count mismatch: seed={seed} arm={arm}")
    if run["data"]["development_sample_count"] != training["development_per_dataset"] * 2:
        raise ValueError(f"Development sample count mismatch: seed={seed} arm={arm}")
    if run["inherited_stage2a"]["sha256"] != _expected_stage2a_sha(lock, seed):
        raise ValueError(f"Stage 2A inheritance mismatch: seed={seed} arm={arm}")

    history_path = run_root / "history.jsonl"
    history = [json.loads(line) for line in history_path.read_text().splitlines() if line]
    assert_finite_json(history, str(history_path))
    if [entry["epoch"] for entry in history] != list(range(epochs)):
        raise ValueError(f"three-epoch history is incomplete: seed={seed} arm={arm}")
    for epoch in range(1, epochs + 1):
        _validate_checkpoint(run_root / f"checkpoint_epoch_{epoch:03d}.pt", epoch)
    checkpoint_sha = _validate_checkpoint(run_root / "checkpoint_trainable.pt", epochs)
    if summary["checkpoint"]["sha256"] != checkpoint_sha:
        raise ValueError(f"summary checkpoint SHA mismatch: seed={seed} arm={arm}")
    attention_sha = _validate_attention(run_root / "attention_validation.pt")

    generation = _load_json(run_root / "generation_samples.json")
    expected_generation_count = training["development_per_dataset"] * 2
    if not isinstance(generation, list) or len(generation) != expected_generation_count:
        raise ValueError(f"generation count mismatch: seed={seed} arm={arm}")
    bucket_counts = Counter(
        f"{sample['dataset']}::task_{int(sample['task_id'])}" for sample in generation
    )
    expected_per_bucket = training["development_per_dataset"] // 6
    buckets_valid = set(bucket_counts) == EXPECTED_BUCKETS and all(
        count == expected_per_bucket for count in bucket_counts.values()
    )
    has_raw_empty_prediction = any(
        not str(sample.get("prediction", "")).strip() for sample in generation
    )
    if not buckets_valid:
        raise ValueError(f"generation bucket gate failed: seed={seed} arm={arm}")

    vlm = summary["vlm"]
    if set(vlm["dataset_task_metrics"]) != EXPECTED_BUCKETS:
        raise ValueError(f"summary bucket set mismatch: seed={seed} arm={arm}")
    if any(
        int(metric["sample_count"]) != expected_per_bucket
        for metric in vlm["dataset_task_metrics"].values()
    ):
        raise ValueError(f"summary bucket count mismatch: seed={seed} arm={arm}")
    if int(vlm["generation_sample_count"]) != expected_generation_count:
        raise ValueError(f"summary generation count mismatch: seed={seed} arm={arm}")
    # Trust the frozen scorer for semantic emptiness. For example, punctuation-only text is a
    # non-empty Python string but contains no normalized evaluation tokens.
    generation_outputs_nonempty = (
        not has_raw_empty_prediction and float(vlm["nonempty_rate"]) == 1.0
    )

    relative_drift = float(drift["relative_l2_delta"])
    max_drift = float(drift["max_absolute_delta"])
    finite_visual = bool(drift["all_visual_tensors_finite"])
    frozen_drift_zero = relative_drift == 0.0 and max_drift == 0.0
    joint_update_valid = finite_visual and relative_drift > 0.0 and max_drift > 0.0
    if arm == "frozen" and not frozen_drift_zero:
        raise ValueError(f"Frozen visual stack changed: seed={seed}")
    if arm == "joint" and not joint_update_valid:
        raise ValueError(f"Joint visual stack did not update safely: seed={seed}")

    sealed_test_consumed = bool(run.get("sealed_test_consumed")) or bool(
        summary.get("sealed_test_consumed")
    )
    return {
        "score": float(vlm["macro_dataset_task_token_f1"]),
        "loss": float(vlm["macro_dataset_task_loss"]),
        "all_buckets_valid": buckets_valid,
        "generation_outputs_nonempty": generation_outputs_nonempty,
        "frozen_drift_zero": frozen_drift_zero,
        "joint_update_valid": joint_update_valid,
        "sealed_test_consumed": sealed_test_consumed,
        "relative_l2_delta": relative_drift,
        "max_absolute_delta": max_drift,
        "checkpoint": str((run_root / "checkpoint_trainable.pt").resolve()),
        "checkpoint_sha256": checkpoint_sha,
        "attention_sha256": attention_sha,
        "summary_sha256": sha256_file(run_root / "stage2b_summary.json"),
        "log_sha256": _validate_log(log_path),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Stage 2B 正式三种子验收报告",
        "",
        f"- 总结论：{'通过' if report['passed'] else '未通过'}",
        f"- Joint-Frozen 平均 Token-F1：`{report['paired_delta']['mean']:+.6f}`",
        f"- 正差值 Seed 数：`{report['positive_seed_count']}/3`",
        f"- 后续 checkpoint Seed：`{report['selection']['seed']}`",
        "",
        "## 配对结果",
        "",
        "| Seed | Joint | Frozen | Joint-Frozen | Retention |",
        "|---:|---:|---:|---:|---|",
    ]
    for seed in SEEDS:
        item = report["seeds"][str(seed)]
        lines.append(
            f"| {seed} | {item['joint']['score']:.6f} | {item['frozen']['score']:.6f} | "
            f"{item['delta']:+.6f} | {'PASS' if item['retention']['passed'] else 'FAIL'} |"
        )
    lines.extend(["", "## 验收门", ""])
    lines.extend(
        f"- {'PASS' if passed else 'FAIL'}：`{name}`"
        for name, passed in report["checks"].items()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.output_json.exists() or args.output_markdown.exists():
        raise FileExistsError("Stage 2B formal aggregate output already exists")
    project_root = args.project_root.resolve()
    lock = _audit_lock(args.lock.resolve(), args.expected_lock_sha256, project_root)
    records: dict[int, dict[str, Any]] = {}
    report_seeds: dict[str, Any] = {}

    for seed in SEEDS:
        seed_root = args.runs_root / f"seed_{seed}"
        if not (seed_root / "formal_worker_complete.marker").is_file():
            raise FileNotFoundError(f"formal worker is incomplete: seed={seed}")
        arm_records = {
            arm: _validate_run(
                seed_root / arm,
                args.logs_root / f"seed_{seed}" / f"{arm}.log",
                arm,
                seed,
                lock,
            )
            for arm in ARMS
        }
        retention = _load_json(seed_root / "joint" / "spectral_retention.json")
        if retention.get("sealed_test_consumed"):
            raise ValueError(f"sealed Test was consumed by retention probe: seed={seed}")
        if not all(retention["checks"].values()):
            retention_passed = False
        else:
            retention_passed = bool(retention["passed"])
        records[seed] = {
            "joint_score": arm_records["joint"]["score"],
            "frozen_score": arm_records["frozen"]["score"],
            "joint_valid": True,
            "frozen_valid": True,
            "all_buckets_valid": all(
                arm_records[arm]["all_buckets_valid"] for arm in ARMS
            ),
            "all_generation_outputs_nonempty": all(
                arm_records[arm]["generation_outputs_nonempty"] for arm in ARMS
            ),
            "retention_passed": retention_passed,
            "frozen_drift_zero": arm_records["frozen"]["frozen_drift_zero"],
            "joint_update_valid": arm_records["joint"]["joint_update_valid"],
            "sealed_test_consumed": any(
                arm_records[arm]["sealed_test_consumed"] for arm in ARMS
            ),
        }
        report_seeds[str(seed)] = {
            **arm_records,
            "delta": arm_records["joint"]["score"] - arm_records["frozen"]["score"],
            "retention": {
                "passed": retention_passed,
                "sha256": sha256_file(seed_root / "joint" / "spectral_retention.json"),
                "msi_cosine": retention["bigearthnet_development"][
                    "representation_cosine"
                ]["1"]["mean"],
                "hsi_cosine": retention["honghu_calibration"][
                    "representation_cosine"
                ]["2"]["mean"],
                "rgb_msi_alignment_change": retention["bigearthnet_development"][
                    "paired_rgb_msi_alignment"
                ]["adapted_minus_baseline"],
            },
        }

    checks = evaluate_acceptance(records)
    joint_scores = {seed: records[seed]["joint_score"] for seed in SEEDS}
    frozen_scores = {seed: records[seed]["frozen_score"] for seed in SEEDS}
    deltas = [joint_scores[seed] - frozen_scores[seed] for seed in SEEDS]
    passed = all(checks.values())
    selected_seed = select_median_seed(joint_scores) if passed else 20260804
    if passed:
        selection_path = report_seeds[str(selected_seed)]["joint"]["checkpoint"]
        selection_sha = report_seeds[str(selected_seed)]["joint"]["checkpoint_sha256"]
        selection_source = "Stage 2B Joint median Development seed"
    else:
        selection_path = str(
            (
                project_root
                / "outputs/stage2_formal_v1/formal_stage2a/runs/full/"
                "seed_20260804/full/checkpoint_trainable.pt"
            ).resolve()
        )
        selection_sha = _expected_stage2a_sha(lock, 20260804)
        selection_source = "Stage 2A Full median seed fallback"

    report = {
        "format_version": 1,
        "scope": "Stage 2B formal paired three-seed Development acceptance",
        "lock_sha256": args.expected_lock_sha256,
        "seeds": report_seeds,
        "joint_metric": metric_summary([joint_scores[seed] for seed in SEEDS]),
        "frozen_metric": metric_summary([frozen_scores[seed] for seed in SEEDS]),
        "paired_delta": metric_summary(deltas),
        "positive_seed_count": sum(delta > 0 for delta in deltas),
        "checks": checks,
        "selection": {
            "source": selection_source,
            "seed": selected_seed,
            "checkpoint": selection_path,
            "checkpoint_sha256": selection_sha,
        },
        "sealed_test_consumed": False,
        "passed": passed,
    }
    atomic_write_json(args.output_json, report)
    _write_markdown(args.output_markdown, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
