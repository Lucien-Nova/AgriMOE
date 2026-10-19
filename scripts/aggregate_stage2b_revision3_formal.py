#!/usr/bin/env python3
"""Audit and aggregate the paired three-seed Stage 2B Revision 3 formal experiment."""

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
from agrimoe.trainers.vision_language_trainer import has_alphanumeric_text

SEEDS = (20260802, 20260803, 20260804)
ARMS = ("isolated", "frozen")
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
        raise FileNotFoundError(f"required formal artifact is missing: {path}")
    payload = json.loads(path.read_text())
    assert_finite(payload, str(path))
    return payload


def metric_summary(values: list[float]) -> dict[str, Any]:
    if len(values) != len(SEEDS):
        raise ValueError("formal statistics require exactly three seeds")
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
    """Select the median Isolated Development run, never the best run."""

    if sorted(scores) != list(SEEDS):
        raise ValueError("median selection requires all registered seeds")
    return sorted(scores, key=lambda seed: (scores[seed], seed))[1]


def evaluate_acceptance(records: dict[int, dict[str, Any]]) -> dict[str, bool]:
    if sorted(records) != list(SEEDS):
        raise ValueError("paired acceptance requires all registered seeds")
    deltas = [records[seed]["delta"] for seed in SEEDS]
    return {
        "all_six_runs_complete_and_valid": all(
            records[seed][f"{arm}_valid"] for seed in SEEDS for arm in ARMS
        ),
        "isolated_minus_frozen_mean_strictly_positive": statistics.mean(deltas) > 0,
        "isolated_minus_frozen_positive_in_at_least_two_seeds": sum(
            delta > 0 for delta in deltas
        )
        >= 2,
        "all_isolated_retention_gates_pass": all(
            records[seed]["retention_passed"] for seed in SEEDS
        ),
        "all_shared_visual_states_exactly_unchanged": all(
            records[seed][f"{arm}_shared_identity"]
            for seed in SEEDS
            for arm in ARMS
        ),
        "all_frozen_adapter_drifts_exactly_zero": all(
            records[seed]["frozen_adapter_zero"] for seed in SEEDS
        ),
        "all_isolated_adapter_updates_nonzero_and_finite": all(
            records[seed]["isolated_adapter_update"] for seed in SEEDS
        ),
        "all_twelve_dataset_task_buckets_reported": all(
            records[seed][f"{arm}_buckets_complete"]
            for seed in SEEDS
            for arm in ARMS
        ),
        "all_generation_outputs_semantically_nonempty": all(
            records[seed][f"{arm}_generation_nonempty"]
            for seed in SEEDS
            for arm in ARMS
        ),
        "sealed_test_not_consumed": all(
            not records[seed]["sealed_test_consumed"] for seed in SEEDS
        ),
    }


def validate_checkpoint(path: Path) -> str:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"formal checkpoint is missing: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if int(payload.get("next_epoch", -1)) != 5:
        raise ValueError(f"formal checkpoint epoch mismatch: {path}")
    state = payload.get("trainable_model")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"formal checkpoint has no trainable state: {path}")
    for name, value in state.items():
        if torch.is_tensor(value) and value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"non-finite checkpoint tensor: {path}:{name}")
    return sha256_file(path)


def validate_log(path: Path) -> str:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"formal log is missing: {path}")
    content = path.read_text(errors="replace")
    fatal = [
        match.group(0)
        for pattern in ERROR_PATTERNS
        if (match := pattern.search(content)) is not None
    ]
    if fatal:
        raise ValueError(f"fatal marker in {path}: {fatal}")
    if content.count("batch=6000/6000") != 5:
        raise ValueError(f"formal training log is incomplete: {path}")
    return sha256_file(path)


def audit_lock(
    lock_path: Path, expected_sha256: str, project_root: Path
) -> dict[str, Any]:
    if sha256_file(lock_path) != expected_sha256:
        raise ValueError("Revision 3 formal lock SHA mismatch")
    lock = load_json(lock_path)
    if lock.get("status") != "LOCKED_BEFORE_REVISION3_FORMAL":
        raise ValueError("Revision 3 formal lock is not frozen")
    for entry in [*lock["inputs"], *lock["frozen_code"]]:
        path = (project_root / entry["path"]).resolve()
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Revision 3 formal SHA mismatch: {path}")
    return lock


def expected_stage2a_sha(lock: dict[str, Any], seed: int) -> str:
    marker = f"seed_{seed}/full/checkpoint_trainable.pt"
    matches = [entry["sha256"] for entry in lock["inputs"] if marker in entry["path"]]
    if len(matches) != 1:
        raise ValueError(f"missing unique Stage 2A input for seed {seed}")
    return matches[0]


def validate_run(
    run_root: Path,
    log_path: Path,
    arm: str,
    seed: int,
    lock: dict[str, Any],
) -> dict[str, Any]:
    summary_path = run_root / "stage2b_revision3_summary.json"
    summary = load_json(summary_path)
    run_payload = load_json(run_root / "run_config.json")
    run_config = run_payload["run"]
    trainer_config = run_payload["trainer"]
    if (
        int(trainer_config["epochs"]) != 5
        or int(trainer_config["generation_samples"]) != 2400
        or int(trainer_config["max_new_tokens"]) != 48
        or trainer_config["evaluate_each_epoch"]
        or not trainer_config["evaluate_final"]
    ):
        raise ValueError(f"formal trainer mismatch: seed={seed} arm={arm}")
    if (
        run_config["arm"] != arm
        or int(run_config["seed"]) != seed
        or run_config["candidate_id"] != "R3-C-FORMAL"
        or run_config["language_objective"] != "sample-balanced"
    ):
        raise ValueError(f"formal run identity mismatch: seed={seed} arm={arm}")
    adapter = run_config["adapter"]
    if (
        int(adapter["bottleneck_dim"]) != 128
        or float(adapter["learning_rate"]) != 5e-4
        or float(adapter["residual_scale"]) != 0.1
    ):
        raise ValueError(f"formal adapter mismatch: seed={seed} arm={arm}")
    if run_config["data"]["train_sample_count"] != 24000:
        raise ValueError(f"formal training count mismatch: seed={seed} arm={arm}")
    if run_config["data"]["development_sample_count"] != 2400:
        raise ValueError(f"formal Development count mismatch: seed={seed} arm={arm}")
    if run_config["inherited_stage2a"]["sha256"] != expected_stage2a_sha(lock, seed):
        raise ValueError(f"formal Stage 2A inheritance mismatch: seed={seed} arm={arm}")

    history = [
        json.loads(line)
        for line in (run_root / "history.jsonl").read_text().splitlines()
        if line
    ]
    assert_finite(history, str(run_root / "history.jsonl"))
    if [record["epoch"] for record in history] != list(range(5)):
        raise ValueError(f"formal history mismatch: seed={seed} arm={arm}")
    for epoch in range(1, 6):
        validate_checkpoint(run_root / f"checkpoint_epoch_{epoch:03d}.pt")
    checkpoint_sha = validate_checkpoint(run_root / "checkpoint_trainable.pt")
    if summary["checkpoint"]["sha256"] != checkpoint_sha:
        raise ValueError(f"formal checkpoint SHA mismatch: seed={seed} arm={arm}")
    for required in ("stage2_evaluation.json", "attention_validation.pt"):
        path = run_root / required
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"formal artifact is missing: {path}")

    generation = load_json(run_root / "generation_samples.json")
    if not isinstance(generation, list) or len(generation) != 2400:
        raise ValueError(f"formal generation count mismatch: seed={seed} arm={arm}")
    bucket_counts = Counter(
        f"{sample['dataset']}::task_{int(sample['task_id'])}" for sample in generation
    )
    buckets_complete = set(bucket_counts) == EXPECTED_BUCKETS and all(
        count == 200 for count in bucket_counts.values()
    )
    generation_nonempty = all(
        has_alphanumeric_text(str(sample.get("prediction", "")))
        for sample in generation
    )
    shared = summary["shared_visual_identity"]
    drift = summary["adapter_drift"]
    shared_identity = bool(shared["exact_identity"]) and int(
        shared["trainable_parameter_count"]
    ) == 0
    adapter_update = bool(drift["all_adapter_tensors_finite"]) and float(
        drift["absolute_l2_delta"]
    ) > 0
    adapter_zero = (
        bool(drift["all_adapter_tensors_finite"])
        and float(drift["absolute_l2_delta"]) == 0
        and float(drift["max_absolute_delta"]) == 0
    )
    return {
        "score": float(summary["vlm"]["macro_dataset_task_token_f1"]),
        "loss": float(summary["vlm"]["macro_dataset_task_loss"]),
        "buckets_complete": buckets_complete,
        "generation_nonempty": generation_nonempty
        and float(summary["vlm"]["nonempty_rate"]) == 1.0,
        "shared_identity": shared_identity,
        "adapter_update": adapter_update,
        "adapter_zero": adapter_zero,
        "adapter_absolute_l2_delta": float(drift["absolute_l2_delta"]),
        "checkpoint_sha256": checkpoint_sha,
        "summary_sha256": sha256_file(summary_path),
        "log_sha256": validate_log(log_path),
        "sealed_test_consumed": bool(summary["sealed_test_consumed"]),
    }


def validate_retention(path: Path) -> dict[str, Any]:
    report = load_json(path)
    msi = float(report["bigearthnet_development"]["representation_cosine"]["1"]["mean"])
    hsi = float(report["honghu_calibration"]["representation_cosine"]["2"]["mean"])
    alignment = float(
        report["bigearthnet_development"]["paired_rgb_msi_alignment"][
            "adapted_minus_baseline"
        ]
    )
    passed = (
        bool(report["passed"])
        and msi >= 0.99999
        and hsi >= 0.99999
        and alignment >= -0.05
        and not report["sealed_test_consumed"]
    )
    return {
        "passed": passed,
        "msi_cosine": msi,
        "hsi_cosine": hsi,
        "rgb_msi_alignment_change": alignment,
        "sha256": sha256_file(path),
    }


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Stage 2B Revision 3 正式三 Seed 配对验收",
        "",
        f"- Isolated mean Token-F1：`{report['isolated_metric']['mean']:.6f}`",
        f"- Frozen mean Token-F1：`{report['frozen_metric']['mean']:.6f}`",
        f"- 配对平均增益：`{report['paired_delta']['mean']:+.6f}`",
        f"- 正增益 Seed：`{report['positive_seed_count']}/3`",
        f"- 正式验收：`{'PASS' if report['passed'] else 'FAIL'}`",
        "",
        "| Seed | Isolated | Frozen | Delta | MSI | HSI |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        item = report["seeds"][str(seed)]
        lines.append(
            f"| {seed} | {item['isolated']['score']:.6f} | "
            f"{item['frozen']['score']:.6f} | {item['delta']:+.6f} | "
            f"{item['retention']['msi_cosine']:.6f} | "
            f"{item['retention']['hsi_cosine']:.6f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.output_json.exists() or args.output_markdown.exists():
        raise FileExistsError("Revision 3 formal aggregate already exists")
    project_root = args.project_root.resolve()
    lock = audit_lock(args.lock, args.expected_lock_sha256, project_root)
    records: dict[int, dict[str, Any]] = {}
    seed_payload: dict[str, Any] = {}
    for seed in SEEDS:
        run_records = {
            arm: validate_run(
                args.runs_root / f"seed_{seed}" / arm,
                args.logs_root / f"seed_{seed}" / f"{arm}.log",
                arm,
                seed,
                lock,
            )
            for arm in ARMS
        }
        retention = validate_retention(
            args.runs_root / f"seed_{seed}" / "isolated" / "modality_retention.json"
        )
        delta = run_records["isolated"]["score"] - run_records["frozen"]["score"]
        records[seed] = {
            "isolated_valid": True,
            "frozen_valid": True,
            "delta": delta,
            "retention_passed": retention["passed"],
            "isolated_shared_identity": run_records["isolated"]["shared_identity"],
            "frozen_shared_identity": run_records["frozen"]["shared_identity"],
            "isolated_adapter_update": run_records["isolated"]["adapter_update"],
            "frozen_adapter_zero": run_records["frozen"]["adapter_zero"],
            "isolated_buckets_complete": run_records["isolated"]["buckets_complete"],
            "frozen_buckets_complete": run_records["frozen"]["buckets_complete"],
            "isolated_generation_nonempty": run_records["isolated"]["generation_nonempty"],
            "frozen_generation_nonempty": run_records["frozen"]["generation_nonempty"],
            "sealed_test_consumed": run_records["isolated"]["sealed_test_consumed"]
            or run_records["frozen"]["sealed_test_consumed"],
        }
        seed_payload[str(seed)] = {
            "isolated": run_records["isolated"],
            "frozen": run_records["frozen"],
            "delta": delta,
            "retention": retention,
        }

    isolated_scores = [seed_payload[str(seed)]["isolated"]["score"] for seed in SEEDS]
    frozen_scores = [seed_payload[str(seed)]["frozen"]["score"] for seed in SEEDS]
    deltas = [seed_payload[str(seed)]["delta"] for seed in SEEDS]
    checks = evaluate_acceptance(records)
    report = {
        "format_version": 1,
        "scope": "Stage 2B Revision 3 paired three-seed Development acceptance",
        "lock_sha256": args.expected_lock_sha256,
        "selected_candidate": "R3-C",
        "seeds": seed_payload,
        "isolated_metric": metric_summary(isolated_scores),
        "frozen_metric": metric_summary(frozen_scores),
        "paired_delta": metric_summary(deltas),
        "positive_seed_count": sum(delta > 0 for delta in deltas),
        "checks": checks,
        "median_isolated_seed": select_median_seed(
            {seed: seed_payload[str(seed)]["isolated"]["score"] for seed in SEEDS}
        ),
        "sealed_test_consumed": False,
        "passed": all(checks.values()),
    }
    atomic_write_json(args.output_json, report)
    write_markdown(args.output_markdown, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
