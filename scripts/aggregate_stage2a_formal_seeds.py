#!/usr/bin/env python3
"""Audit and aggregate the frozen Stage 2A six-configuration, three-seed runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

MODES = ("fixed", "task", "concept", "no-task", "no-concept", "full")
DATASETS = ("CDDM", "PlantExpertVQA")
TASK_IDS = tuple(range(6))
ERROR_PATTERNS = (
    re.compile(r"Traceback \(most recent call last\)"),
    re.compile(r"CUDA out of memory", re.IGNORECASE),
    re.compile(r"\bout of memory\b", re.IGNORECASE),
    re.compile(r"\bNCCL\b.*\b(?:error|fail(?:ed|ure)?)\b", re.IGNORECASE),
    re.compile(r"\b(?:nan|[+-]?inf(?:inity)?)\b", re.IGNORECASE),
    re.compile(r"segmentation fault", re.IGNORECASE),
    re.compile(r"^\s*killed\s*$", re.IGNORECASE | re.MULTILINE),
)
LOG_BATCH_PATTERN = re.compile(
    r"vlm epoch=(\d+) batch=(\d+)/(\d+) loss=([^\s]+)"
)
ISO_TIMESTAMP_PATTERN = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}"
)
POST_REGISTRATION_MARKER = "\n### 9.9 Stage 2A 正式三 Seed 验收结果".encode()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--logs-root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--cache-audit", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    parser.add_argument("--expected-lock-sha256")
    return parser.parse_args()


def assert_finite_json(value: Any, location: str = "root") -> None:
    """Reject non-finite numeric evidence while preserving its exact JSON location."""

    if isinstance(value, bool) or value is None or isinstance(value, str):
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


def find_log_failures(content: str) -> list[str]:
    """Return real fatal markers without confusing the normal INFO level with Inf."""

    failures = []
    for pattern in ERROR_PATTERNS:
        match = pattern.search(content)
        if match:
            failures.append(match.group(0))
    return failures


def metric_summary(values: list[float]) -> dict[str, Any]:
    if len(values) != 3:
        raise ValueError("formal Stage 2A summaries require exactly three values")
    return {
        "values": values,
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values),
    }


def evaluate_gate(
    scores: dict[str, dict[int, float]],
    full_query_separations: dict[int, float],
    artifacts_complete: bool,
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Apply only the frozen Development gates, without selecting favorable tasks or seeds."""

    seeds = sorted(scores["full"])
    if len(seeds) != 3 or any(sorted(scores[mode]) != seeds for mode in MODES):
        raise ValueError("all six Stage 2A modes must contain the same three seeds")
    deltas = {
        baseline: {
            seed: scores["full"][seed] - scores[baseline][seed] for seed in seeds
        }
        for baseline in ("fixed", "no-task", "no-concept")
    }
    summaries = {
        baseline: metric_summary([deltas[baseline][seed] for seed in seeds])
        for baseline in deltas
    }
    checks = {
        "all_artifacts_and_numeric_values_valid": artifacts_complete,
        "fixed_all_seeds_finite": all(
            math.isfinite(scores["fixed"][seed]) for seed in seeds
        ),
        "full_minus_fixed_mean_positive": summaries["fixed"]["mean"] > 0,
        "full_minus_fixed_positive_in_at_least_two_seeds": sum(
            deltas["fixed"][seed] > 0 for seed in seeds
        )
        >= 2,
        "full_minus_no_task_mean_positive": summaries["no-task"]["mean"] > 0,
        "full_minus_no_concept_mean_positive": summaries["no-concept"]["mean"] > 0,
        "full_query_separation_nontrivial_in_all_seeds": all(
            abs(full_query_separations[seed]) > 1e-4 for seed in seeds
        ),
        "all_modes_seeds_and_dataset_task_buckets_reported": all(
            len(scores[mode]) == 3 for mode in MODES
        ),
    }
    return checks, {
        baseline: {
            "by_seed": {str(seed): deltas[baseline][seed] for seed in seeds},
            **summaries[baseline],
        }
        for baseline in deltas
    }


def select_median_seed(full_scores: dict[int, float]) -> int:
    """Select the pre-registered median Development run, never the best run."""

    if len(full_scores) != 3:
        raise ValueError("median checkpoint selection requires exactly three Full seeds")
    return sorted(full_scores, key=lambda seed: (full_scores[seed], seed))[1]


def _load_json(path: Path) -> Any:
    payload = json.loads(path.read_text())
    assert_finite_json(payload, str(path))
    return payload


def _relative(path: Path, project_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except ValueError:
        return str(path.resolve())


def _assert_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"required non-empty artifact is missing: {path}")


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


def _validate_checkpoint(path: Path, expected_next_epoch: int) -> str:
    _assert_file(path)
    payload = torch.load(path, map_location="cpu")
    if set(payload) != {"trainable_model", "next_epoch"}:
        raise ValueError(f"unexpected checkpoint payload keys: {path}")
    if int(payload["next_epoch"]) != expected_next_epoch:
        raise ValueError(f"checkpoint epoch mismatch: {path}")
    state = payload["trainable_model"]
    if not isinstance(state, dict) or not state:
        raise ValueError(f"empty trainable state: {path}")
    _validate_tensor_tree(state, str(path))
    return sha256_file(path)


def _validate_attention(path: Path, rgb_only: bool) -> str:
    _assert_file(path)
    payload = torch.load(path, map_location="cpu")
    expected = {
        "cross_attention",
        "modality_attention",
        "band_attention",
        "token_wavelengths",
        "query_type_mask",
        "sample_ids",
    }
    if not isinstance(payload, dict) or set(payload) != expected:
        raise ValueError(f"unexpected attention snapshot structure: {path}")
    wavelengths = payload["token_wavelengths"]
    if rgb_only:
        # RGB tokens have no physical wavelength, so Stage 1 deliberately stores an all-NaN
        # wavelength mask. This metadata sentinel is not a numerical model output.
        if not torch.is_tensor(wavelengths) or not torch.isnan(wavelengths).all():
            raise ValueError(f"RGB attention snapshot has an invalid wavelength mask: {path}")
    elif torch.is_tensor(wavelengths) and torch.isinf(wavelengths).any():
        raise ValueError(f"infinite wavelength metadata found: {path}")
    for key, value in payload.items():
        if key != "token_wavelengths":
            _validate_tensor_tree(value, f"{path}.{key}")
    return sha256_file(path)


def _expected_provenance_shas(lock: dict[str, Any]) -> dict[str, str]:
    inputs = lock["inputs"]
    expected = {
        "stage1_checkpoint": inputs["stage1_checkpoint"]["sha256"],
        "dofa_checkpoint": inputs["dofa_checkpoint"]["sha256"],
    }
    expected.update(
        {Path(item["path"]).name: item["sha256"] for item in inputs["qwen_shards"]}
    )
    expected.update(
        {Path(item["path"]).name: item["sha256"] for item in inputs["source_annotations"]}
    )
    return expected


def _actual_provenance_shas(run_config: dict[str, Any]) -> dict[str, str]:
    provenance = run_config["run"]["input_provenance"]
    actual = {
        "stage1_checkpoint": provenance["stage1_checkpoint"]["sha256"],
        "dofa_checkpoint": provenance["dofa_checkpoint"]["sha256"],
    }
    actual.update(
        {Path(item["path"]).name: item["sha256"] for item in provenance["qwen_model"]["files"]}
    )
    actual.update(
        {
            Path(item["path"]).name: item["sha256"]
            for item in provenance["source_annotations"].values()
        }
    )
    return actual


def _validate_run_config(
    run_config: dict[str, Any],
    mode: str,
    query_entry: dict[str, Any],
    lock: dict[str, Any],
) -> None:
    trainer = run_config["trainer"]
    run = run_config["run"]
    training = lock["training"]
    if run["query_mode"] != mode or run["query_config"] != query_entry["path"]:
        raise ValueError(f"query identity mismatch for mode {mode}")
    expected_trainer = {
        "epochs": training["epochs"],
        "max_grad_norm": training["gradient_clip"],
        "generation_samples": lock["cache"]["expected_development_sample_count"],
        "evaluate_each_epoch": False,
        "evaluate_final": True,
    }
    if any(trainer.get(key) != value for key, value in expected_trainer.items()):
        raise ValueError(f"trainer budget mismatch for mode {mode}")
    selection = run["input_provenance"]["selection"]
    expected_selection = {
        "train_per_dataset": training["train_per_dataset"],
        "val_per_dataset": training["development_per_dataset"],
        "eligibility_policy": training["eligibility_policy"],
    }
    if any(selection.get(key) != value for key, value in expected_selection.items()):
        raise ValueError(f"data-selection budget mismatch for mode {mode}")
    actual_shas = _actual_provenance_shas(run_config)
    for name, expected_sha in _expected_provenance_shas(lock).items():
        if actual_shas.get(name) != expected_sha:
            raise ValueError(f"input SHA mismatch for {mode}: {name}")
    if not run.get("full_development_generation") or not run.get("evaluate_final_only"):
        raise ValueError(f"formal evaluation policy mismatch for mode {mode}")


def _validate_history(path: Path, epochs: int, expected_generation_count: int) -> dict[str, Any]:
    _assert_file(path)
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert_finite_json(records, str(path))
    if len(records) != epochs or [record["epoch"] for record in records] != list(range(epochs)):
        raise ValueError(f"incomplete epoch history: {path}")
    if any(record["val"] != {"deferred": True} for record in records[:-1]):
        raise ValueError(f"unexpected intermediate Development evaluation: {path}")
    final = records[-1]["val"]
    if final.get("generation_sample_count") != expected_generation_count:
        raise ValueError(f"final Development generation count mismatch: {path}")
    return {"records": records, "sha256": sha256_file(path)}


def _validate_generation_and_buckets(
    path: Path,
    bucket_metrics: dict[str, Any],
    expected_generation_count: int,
) -> str:
    samples = _load_json(path)
    if not isinstance(samples, list) or len(samples) != expected_generation_count:
        raise ValueError(f"generation sample count mismatch: {path}")
    expected_counts = {
        f"{dataset}::task_{task_id}": expected_generation_count // 12
        for dataset in DATASETS
        for task_id in TASK_IDS
    }
    counts = Counter(
        f"{sample['dataset']}::task_{int(sample['task_id'])}" for sample in samples
    )
    if dict(sorted(counts.items())) != dict(sorted(expected_counts.items())):
        raise ValueError(f"generation dataset-task buckets are not balanced: {path}")
    if set(bucket_metrics) != set(expected_counts):
        raise ValueError(f"metric dataset-task buckets are incomplete: {path}")
    for bucket, expected_count in expected_counts.items():
        if int(bucket_metrics[bucket]["sample_count"]) != expected_count:
            raise ValueError(f"metric bucket count mismatch for {bucket}: {path}")
    if any(not str(sample["prediction"]).strip() for sample in samples):
        raise ValueError(f"empty generated prediction found: {path}")
    if any(not str(sample["reference"]).strip() for sample in samples):
        raise ValueError(f"empty generation reference found: {path}")
    return sha256_file(path)


def _validate_log(
    path: Path,
    mode: str,
    seed: int,
    query_sha256: str,
    trainer_sha256: str,
    epochs: int,
    batches_per_epoch: int,
) -> dict[str, Any]:
    _assert_file(path)
    content = path.read_text(errors="replace")
    failures = find_log_failures(content)
    if failures:
        raise ValueError(f"fatal marker(s) in {path}: {failures}")
    if not re.search(rf"^mode={re.escape(mode)} seed={seed} gpu=\d+$", content, re.MULTILINE):
        raise ValueError(f"log run identity mismatch: {path}")
    if f"{query_sha256}  " not in content or f"{trainer_sha256}  " not in content:
        raise ValueError(f"logged frozen-code SHA mismatch: {path}")
    final_line = content.rstrip().splitlines()[-1]
    if not ISO_TIMESTAMP_PATTERN.fullmatch(final_line):
        raise ValueError(f"run has no normal completion timestamp: {path}")
    batches: dict[int, list[int]] = {epoch: [] for epoch in range(epochs)}
    for match in LOG_BATCH_PATTERN.finditer(content):
        epoch, batch, total, loss_text = match.groups()
        epoch_number = int(epoch)
        if epoch_number not in batches or int(total) != batches_per_epoch:
            raise ValueError(f"unexpected batch schedule in {path}")
        if not math.isfinite(float(loss_text)):
            raise ValueError(f"non-finite batch loss in {path}")
        batches[epoch_number].append(int(batch))
    expected_sequence = list(range(1, batches_per_epoch + 1))
    if any(batch_numbers != expected_sequence for batch_numbers in batches.values()):
        raise ValueError(f"incomplete or duplicated batch sequence: {path}")
    return {
        "sha256": sha256_file(path),
        "batch_log_count": sum(len(values) for values in batches.values()),
        "normal_completion_timestamp": final_line,
        "fatal_marker_count": 0,
    }


def _protocol_matches_locked_sha(path: Path, expected_sha256: str) -> bool:
    """Verify the pre-registered prefix while allowing its append-only result section."""

    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() == expected_sha256:
        return True
    frozen_prefix, marker, _ = content.partition(POST_REGISTRATION_MARKER)
    return bool(marker) and hashlib.sha256(frozen_prefix).hexdigest() == expected_sha256


def _validate_frozen_files(project_root: Path, lock: dict[str, Any]) -> None:
    entries = [*lock["query_configs"], *lock["frozen_code"]]
    for entry in entries:
        path = (project_root / entry["path"]).resolve()
        _assert_file(path)
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"frozen file SHA mismatch: {path}")
    protocol = lock["protocol"]
    protocol_path = (project_root / protocol["path"]).resolve()
    _assert_file(protocol_path)
    if not _protocol_matches_locked_sha(protocol_path, protocol["sha256"]):
        raise ValueError(f"frozen protocol prefix SHA mismatch: {protocol_path}")


def _validate_cache(
    project_root: Path, cache_audit_path: Path, lock: dict[str, Any]
) -> dict[str, Any]:
    audit = _load_json(cache_audit_path)
    if not audit.get("passed") or not all(audit["checks"].values()):
        raise ValueError("formal Stage 2 cache audit did not pass")
    cache_path = (project_root / lock["cache"]["path"]).resolve()
    _assert_file(cache_path)
    actual_sha = sha256_file(cache_path)
    if audit["cache"]["sha256"] != actual_sha:
        raise ValueError("formal Stage 2 cache SHA mismatch")
    if audit["train"]["sample_count"] != lock["cache"]["expected_train_sample_count"]:
        raise ValueError("formal cache Train count mismatch")
    if (
        audit["development"]["sample_count"]
        != lock["cache"]["expected_development_sample_count"]
    ):
        raise ValueError("formal cache Development count mismatch")
    return {
        "path": _relative(cache_path, project_root),
        "sha256": actual_sha,
        "audit_path": _relative(cache_audit_path, project_root),
        "audit_sha256": sha256_file(cache_audit_path),
        "all_16_audit_checks_passed": len(audit["checks"]) == 16
        and all(audit["checks"].values()),
    }


def _collect_metric_summaries(records: list[dict[str, Any]]) -> dict[str, Any]:
    vlm_names = (
        "macro_dataset_task_token_f1",
        "macro_dataset_task_loss",
        "loss",
        "exact_match",
        "token_f1",
        "rouge_l",
        "nonempty_rate",
    )
    stage2_names = (
        "task_accuracy",
        "concept_micro_f1",
        "query_task_separation",
        "retrieval_mean_r@1",
        "retrieval_mean_r@5",
        "retrieval_mean_mrr",
    )
    output: dict[str, Any] = {}
    for mode in MODES:
        mode_records = sorted(
            (record for record in records if record["mode"] == mode),
            key=lambda record: record["seed"],
        )
        output[mode] = {
            "vlm": {
                name: metric_summary([record["vlm"][name] for record in mode_records])
                for name in vlm_names
            },
            "stage2": {
                name: metric_summary([record["stage2"][name] for record in mode_records])
                for name in stage2_names
            },
            "dataset_task_metrics": {},
        }
        for bucket in sorted(mode_records[0]["vlm"]["dataset_task_metrics"]):
            output[mode]["dataset_task_metrics"][bucket] = {
                name: metric_summary(
                    [record["vlm"]["dataset_task_metrics"][bucket][name] for record in mode_records]
                )
                for name in ("token_f1", "loss")
            }
    return output


def _render_markdown(report: dict[str, Any]) -> str:
    seeds = report["seeds"]
    metrics = report["metric_summaries"]
    lines = [
        "# Stage 2A 正式三 Seed 聚合与验收报告",
        "",
        "> 本报告仅使用冻结的 Development 结果；正式 Test 未执行、未读取、未消费。",
        "",
        "## 主指标",
        "",
        "| 配置 | " + " | ".join(f"Seed {seed}" for seed in seeds) + " | Mean ± Sample SD |",
        "|---|" + "---:|" * (len(seeds) + 1),
    ]
    for mode in MODES:
        summary = metrics[mode]["vlm"]["macro_dataset_task_token_f1"]
        values = " | ".join(f"{value:.6f}" for value in summary["values"])
        lines.append(
            f"| {mode} | {values} | {summary['mean']:.6f} ± {summary['sample_std']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Full 对照差值",
            "",
            "| 对照 | " + " | ".join(f"Seed {seed}" for seed in seeds) + " | Mean ± Sample SD |",
            "|---|" + "---:|" * (len(seeds) + 1),
        ]
    )
    for baseline in ("fixed", "no-task", "no-concept"):
        delta = report["full_deltas"][baseline]
        values = " | ".join(f"{delta['by_seed'][str(seed)]:+.6f}" for seed in seeds)
        lines.append(
            f"| Full - {baseline} | {values} | {delta['mean']:+.6f} ± "
            f"{delta['sample_std']:.6f} |"
        )
    lines.extend(["", "## 验收门禁", "", "| 检查 | 结果 |", "|---|---|"])
    for name, passed in report["gate"]["checks"].items():
        lines.append(f"| `{name}` | {'PASS' if passed else 'FAIL'} |")
    selected = report["selected_median_full_checkpoint"]
    lines.extend(
        [
            "",
            f"**Stage 2A 结论：{'PASS' if report['gate']['passed'] else 'FAIL'}**",
            "",
            "## 迁移选择",
            "",
            f"- 预注册的 Full Development 中位 Seed：`{selected['seed']}`。",
            f"- 主指标：`{selected['macro_dataset_task_token_f1']:.6f}`。",
            f"- Checkpoint：`{selected['path']}`。",
            f"- SHA-256：`{selected['sha256']}`。",
            "- 该选择是三 Seed 中位数，不是最好 Seed；下一阶段仍不得消费正式 Test。",
            "",
            "## 完整性",
            "",
            f"- 正式运行：`{len(report['runs'])}/18`；每个运行均完成 5 epoch、30,000 batch。",
            "- 每个运行均保留 5 个 epoch checkpoint、最终 trainable checkpoint、history、",
            "  run config、2,400 条原始生成、12 个 dataset-task 桶和 attention 快照。",
            "- 全部模型指标、训练参数和 attention 张量有限；RGB `token_wavelengths` 的全 NaN",
            "  “无物理波长”元数据掩码，不属于模型数值输出。",
            "- 日志未发现真实 Traceback、OOM、NCCL、NaN 或 Inf。",
            "- 所有六配置、三个 Seed 和 12 个任务桶均完整报告，未挑选有利结果。",
            "",
        ]
    )
    return "\n".join(lines)


def aggregate(args: argparse.Namespace) -> dict[str, Any]:
    project_root = args.project_root.resolve()
    lock_path = args.lock.resolve()
    lock = _load_json(lock_path)
    lock_sha = sha256_file(lock_path)
    if args.expected_lock_sha256 and lock_sha != args.expected_lock_sha256:
        raise ValueError("formal Stage 2A lock SHA mismatch")
    if lock.get("status") != "LOCKED_BEFORE_FORMAL_TRAINING":
        raise ValueError("formal Stage 2A lock status is invalid")
    if lock.get("sealed_test_forward_allowed") is not False:
        raise ValueError("sealed Test must remain unavailable during aggregation")
    if tuple(lock["training"]["seeds"]) != (20260802, 20260803, 20260804):
        raise ValueError("unexpected formal Stage 2A seed set")
    query_entries = {entry["mode"]: entry for entry in lock["query_configs"]}
    if tuple(query_entries) != MODES:
        raise ValueError("unexpected formal Stage 2A query configuration set")
    _validate_frozen_files(project_root, lock)
    cache = _validate_cache(project_root, args.cache_audit.resolve(), lock)

    training = lock["training"]
    seeds = list(training["seeds"])
    expected_generation_count = lock["cache"]["expected_development_sample_count"]
    batches_per_epoch = lock["cache"]["expected_train_sample_count"] // training["batch_size"]
    trainer_sha = next(
        entry["sha256"]
        for entry in lock["frozen_code"]
        if entry["path"] == "scripts/train_stage2_vlm_acceptance.py"
    )
    records = []
    for mode in MODES:
        query_entry = query_entries[mode]
        for seed in seeds:
            seed_root = args.runs_root.resolve() / mode / f"seed_{seed}"
            run_root = seed_root / mode
            paths = {
                "acceptance": seed_root / "acceptance_summary.json",
                "run_config": run_root / "run_config.json",
                "history": run_root / "history.jsonl",
                "evaluation": run_root / "stage2_evaluation.json",
                "generation": run_root / "generation_samples.json",
                "attention": run_root / "attention_validation.pt",
                "trainable_checkpoint": run_root / "checkpoint_trainable.pt",
                "log": args.logs_root.resolve() / mode / f"seed_{seed}.log",
            }
            for path in paths.values():
                _assert_file(path)
            run_config = _load_json(paths["run_config"])
            _validate_run_config(run_config, mode, query_entry, lock)
            history = _validate_history(
                paths["history"], training["epochs"], expected_generation_count
            )
            evaluation = _load_json(paths["evaluation"])
            acceptance = _load_json(paths["acceptance"])
            if len(acceptance.get("results", [])) != 1:
                raise ValueError(f"unexpected acceptance result count: {paths['acceptance']}")
            result = acceptance["results"][0]
            if result["query_mode"] != mode or result["stage2"] != evaluation:
                raise ValueError(f"acceptance result identity mismatch: {paths['acceptance']}")
            vlm = result["vlm"]
            if vlm != history["records"][-1]["val"]:
                raise ValueError(f"history and acceptance metrics differ: {paths['history']}")
            generation_sha = _validate_generation_and_buckets(
                paths["generation"], vlm["dataset_task_metrics"], expected_generation_count
            )
            attention_sha = _validate_attention(paths["attention"], rgb_only=True)
            checkpoint_shas = {}
            for epoch in range(1, training["epochs"] + 1):
                checkpoint_path = run_root / f"checkpoint_epoch_{epoch:03d}.pt"
                checkpoint_shas[checkpoint_path.name] = _validate_checkpoint(
                    checkpoint_path, epoch
                )
            checkpoint_shas[paths["trainable_checkpoint"].name] = _validate_checkpoint(
                paths["trainable_checkpoint"], training["epochs"]
            )
            log = _validate_log(
                paths["log"],
                mode,
                seed,
                query_entry["sha256"],
                trainer_sha,
                training["epochs"],
                batches_per_epoch,
            )
            records.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "vlm": vlm,
                    "stage2": evaluation,
                    "artifacts": {
                        "run_config": {
                            "path": _relative(paths["run_config"], project_root),
                            "sha256": sha256_file(paths["run_config"]),
                        },
                        "history": {
                            "path": _relative(paths["history"], project_root),
                            "sha256": history["sha256"],
                        },
                        "evaluation_sha256": sha256_file(paths["evaluation"]),
                        "acceptance_sha256": sha256_file(paths["acceptance"]),
                        "generation_sha256": generation_sha,
                        "attention_sha256": attention_sha,
                        "checkpoint_sha256": checkpoint_shas,
                        "log": log,
                    },
                }
            )

    scores = {
        mode: {
            record["seed"]: float(record["vlm"]["macro_dataset_task_token_f1"])
            for record in records
            if record["mode"] == mode
        }
        for mode in MODES
    }
    full_separations = {
        record["seed"]: float(record["stage2"]["query_task_separation"])
        for record in records
        if record["mode"] == "full"
    }
    checks, deltas = evaluate_gate(scores, full_separations, artifacts_complete=True)
    selected_seed = select_median_seed(scores["full"])
    selected_path = (
        args.runs_root.resolve()
        / "full"
        / f"seed_{selected_seed}"
        / "full"
        / "checkpoint_trainable.pt"
    )
    report = {
        "format_version": 1,
        "scope": "Stage 2A frozen Development aggregate; sealed Test not consumed",
        "lock": {"path": _relative(lock_path, project_root), "sha256": lock_sha},
        "cache": cache,
        "seeds": seeds,
        "modes": list(MODES),
        "runs": records,
        "metric_summaries": _collect_metric_summaries(records),
        "full_deltas": deltas,
        "full_query_separation": metric_summary(
            [full_separations[seed] for seed in seeds]
        ),
        "gate": {"checks": checks, "passed": all(checks.values())},
        "selected_median_full_checkpoint": {
            "seed": selected_seed,
            "macro_dataset_task_token_f1": scores["full"][selected_seed],
            "path": _relative(selected_path, project_root),
            "sha256": sha256_file(selected_path),
            "selection_rule": "median of the three Full Development primary scores; not best seed",
        },
        "sealed_test_consumed": False,
    }
    return report


def main() -> None:
    args = parse_args()
    if args.output_json.exists() or args.output_markdown.exists():
        raise FileExistsError("formal Stage 2A aggregate already exists; refusing overwrite")
    report = aggregate(args)
    atomic_write_json(args.output_json, report)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text(_render_markdown(report))
    print(json.dumps(report["gate"], indent=2))
    print(json.dumps(report["selected_median_full_checkpoint"], indent=2))


if __name__ == "__main__":
    main()
