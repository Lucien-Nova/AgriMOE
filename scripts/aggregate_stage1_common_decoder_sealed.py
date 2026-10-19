#!/usr/bin/env python3
"""Aggregate sealed Common Decoder runs and execute preregistered paired comparisons."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from agrimoe.evaluation import (
    LockedOutputDirectory,
    bootstrap_mean_confidence_interval,
    file_sha256,
    require_file_sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--comparison-lock", type=Path, required=True)
    parser.add_argument("--comparison-lock-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def summarize_three_seed(values: list[float]) -> dict[str, Any]:
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ValueError("sealed aggregate requires exactly three finite values")
    mean = statistics.mean(values)
    standard_deviation = statistics.stdev(values)
    margin = 4.303 * standard_deviation / math.sqrt(3)
    return {
        "values": values,
        "mean": mean,
        "standard_deviation": standard_deviation,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
        "ci_method": "two-sided Student t interval with df=2",
    }


def verify_run(
    run_dir: Path,
    *,
    expected_identity: tuple[str, str, str, int],
    protocol_sha256: str,
    lock_sha256: str,
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    artifacts = load_json(run_dir / "artifact_sha256.json")
    for name, expected_sha256 in artifacts.items():
        require_file_sha256(
            run_dir / name,
            str(expected_sha256),
            label=f"sealed Common Decoder {name}",
        )
    report = load_json(run_dir / "report.json")
    identity = (
        str(report["dataset"]),
        str(report["modality"]),
        str(report["model_code"]),
        int(report["seed"]),
    )
    if identity != expected_identity:
        raise RuntimeError(f"sealed Common Decoder identity changed: {run_dir}")
    if report.get("formal_result") is not True or report.get("split") != "formal_test":
        raise RuntimeError(f"aggregate accepts only formal-test results: {run_dir}")
    if report.get("sealed_test_forward_count") != report.get("sample_count"):
        raise RuntimeError(f"sealed forward count differs from sample count: {run_dir}")
    if report.get("protocol_sha256") != protocol_sha256:
        raise RuntimeError(f"sealed Common Decoder protocol changed: {run_dir}")
    if report.get("comparison_lock", {}).get("sha256") != lock_sha256:
        raise RuntimeError(f"sealed Common Decoder lock changed: {run_dir}")
    rows = [json.loads(line) for line in (run_dir / "per_sample.jsonl").read_text().splitlines()]
    if len(rows) != int(report["sample_count"]):
        raise RuntimeError(f"sealed Common Decoder per-sample count changed: {run_dir}")
    columns = {
        key: [row[key] for row in rows]
        for key in ("sample_id", "mse", "psnr", "ssim", "sam", "sid")
        if key in rows[0]
    }
    return report, columns


def paired_improvement(
    candidate_runs: list[dict[str, list[Any]]],
    baseline_runs: list[dict[str, list[Any]]],
    *,
    metric: str,
    direction: str,
    seed: int,
) -> dict[str, Any]:
    if len(candidate_runs) != 3 or len(baseline_runs) != 3:
        raise ValueError("paired comparison requires exactly three fixed seeds")
    seed_differences = []
    sample_differences = []
    for candidate, baseline in zip(candidate_runs, baseline_runs):
        if candidate["sample_id"] != baseline["sample_id"]:
            raise RuntimeError("paired comparison sample IDs or order differ")
        candidate_values = np.asarray(candidate[metric], dtype=np.float64)
        baseline_values = np.asarray(baseline[metric], dtype=np.float64)
        difference = (
            baseline_values - candidate_values
            if direction == "lower"
            else candidate_values - baseline_values
        )
        seed_differences.append(float(difference.mean()))
        sample_differences.append(difference)
    mean_sample_difference = np.stack(sample_differences).mean(axis=0)
    interval = bootstrap_mean_confidence_interval(
        mean_sample_difference,
        confidence=0.95,
        resamples=10000,
        seed=seed,
    )
    return {
        "metric": metric,
        "positive_means_candidate_is_better": True,
        "seed_mean_improvements": seed_differences,
        "mean_improvement": float(mean_sample_difference.mean()),
        "paired_sample_bootstrap": interval,
        "strictly_better": float(mean_sample_difference.mean()) > 0.0,
        "significantly_better": float(interval["lower"]) > 0.0,
    }


def metric_text(summary: dict[str, Any]) -> str:
    return f"{summary['mean']:.6g} ± {summary['standard_deviation']:.2g}"


def render_markdown(groups: list[dict[str, Any]], comparisons: list[dict[str, Any]]) -> str:
    names = {
        "V0": "MAE ViT-B/16",
        "V1": "GFM Swin-B",
        "V2": "DOFA-Base",
        "V3": "SatMAE ViT-B",
        "V4": "SpectralGPT+",
        "V5": "HyperSIGMA-Base",
        "V7": "AgriMoE Stage 1",
    }
    lines = [
        "# Stage 1 Common Decoder Sealed-Test 重建对比表",
        "",
        "> 一次性 sealed-test 结果；三个固定 Seed 的均值 ± 样本标准差。",
        "",
    ]
    sections = (
        ("bigearthnet", "rgb", ("mse", "psnr", "ssim")),
        ("bigearthnet", "msi", ("mse", "psnr", "ssim", "sam", "sid")),
        ("salinas", "hsi", ("mse", "psnr", "ssim", "sam", "sid")),
        ("indian_pines", "hsi", ("mse", "psnr", "ssim", "sam", "sid")),
    )
    for dataset, modality, metrics in sections:
        lines.extend(
            [
                f"## {dataset} / {modality.upper()}",
                "",
                "| 模型 | " + " | ".join(metric.upper() for metric in metrics) + " |",
                "|---|" + "---:|" * len(metrics),
            ]
        )
        for group in groups:
            if (group["dataset"], group["modality"]) != (dataset, modality):
                continue
            values = [metric_text(group["metrics"][metric]) for metric in metrics]
            lines.append(f"| {names[group['model_code']]} | " + " | ".join(values) + " |")
        lines.append("")
    lines.extend(["## 预注册配对比较", ""])
    for comparison in comparisons:
        result = comparison["mse"]
        interval = result["paired_sample_bootstrap"]
        lines.append(
            "- "
            f"{comparison['dataset']}/{comparison['modality'].upper()}："
            f"AgriMoE MSE 改善 {result['mean_improvement']:.6g}，"
            f"95% CI [{interval['lower']:.6g}, {interval['upper']:.6g}]，"
            f"显著改善={'是' if result['significantly_better'] else '否'}。"
        )
    lines.extend(
        [
            "",
            "- MSE、SAM、SID 越低越好；PSNR、SSIM 越高越好。",
            "- HSI 波长门关闭的 DOFA/AgriMoE 行保持 N/A，不伪造 AVIRIS 波长。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    root = args.evaluation_root.expanduser().resolve()
    protocol_path = args.protocol.expanduser().resolve()
    protocol_sha256 = require_file_sha256(
        protocol_path,
        args.protocol_sha256,
        label="Common Decoder sealed protocol",
    )
    protocol = load_json(protocol_path)
    lock_path = args.comparison_lock.expanduser().resolve()
    lock_sha256 = require_file_sha256(
        lock_path,
        args.comparison_lock_sha256,
        label="Stage 1 comparison lock",
    )
    lock = load_json(lock_path)
    if lock.get("common_decoder_sealed_protocol_sha256") != protocol_sha256:
        raise RuntimeError("aggregate lock and Common Decoder protocol differ")

    groups = []
    per_sample: dict[tuple[str, str, str], list[dict[str, list[Any]]]] = {}
    dataset_hashes: dict[str, set[str]] = {}
    for dataset, modality, model_code in protocol["task_groups"]:
        reports = []
        columns = []
        for seed in protocol["seeds"]:
            report, run_columns = verify_run(
                root / dataset / modality / model_code / f"seed_{seed}",
                expected_identity=(dataset, modality, model_code, int(seed)),
                protocol_sha256=protocol_sha256,
                lock_sha256=lock_sha256,
            )
            reports.append(report)
            columns.append(run_columns)
        sample_hashes = {str(report["ordered_sample_ids_sha256"]) for report in reports}
        if len(sample_hashes) != 1:
            raise RuntimeError("Common Decoder seeds used different sample IDs")
        dataset_hashes.setdefault(dataset, set()).update(sample_hashes)
        metric_names = protocol["metrics"][modality]
        groups.append(
            {
                "dataset": dataset,
                "modality": modality,
                "model_code": model_code,
                "sample_count": int(reports[0]["sample_count"]),
                "ordered_sample_ids_sha256": sample_hashes.pop(),
                "metrics": {
                    metric: summarize_three_seed(
                        [float(report["metrics"][metric]["mean"]) for report in reports]
                    )
                    for metric in metric_names
                },
                "report_sha256": [
                    file_sha256(
                        root / dataset / modality / model_code / f"seed_{seed}" / "report.json"
                    )
                    for seed in protocol["seeds"]
                ],
            }
        )
        per_sample[(dataset, modality, model_code)] = columns
    for dataset, hashes in dataset_hashes.items():
        if len(hashes) != 1:
            raise RuntimeError(f"Common Decoder models used different sealed IDs: {dataset}")

    comparisons = []
    for index, specification in enumerate(protocol["primary_development_selected_comparisons"]):
        dataset = str(specification["dataset"])
        modality = str(specification["modality"])
        candidate = str(specification["candidate"])
        baseline = str(specification["baseline"])
        metrics = {
            metric: paired_improvement(
                per_sample[(dataset, modality, candidate)],
                per_sample[(dataset, modality, baseline)],
                metric=metric,
                direction=str(protocol["metric_directions"][metric]),
                seed=int(protocol["bootstrap"]["seed"]) + 100 + index * 10 + metric_index,
            )
            for metric_index, metric in enumerate(protocol["metrics"][modality])
        }
        comparisons.append({**specification, **metrics})
    gate = {
        "name": "Development-selected strongest-baseline Common Decoder MSE gate",
        "passed": all(comparison["mse"]["significantly_better"] for comparison in comparisons),
        "criteria": "paired sample bootstrap 95% CI lower bound is above zero",
    }
    aggregate = {
        "schema_version": 1,
        "scope": "Stage 1 Common Decoder one-shot sealed-test aggregate",
        "formal_result": True,
        "protocol_sha256": protocol_sha256,
        "comparison_lock_sha256": lock_sha256,
        "sealed_test_forward_count": sum(
            int(group["sample_count"]) * len(protocol["seeds"]) for group in groups
        ),
        "groups": groups,
        "primary_comparisons": comparisons,
        "gate": gate,
    }
    markdown = render_markdown(groups, comparisons)
    with LockedOutputDirectory(args.output_dir) as temporary:
        aggregate_path = temporary / "aggregate.json"
        aggregate_path.write_text(
            json.dumps(aggregate, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        markdown_path = temporary / "common_decoder_sealed_table.md"
        markdown_path.write_text(markdown)
        csv_path = temporary / "common_decoder_sealed_table.csv"
        with csv_path.open("w", newline="") as stream:
            fields = [
                "dataset", "modality", "model_code", "metric", "mean",
                "standard_deviation", "ci95_low", "ci95_high",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for group in groups:
                for metric, summary in group["metrics"].items():
                    writer.writerow(
                        {
                            "dataset": group["dataset"],
                            "modality": group["modality"],
                            "model_code": group["model_code"],
                            "metric": metric,
                            **{name: summary[name] for name in fields[4:]},
                        }
                    )
        paths = (aggregate_path, markdown_path, csv_path)
        (temporary / "artifact_sha256.json").write_text(
            json.dumps(
                {path.name: file_sha256(path) for path in paths},
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(markdown, flush=True)


if __name__ == "__main__":
    main()
