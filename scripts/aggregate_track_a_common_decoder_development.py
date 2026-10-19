#!/usr/bin/env python3
"""Aggregate exact three-seed Track A Development metrics into JSON, CSV, and Markdown."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

from agrimoe.evaluation import LockedOutputDirectory, file_sha256, require_file_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--evaluation-protocol", type=Path, required=True)
    parser.add_argument("--evaluation-protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def summarize_three_seed(values: list[float]) -> dict[str, float]:
    """Report sample standard deviation and a t(2) interval without selecting a seed."""

    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ValueError("formal aggregate requires exactly three finite seed values")
    mean = statistics.mean(values)
    standard_deviation = statistics.stdev(values)
    margin = 4.303 * standard_deviation / math.sqrt(3)
    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def verify_seed_output(seed_dir: Path) -> dict[str, Any]:
    artifacts = load_json(seed_dir / "artifact_sha256.json")
    for name, expected in artifacts.items():
        require_file_sha256(seed_dir / name, str(expected), label=f"evaluation {name}")
    report = load_json(seed_dir / "report.json")
    if report.get("formal_result") is not False or report.get("sealed_test_forward_count") != 0:
        raise RuntimeError(f"aggregate accepts only sealed-safe Development reports: {seed_dir}")
    return report


def metric_text(metric: str, summary: dict[str, float]) -> str:
    if metric in {"mse", "sam", "sid"}:
        return f"{summary['mean']:.6g} ± {summary['standard_deviation']:.2g}"
    return f"{summary['mean']:.5f} ± {summary['standard_deviation']:.2g}"


def render_markdown(
    groups: list[dict[str, Any]],
    evaluation_protocol: dict[str, Any],
) -> str:
    lines = [
        "# Stage 1 Common Decoder Development 重建对比表",
        "",
        "> 结果为三个固定 Seed 的均值 ± 样本标准差；仅使用完整 Development，sealed test 尚未运行。",
        "",
    ]
    display_names = evaluation_protocol["model_display_names"]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for group in groups:
        grouped.setdefault((group["dataset"], group["modality"]), []).append(group)
    for dataset, modality in (
        ("bigearthnet", "rgb"),
        ("bigearthnet", "msi"),
        ("salinas", "hsi"),
        ("indian_pines", "hsi"),
    ):
        metrics = evaluation_protocol["metrics"][modality]
        lines.extend(
            [
                f"## {dataset} / {modality.upper()}",
                "",
                "| 模型 | " + " | ".join(metric.upper() for metric in metrics) + " |",
                "|---|" + "---:|" * len(metrics),
            ]
        )
        available = grouped.get((dataset, modality), [])
        rank_lookup = {
            (record["model_code"], metric): record["ranks"][metric]
            for record in available
            for metric in metrics
        }
        expected_models = (
            [record["model_code"] for record in available]
            if modality != "hsi"
            else ["V2", "V5", "V7"]
        )
        for model_code in expected_models:
            record = next(
                (item for item in available if item["model_code"] == model_code),
                None,
            )
            if record is None:
                values = ["N/A（缺少权威 AVIRIS 波长）"] * len(metrics)
            else:
                values = []
                for metric in metrics:
                    rendered = metric_text(metric, record["metrics"][metric])
                    if rank_lookup[(model_code, metric)] == 1 and len(available) > 1:
                        rendered = f"**{rendered}**"
                    values.append(rendered)
            lines.append(
                f"| {display_names[model_code]} | " + " | ".join(values) + " |"
            )
        lines.append("")
    lines.extend(
        [
            "## 说明",
            "",
            "- MSE、SAM、SID 越低越好；PSNR、SSIM 越高越好。",
            "- 同一数据集和模态内排名，禁止跨 RGB/MSI/HSI 直接比较 MSE。",
            "- HSI 的 DOFA/AgriMoE 在权威 AVIRIS 波长元数据冻结前保持 N/A。",
            "- 本表是 Common Decoder 公平主比较，不冒充第三方模型的官方 Native Reconstruction。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    evaluation_root = args.evaluation_root.expanduser().resolve()
    protocol_path = args.evaluation_protocol.expanduser().resolve()
    protocol_sha256 = require_file_sha256(
        protocol_path,
        args.evaluation_protocol_sha256,
        label="Development evaluation protocol",
    )
    evaluation_protocol = load_json(protocol_path)
    aggregator_sha256 = require_file_sha256(
        Path(__file__).resolve(),
        str(evaluation_protocol["code_sha256"]["aggregation_entrypoint"]),
        label="aggregation entrypoint",
    )
    seeds = evaluation_protocol["seeds"]
    groups = []
    common_protocol_hash = None
    for dataset, modality, model_code in evaluation_protocol["task_groups"]:
        reports = []
        for seed in seeds:
            seed_dir = evaluation_root / dataset / modality / model_code / f"seed_{seed}"
            report = verify_seed_output(seed_dir)
            expected_identity = (dataset, modality, model_code, seed)
            observed_identity = (
                report["dataset"],
                report["modality"],
                report["model_code"],
                report["seed"],
            )
            if observed_identity != expected_identity:
                raise RuntimeError(f"evaluation report identity changed: {seed_dir}")
            reports.append(report)
        sample_hashes = {report["ordered_sample_ids_sha256"] for report in reports}
        if len(sample_hashes) != 1:
            raise RuntimeError(f"three seeds did not score identical ordered samples: {model_code}")
        protocol_hashes = {
            report["protocol_audit"]["evaluation_protocol_sha256"] for report in reports
        }
        if protocol_hashes != {protocol_sha256}:
            raise RuntimeError("seed report evaluation protocol differs from aggregate protocol")
        common_protocol_hash = protocol_hashes.pop()
        metric_names = evaluation_protocol["metrics"][modality]
        groups.append(
            {
                "dataset": dataset,
                "modality": modality,
                "model_code": model_code,
                "model_id": reports[0]["model_id"],
                "sample_count": reports[0]["sample_count"],
                "ordered_sample_ids_sha256": sample_hashes.pop(),
                "seed_reports": [
                    {
                        "seed": report["seed"],
                        "best_epoch": report["best_epoch"],
                        "checkpoint_sha256": report["checkpoint_sha256"],
                        "report_sha256": file_sha256(
                            evaluation_root
                            / dataset
                            / modality
                            / model_code
                            / f"seed_{report['seed']}"
                            / "report.json"
                        ),
                        "metrics": {
                            metric: float(report["metrics"][metric]["mean"])
                            for metric in metric_names
                        },
                    }
                    for report in reports
                ],
                "metrics": {
                    metric: summarize_three_seed(
                        [float(report["metrics"][metric]["mean"]) for report in reports]
                    )
                    for metric in metric_names
                },
            }
        )
    directions = evaluation_protocol["metric_directions"]
    for dataset, modality, _ in evaluation_protocol["task_groups"]:
        peers = [
            group
            for group in groups
            if group["dataset"] == dataset and group["modality"] == modality
        ]
        if not peers or "ranks" in peers[0]:
            continue
        for peer in peers:
            peer["ranks"] = {}
        for metric in evaluation_protocol["metrics"][modality]:
            reverse = directions[metric] == "higher"
            ordered = sorted(
                peers,
                key=lambda group: group["metrics"][metric]["mean"],
                reverse=reverse,
            )
            for rank, peer in enumerate(ordered, start=1):
                peer["ranks"][metric] = rank
    report = {
        "schema_version": 1,
        "scope": "Track A Common Decoder complete-Development three-seed aggregate",
        "formal_result": False,
        "sealed_test_forward_count": 0,
        "evaluation_protocol_sha256": common_protocol_hash,
        "aggregation_entrypoint_sha256": aggregator_sha256,
        "seeds": seeds,
        "groups": groups,
    }
    markdown = render_markdown(groups, evaluation_protocol)
    with LockedOutputDirectory(args.output_dir) as temporary:
        report_path = temporary / "three_seed_aggregate.json"
        markdown_path = temporary / "common_decoder_development_table.md"
        csv_path = temporary / "common_decoder_development_table.csv"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        markdown_path.write_text(markdown)
        with csv_path.open("w", newline="") as stream:
            fieldnames = [
                "dataset", "modality", "model_code", "metric", "mean",
                "standard_deviation", "ci95_low", "ci95_high", "rank",
            ]
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for group in groups:
                for metric, summary in group["metrics"].items():
                    writer.writerow(
                        {
                            "dataset": group["dataset"],
                            "modality": group["modality"],
                            "model_code": group["model_code"],
                            "metric": metric,
                            **summary,
                            "rank": group["ranks"][metric],
                        }
                    )
        (temporary / "artifact_sha256.json").write_text(
            json.dumps(
                {
                    path.name: file_sha256(path)
                    for path in (report_path, markdown_path, csv_path)
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(markdown)


if __name__ == "__main__":
    main()
