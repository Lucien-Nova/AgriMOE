#!/usr/bin/env python3
"""Audit and aggregate all preregistered Track V Development linear probes."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

from agrimoe.evaluation import LockedOutputDirectory, file_sha256, require_file_sha256

PROJECT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def summarize_three_seed(values: list[float | None]) -> dict[str, Any]:
    """Preserve undefined metrics and otherwise report the fixed three-seed estimate."""

    if values == [None, None, None]:
        return {
            "defined": False,
            "reason": "metric undefined for every fixed seed",
            "values": values,
        }
    if len(values) != 3 or any(value is None for value in values):
        raise ValueError("a metric must be defined for all three seeds or for none")
    finite_values = [float(value) for value in values if value is not None]
    if not all(math.isfinite(value) for value in finite_values):
        raise ValueError("three-seed metric values must be finite")
    mean = statistics.mean(finite_values)
    standard_deviation = statistics.stdev(finite_values)
    margin = 4.303 * standard_deviation / math.sqrt(3)
    return {
        "defined": True,
        "values": finite_values,
        "mean": mean,
        "standard_deviation": standard_deviation,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
        "ci_method": "two-sided Student t interval with df=2",
    }


def verify_artifact_directory(directory: Path, *, label: str) -> dict[str, str]:
    registry_path = directory / "artifact_sha256.json"
    artifacts = load_json(registry_path)
    for name, expected_sha256 in artifacts.items():
        require_file_sha256(
            directory / name,
            str(expected_sha256),
            label=f"{label} {name}",
        )
    return {str(name): str(digest) for name, digest in artifacts.items()}


def verify_feature_cache(audit: dict[str, Any], *, label: str) -> dict[str, Any]:
    cache_dir = Path(str(audit["path"])).expanduser().resolve()
    artifacts = verify_artifact_directory(cache_dir, label=label)
    require_file_sha256(
        cache_dir / "artifact_sha256.json",
        str(audit["artifact_sha256"]),
        label=f"{label} artifact registry",
    )
    require_file_sha256(
        cache_dir / "report.json",
        str(audit["report_sha256"]),
        label=f"{label} report",
    )
    require_file_sha256(
        cache_dir / "features.pt",
        str(audit["features_sha256"]),
        label=f"{label} features",
    )
    report = load_json(cache_dir / "report.json")
    if report.get("formal_result") is not False or report.get("sealed_test_forward_count") != 0:
        raise RuntimeError(f"Development cache is not sealed-safe: {cache_dir}")
    return {
        "path": str(cache_dir),
        "artifact_sha256": file_sha256(cache_dir / "artifact_sha256.json"),
        "features_sha256": artifacts["features.pt"],
        "report_sha256": artifacts["report.json"],
        "ordered_sample_ids_sha256": str(report["ordered_sample_ids_sha256"]),
        "sample_count": int(report["sample_count"]),
    }


def verify_probe_report(
    seed_dir: Path,
    *,
    expected_identity: tuple[str, str, str, int],
    protocol_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    artifacts = verify_artifact_directory(seed_dir, label="linear-probe output")
    report = load_json(seed_dir / "report.json")
    identity = (
        str(report["dataset"]),
        str(report["modality"]),
        str(report["model_code"]),
        int(report["seed"]),
    )
    if identity != expected_identity:
        raise RuntimeError(f"linear-probe report identity changed: {seed_dir}")
    if report.get("split") != "development":
        raise RuntimeError(f"aggregate accepts only Development reports: {seed_dir}")
    if report.get("formal_result") is not False or report.get("sealed_test_forward_count") != 0:
        raise RuntimeError(f"linear-probe report is not sealed-safe: {seed_dir}")
    if report.get("protocol_sha256") != protocol_sha256:
        raise RuntimeError(f"linear-probe protocol SHA changed: {seed_dir}")
    train_cache = verify_feature_cache(
        report["train_cache_audit"], label=f"{identity} train cache"
    )
    evaluation_cache = verify_feature_cache(
        report["evaluation_cache_audit"], label=f"{identity} Development cache"
    )
    if evaluation_cache["ordered_sample_ids_sha256"] != report["ordered_sample_ids_sha256"]:
        raise RuntimeError(f"probe and feature cache sample order differs: {seed_dir}")
    classifier_path = seed_dir / "classifier.pt"
    return report, {
        "seed": identity[-1],
        "classifier_path": str(classifier_path.relative_to(PROJECT)),
        "classifier_sha256": artifacts["classifier.pt"],
        "report_sha256": artifacts["report.json"],
        "train_cache": train_cache,
        "evaluation_cache": evaluation_cache,
    }


def metric_text(summary: dict[str, Any]) -> str:
    if not summary["defined"]:
        return "N/A（未定义）"
    return f"{summary['mean']:.5f} ± {summary['standard_deviation']:.2g}"


def render_markdown(groups: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage 1 Track V Development 线性探针对比表",
        "",
        "> 三个固定 Seed 的均值 ± 样本标准差；仅为 Development 证据，sealed test 尚未运行。",
        "",
    ]
    names = {
        "V0": "MAE-ViT-B",
        "V1": "GFM-Swin-B",
        "V2": "DOFA-Base",
        "V3": "SatMAE-ViT-B",
        "V4": "SpectralGPT+",
        "V5": "HyperSIGMA-Base",
        "V7": "AgriMoE",
    }
    sections = (
        ("bigearthnet", "rgb", ("macro_map", "micro_map", "macro_f1", "micro_f1")),
        ("bigearthnet", "msi", ("macro_map", "micro_map", "macro_f1", "micro_f1")),
        ("salinas", "hsi", ("oa", "aa", "macro_f1", "kappa")),
        ("indian_pines", "hsi", ("oa", "aa", "macro_f1", "kappa")),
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
            rendered = [metric_text(group["metrics"][metric]) for metric in metrics]
            lines.append(f"| {names[group['model_code']]} | " + " | ".join(rendered) + " |")
        lines.append("")
    lines.extend(
        [
            "## 解释限制",
            "",
            "- 所有编码器和适配器均冻结，仅训练一个固定 200 epoch 的线性分类头。",
            (
                "- Indian Pines Development 仅含 4 个样本且只有类别 14；"
                "Kappa 未定义，1.0 不构成强泛化证据。"
            ),
            "- DOFA/AgriMoE 的 AVIRIS HSI 行因缺少权威波长元数据保持 N/A，不使用伪造波长替代。",
            "- 最终论文结论只能引用协议锁定后的一次性 sealed-test 结果。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    probe_root = args.probe_root.expanduser().resolve()
    protocol_path = args.protocol.expanduser().resolve()
    protocol_sha256 = require_file_sha256(
        protocol_path,
        args.protocol_sha256,
        label="Track V linear-probe protocol",
    )
    protocol = load_json(protocol_path)
    seeds = [int(seed) for seed in protocol["seeds"]]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Track V aggregation requires exactly three distinct fixed seeds")

    groups: list[dict[str, Any]] = []
    classifier_registry: list[dict[str, Any]] = []
    dataset_evaluation_hashes: dict[str, set[str]] = {}
    dataset_train_hashes: dict[str, set[str]] = {}
    for dataset, modality, model_code in protocol["task_groups"]:
        reports = []
        audits = []
        for seed in seeds:
            seed_dir = probe_root / dataset / modality / model_code / f"seed_{seed}"
            report, audit = verify_probe_report(
                seed_dir,
                expected_identity=(dataset, modality, model_code, seed),
                protocol_sha256=protocol_sha256,
            )
            reports.append(report)
            audits.append(audit)
            classifier_registry.append(
                {
                    "dataset": dataset,
                    "modality": modality,
                    "model_code": model_code,
                    **{key: audit[key] for key in ("seed", "classifier_path", "classifier_sha256")},
                }
            )

        evaluation_hashes = {
            audit["evaluation_cache"]["ordered_sample_ids_sha256"] for audit in audits
        }
        train_hashes = {audit["train_cache"]["ordered_sample_ids_sha256"] for audit in audits}
        if len(evaluation_hashes) != 1 or len(train_hashes) != 1:
            raise RuntimeError(f"three seeds do not share identical feature caches: {model_code}")
        dataset_evaluation_hashes.setdefault(dataset, set()).update(evaluation_hashes)
        dataset_train_hashes.setdefault(dataset, set()).update(train_hashes)
        metric_group = "bigearthnet" if dataset == "bigearthnet" else "hsi"
        metric_names = list(protocol["metrics"][metric_group])
        groups.append(
            {
                "dataset": dataset,
                "modality": modality,
                "model_code": model_code,
                "sample_count": int(reports[0]["sample_count"]),
                "ordered_sample_ids_sha256": evaluation_hashes.pop(),
                "train_ordered_sample_ids_sha256": train_hashes.pop(),
                "metrics": {
                    metric: summarize_three_seed(
                        [
                            None
                            if report["metrics"].get(metric) is None
                            else float(report["metrics"][metric])
                            for report in reports
                        ]
                    )
                    for metric in metric_names
                },
                "seed_audits": audits,
            }
        )

    # RGB and MSI views of one patch must retain one immutable sample ordering.
    for dataset in dataset_evaluation_hashes:
        if len(dataset_evaluation_hashes[dataset]) != 1 or len(dataset_train_hashes[dataset]) != 1:
            raise RuntimeError(f"models or modalities use different ordered IDs: {dataset}")

    report = {
        "schema_version": 1,
        "scope": "Stage 1 Track V complete-Development three-seed linear-probe aggregate",
        "formal_result": False,
        "sealed_test_forward_count": 0,
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_sha256,
        "aggregation_entrypoint_sha256": file_sha256(Path(__file__)),
        "seeds": seeds,
        "completed_seed_count": len(classifier_registry),
        "expected_seed_count": len(protocol["task_groups"]) * len(seeds),
        "groups": groups,
    }
    markdown = render_markdown(groups)
    output_dir = args.output_dir.expanduser().resolve()
    with LockedOutputDirectory(output_dir) as temporary:
        aggregate_path = temporary / "three_seed_aggregate.json"
        aggregate_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        registry_path = temporary / "classifier_checkpoint_registry.json"
        registry_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "protocol_sha256": protocol_sha256,
                    "classifier_count": len(classifier_registry),
                    "classifiers": classifier_registry,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        markdown_path = temporary / "linear_probe_development_table.md"
        markdown_path.write_text(markdown)
        csv_path = temporary / "linear_probe_development_table.csv"
        with csv_path.open("w", newline="") as stream:
            fieldnames = [
                "dataset", "modality", "model_code", "metric", "defined", "mean",
                "standard_deviation", "ci95_low", "ci95_high",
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
                            "defined": summary["defined"],
                            "mean": summary.get("mean"),
                            "standard_deviation": summary.get("standard_deviation"),
                            "ci95_low": summary.get("ci95_low"),
                            "ci95_high": summary.get("ci95_high"),
                        }
                    )
        paths = (aggregate_path, registry_path, markdown_path, csv_path)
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
