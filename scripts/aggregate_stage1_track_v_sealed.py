#!/usr/bin/env python3
"""Audit and aggregate every sealed Stage 1 Track V result."""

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
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--probe-root", type=Path, required=True)
    parser.add_argument("--retrieval-root", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--track-v-protocol", type=Path, required=True)
    parser.add_argument("--track-v-protocol-sha256", required=True)
    parser.add_argument("--native-protocol", type=Path, required=True)
    parser.add_argument("--native-protocol-sha256", required=True)
    parser.add_argument("--comparison-lock", type=Path, required=True)
    parser.add_argument("--comparison-lock-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def verify_artifacts(directory: Path, *, label: str) -> dict[str, str]:
    artifacts = load_json(directory / "artifact_sha256.json")
    for name, expected_sha256 in artifacts.items():
        require_file_sha256(directory / name, str(expected_sha256), label=f"{label} {name}")
    return {str(name): str(digest) for name, digest in artifacts.items()}


def require_sealed_report(
    directory: Path,
    *,
    label: str,
    protocol_sha256: str,
    lock_sha256: str,
) -> dict[str, Any]:
    verify_artifacts(directory, label=label)
    report = load_json(directory / "report.json")
    if report.get("formal_result") is not True or report.get("split") != "formal_test":
        raise RuntimeError(f"{label} is not a formal-test report: {directory}")
    if report.get("protocol_sha256") != protocol_sha256:
        raise RuntimeError(f"{label} protocol SHA changed: {directory}")
    lock_record = report.get("sealed_lock") or report.get("comparison_lock")
    if not isinstance(lock_record, dict) or lock_record.get("sha256") != lock_sha256:
        raise RuntimeError(f"{label} comparison lock changed: {directory}")
    if int(report.get("sealed_test_forward_count", -1)) <= 0:
        raise RuntimeError(f"{label} has no registered sealed forward: {directory}")
    return report


def summarize_three_seed(values: list[float | None]) -> dict[str, Any]:
    if values == [None, None, None]:
        return {"defined": False, "values": values, "reason": "undefined for all seeds"}
    if len(values) != 3 or any(value is None for value in values):
        raise ValueError("Track V metric must be defined for all three seeds or none")
    finite_values = [float(value) for value in values if value is not None]
    if not all(math.isfinite(value) for value in finite_values):
        raise ValueError("Track V metric values must be finite")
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
    }


def aggregate_probes(
    root: Path,
    protocol: dict[str, Any],
    protocol_sha256: str,
    lock_sha256: str,
) -> list[dict[str, Any]]:
    groups = []
    dataset_hashes: dict[str, set[str]] = {}
    for dataset, modality, model_code in protocol["task_groups"]:
        reports = []
        for seed in protocol["seeds"]:
            directory = root / dataset / modality / model_code / f"seed_{seed}"
            report = require_sealed_report(
                directory,
                label="sealed linear probe",
                protocol_sha256=protocol_sha256,
                lock_sha256=lock_sha256,
            )
            identity = (
                report["dataset"], report["modality"], report["model_code"], report["seed"]
            )
            if identity != (dataset, modality, model_code, seed):
                raise RuntimeError(f"sealed linear-probe identity changed: {directory}")
            reports.append(report)
        hashes = {str(report["ordered_sample_ids_sha256"]) for report in reports}
        if len(hashes) != 1:
            raise RuntimeError("linear-probe seeds used different sealed IDs")
        dataset_hashes.setdefault(dataset, set()).update(hashes)
        metric_group = "bigearthnet" if dataset == "bigearthnet" else "hsi"
        groups.append(
            {
                "dataset": dataset,
                "modality": modality,
                "model_code": model_code,
                "sample_count": int(reports[0]["sample_count"]),
                "ordered_sample_ids_sha256": hashes.pop(),
                "metrics": {
                    metric: summarize_three_seed(
                        [
                            None
                            if report["metrics"].get(metric) is None
                            else float(report["metrics"][metric])
                            for report in reports
                        ]
                    )
                    for metric in protocol["metrics"][metric_group]
                },
            }
        )
    for dataset, hashes in dataset_hashes.items():
        if len(hashes) != 1:
            raise RuntimeError(f"linear-probe models used different sealed IDs: {dataset}")
    return groups


def audit_features(
    root: Path,
    protocol: dict[str, Any],
    protocol_sha256: str,
    lock_sha256: str,
) -> list[dict[str, Any]]:
    records = []
    for dataset, modality, model_code in protocol["task_groups"]:
        directory = root / dataset / modality / model_code
        report = require_sealed_report(
            directory,
            label="sealed frozen feature cache",
            protocol_sha256=protocol_sha256,
            lock_sha256=lock_sha256,
        )
        if (report["dataset"], report["modality"], report["model_code"]) != (
            dataset,
            modality,
            model_code,
        ):
            raise RuntimeError(f"sealed feature identity changed: {directory}")
        records.append(
            {
                "dataset": dataset,
                "modality": modality,
                "model_code": model_code,
                "sample_count": int(report["sample_count"]),
                "features_sha256": load_json(directory / "artifact_sha256.json")["features.pt"],
            }
        )
    return records


def audit_retrieval(
    root: Path,
    protocol: dict[str, Any],
    protocol_sha256: str,
    lock_sha256: str,
) -> list[dict[str, Any]]:
    reports = []
    pair_hashes = set()
    for model_code in protocol["retrieval"]["models"]:
        directory = root / model_code
        report = require_sealed_report(
            directory,
            label="sealed retrieval",
            protocol_sha256=protocol_sha256,
            lock_sha256=lock_sha256,
        )
        if report.get("model_code") != model_code:
            raise RuntimeError(f"sealed retrieval identity changed: {directory}")
        pair_hashes.add(str(report["ordered_pair_ids_sha256"]))
        reports.append(report)
    if len(pair_hashes) != 1:
        raise RuntimeError("retrieval models used different sealed pair IDs")
    return reports


def audit_native(
    root: Path,
    protocol: dict[str, Any],
    protocol_sha256: str,
    lock_sha256: str,
) -> list[dict[str, Any]]:
    reports = []
    dataset_hashes: dict[str, set[str]] = {}
    for dataset, modality, model_code in protocol["task_groups"]:
        directory = root / dataset / modality / model_code
        report = require_sealed_report(
            directory,
            label="sealed native reconstruction",
            protocol_sha256=protocol_sha256,
            lock_sha256=lock_sha256,
        )
        if (report["dataset"], report["modality"], report["model_code"]) != (
            dataset,
            modality,
            model_code,
        ):
            raise RuntimeError(f"sealed native identity changed: {directory}")
        dataset_hashes.setdefault(dataset, set()).add(
            str(report["ordered_sample_ids_sha256"])
        )
        reports.append(report)
    for dataset, hashes in dataset_hashes.items():
        if len(hashes) != 1:
            raise RuntimeError(f"native models used different sealed IDs: {dataset}")
    return reports


def metric_text(summary: dict[str, Any]) -> str:
    if not summary["defined"]:
        return "N/A（未定义）"
    return f"{summary['mean']:.5f} ± {summary['standard_deviation']:.2g}"


def render_markdown(
    probe_groups: list[dict[str, Any]],
    retrieval_reports: list[dict[str, Any]],
    native_reports: list[dict[str, Any]],
    gate: dict[str, Any],
) -> str:
    names = {
        "V0": "MAE-ViT-B", "V1": "GFM-Swin-B", "V2": "DOFA-Base",
        "V3": "SatMAE-ViT-B", "V4": "SpectralGPT+", "V5": "HyperSIGMA-Base",
        "V7": "AgriMoE",
    }
    lines = [
        "# Stage 1 Track V Sealed-Test 最终表",
        "",
        "> 一次性 sealed-test 结果；线性探针为三个固定 Seed 的均值 ± 样本标准差。",
        "",
    ]
    sections = (
        ("bigearthnet", "rgb", ("macro_map", "micro_map", "macro_f1", "micro_f1")),
        ("bigearthnet", "msi", ("macro_map", "micro_map", "macro_f1", "micro_f1")),
        ("salinas", "hsi", ("oa", "aa", "macro_f1", "kappa")),
        ("indian_pines", "hsi", ("oa", "aa", "macro_f1", "kappa")),
    )
    for dataset, modality, metrics in sections:
        lines.extend(
            [
                f"## Linear Probe: {dataset} / {modality.upper()}",
                "",
                "| 模型 | " + " | ".join(metric.upper() for metric in metrics) + " |",
                "|---|" + "---:|" * len(metrics),
            ]
        )
        for group in probe_groups:
            if (group["dataset"], group["modality"]) != (dataset, modality):
                continue
            values = [metric_text(group["metrics"][metric]) for metric in metrics]
            lines.append(f"| {names[group['model_code']]} | " + " | ".join(values) + " |")
        lines.append("")
    lines.extend(
        [
            "## RGB↔MSI Retrieval",
            "",
            "| 模型 | mean R@1 | mean R@5 | mean R@10 | mean MRR |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for report in retrieval_reports:
        metrics = report["metrics"]
        lines.append(
            f"| {names[report['model_code']]} | {metrics['mean_r@1']:.6f} | "
            f"{metrics['mean_r@5']:.6f} | {metrics['mean_r@10']:.6f} | "
            f"{metrics['mean_mrr']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Native Reconstruction",
            "",
            "| 数据集 | 模态 | 模型 | MSE | PSNR | SSIM | SAM | SID |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for report in native_reports:
        metrics = report["metrics"]
        spectral = report["modality"] in {"msi", "hsi"}
        sam = f"{metrics['sam']['mean']:.6g}" if spectral else "N/A"
        sid = f"{metrics['sid']['mean']:.6g}" if spectral else "N/A"
        lines.append(
            f"| {report['dataset']} | {report['modality'].upper()} | "
            f"{names[report['model_code']]} | {metrics['mse']['mean']:.6g} | "
            f"{metrics['psnr']['mean']:.6g} | {metrics['ssim']['mean']:.6g} | "
            f"{sam} | {sid} |"
        )
    lines.extend(
        [
            "",
            "## C1 主指标门",
            "",
            f"- V7−V2 RGB macro mAP：{gate['rgb_macro_map_delta']:.6g}。",
            f"- V7−V2 MSI macro mAP：{gate['msi_macro_map_delta']:.6g}。",
            f"- V7−V2 双向 mean R@1：{gate['retrieval_mean_r1_delta']:.6g}。",
            f"- 至少一个主指标严格更优：{'通过' if gate['passed'] else '未通过'}。",
            "- Native 表因输入域与 mask 不同，只作原生参考，不进行跨模型名次判定。",
            "",
        ]
    )
    return "\n".join(lines)


def find_probe(
    groups: list[dict[str, Any]], dataset: str, modality: str, model_code: str
) -> dict[str, Any]:
    return next(
        group
        for group in groups
        if (group["dataset"], group["modality"], group["model_code"])
        == (dataset, modality, model_code)
    )


def main() -> None:
    args = parse_args()
    track_path = args.track_v_protocol.expanduser().resolve()
    track_sha = require_file_sha256(
        track_path,
        args.track_v_protocol_sha256,
        label="Track V protocol",
    )
    track_protocol = load_json(track_path)
    native_path = args.native_protocol.expanduser().resolve()
    native_sha = require_file_sha256(
        native_path,
        args.native_protocol_sha256,
        label="native-reconstruction protocol",
    )
    native_protocol = load_json(native_path)
    lock_path = args.comparison_lock.expanduser().resolve()
    lock_sha = require_file_sha256(
        lock_path,
        args.comparison_lock_sha256,
        label="Stage 1 comparison lock",
    )
    lock = load_json(lock_path)
    if lock.get("track_v_protocol_sha256") != track_sha or lock.get(
        "native_protocol_sha256"
    ) != native_sha:
        raise RuntimeError("Track V aggregate protocols differ from comparison lock")

    features = audit_features(
        args.feature_root.expanduser().resolve(), track_protocol, track_sha, lock_sha
    )
    probes = aggregate_probes(
        args.probe_root.expanduser().resolve(), track_protocol, track_sha, lock_sha
    )
    retrieval = audit_retrieval(
        args.retrieval_root.expanduser().resolve(), track_protocol, track_sha, lock_sha
    )
    native = audit_native(
        args.native_root.expanduser().resolve(), native_protocol, native_sha, lock_sha
    )
    rgb_delta = (
        find_probe(probes, "bigearthnet", "rgb", "V7")["metrics"]["macro_map"]["mean"]
        - find_probe(probes, "bigearthnet", "rgb", "V2")["metrics"]["macro_map"]["mean"]
    )
    msi_delta = (
        find_probe(probes, "bigearthnet", "msi", "V7")["metrics"]["macro_map"]["mean"]
        - find_probe(probes, "bigearthnet", "msi", "V2")["metrics"]["macro_map"]["mean"]
    )
    retrieval_lookup = {report["model_code"]: report for report in retrieval}
    retrieval_delta = (
        float(retrieval_lookup["V7"]["metrics"]["mean_r@1"])
        - float(retrieval_lookup["V2"]["metrics"]["mean_r@1"])
    )
    gate = {
        "baseline": "V2 DOFA initialization without AgriMoE Stage 1 spectral objectives",
        "rgb_macro_map_delta": rgb_delta,
        "msi_macro_map_delta": msi_delta,
        "retrieval_mean_r1_delta": retrieval_delta,
        "passed": max(rgb_delta, msi_delta, retrieval_delta) > 0.0,
        "criterion": "at least one preregistered main metric is strictly better",
    }
    aggregate = {
        "schema_version": 1,
        "scope": "Stage 1 Track V one-shot sealed-test aggregate",
        "formal_result": True,
        "track_v_protocol_sha256": track_sha,
        "native_protocol_sha256": native_sha,
        "comparison_lock_sha256": lock_sha,
        "feature_caches": features,
        "linear_probes": probes,
        "retrieval": retrieval,
        "native_reconstruction": native,
        "gate": gate,
        "unavailable": {
            "V4 retrieval": track_protocol["retrieval"]["unavailable"]["V4"],
            "V2/V7 AVIRIS HSI": track_protocol["hsi_wavelength_gate"],
        },
    }
    markdown = render_markdown(probes, retrieval, native, gate)
    with LockedOutputDirectory(args.output_dir) as temporary:
        aggregate_path = temporary / "aggregate.json"
        aggregate_path.write_text(
            json.dumps(aggregate, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        markdown_path = temporary / "track_v_sealed_table.md"
        markdown_path.write_text(markdown)
        csv_path = temporary / "linear_probe_sealed_table.csv"
        with csv_path.open("w", newline="") as stream:
            fields = ["dataset", "modality", "model_code", "metric", "defined", "mean", "std"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for group in probes:
                for metric, summary in group["metrics"].items():
                    writer.writerow(
                        {
                            "dataset": group["dataset"],
                            "modality": group["modality"],
                            "model_code": group["model_code"],
                            "metric": metric,
                            "defined": summary["defined"],
                            "mean": summary.get("mean"),
                            "std": summary.get("standard_deviation"),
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
