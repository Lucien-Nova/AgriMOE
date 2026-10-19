#!/usr/bin/env python3
"""Audit and tabulate all preregistered native-reconstruction Development runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from agrimoe.evaluation import LockedOutputDirectory, file_sha256, require_file_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def verify_run(
    run_dir: Path,
    *,
    expected_identity: tuple[str, str, str],
    protocol_sha256: str,
) -> dict[str, Any]:
    artifacts = load_json(run_dir / "artifact_sha256.json")
    for name, expected_sha256 in artifacts.items():
        require_file_sha256(
            run_dir / name,
            str(expected_sha256),
            label=f"native reconstruction {name}",
        )
    report = load_json(run_dir / "report.json")
    identity = (
        str(report["dataset"]),
        str(report["modality"]),
        str(report["model_code"]),
    )
    if identity != expected_identity:
        raise RuntimeError(f"native report identity changed: {run_dir}")
    if report.get("split") != "development":
        raise RuntimeError(f"native aggregate accepts only Development: {run_dir}")
    if report.get("formal_result") is not False or report.get("sealed_test_forward_count") != 0:
        raise RuntimeError(f"native Development report is not sealed-safe: {run_dir}")
    if report.get("protocol_sha256") != protocol_sha256:
        raise RuntimeError(f"native report protocol SHA changed: {run_dir}")
    return {
        **report,
        "artifact_registry_sha256": file_sha256(run_dir / "artifact_sha256.json"),
        "report_sha256": str(artifacts["report.json"]),
        "per_sample_sha256": str(artifacts["per_sample.jsonl"]),
    }


def metric_text(summary: dict[str, Any]) -> str:
    mean = float(summary["mean"])
    lower = float(summary["lower"])
    upper = float(summary["upper"])
    return f"{mean:.6g} [{lower:.6g}, {upper:.6g}]"


def render_markdown(reports: list[dict[str, Any]]) -> str:
    names = {
        "V1": "GFM-Swin-B",
        "V3": "SatMAE-ViT-B",
        "V4": "SpectralGPT+",
        "V5": "HyperSIGMA-Base Spatial-MAE",
        "V7": "AgriMoE",
    }
    lines = [
        "# Stage 1 Track V Development Native Reconstruction 参考表",
        "",
        "> 单次冻结原生解码器前向；数值为样本均值 [95% bootstrap CI]。",
        "",
        "| 数据集 | 模态 | 模型 | 样本 | MSE | PSNR | SSIM | SAM | SID |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        metrics = report["metrics"]
        spectral = report["modality"] in {"msi", "hsi"}
        values = [metric_text(metrics[name]) for name in ("mse", "psnr", "ssim")]
        values.extend(
            [metric_text(metrics[name]) if spectral else "N/A" for name in ("sam", "sid")]
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(report["dataset"]),
                    str(report["modality"]).upper(),
                    names[str(report["model_code"])],
                    str(report["sample_count"]),
                    *values,
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 可比性边界",
            "",
            "- 本表仅证明公开原生解码器可执行并提供模型内参考，不进行跨模型名次判定。",
            "- 各模型的输入波段、空间分辨率、归一化、mask ratio 与 mask 单元不同。",
            (
                "- HyperSIGMA 仅发布独立 Spatial/Spectral MAE；"
                "本表使用 Spatial-MAE，不冒充 fusion decoder。"
            ),
            "- AgriMoE 的 HSI head 为 LongKou 270 波段专用，Salinas/Indian Pines 行保持 N/A。",
            "- Common Decoder 同条件主比较位于独立表，禁止与本表数值合并。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    evaluation_root = args.evaluation_root.expanduser().resolve()
    protocol_path = args.protocol.expanduser().resolve()
    protocol_sha256 = require_file_sha256(
        protocol_path,
        args.protocol_sha256,
        label="Track V native-reconstruction protocol",
    )
    protocol = load_json(protocol_path)
    reports = []
    ordered_ids_by_dataset: dict[str, set[str]] = {}
    for dataset, modality, model_code in protocol["task_groups"]:
        report = verify_run(
            evaluation_root / dataset / modality / model_code,
            expected_identity=(dataset, modality, model_code),
            protocol_sha256=protocol_sha256,
        )
        reports.append(report)
        ordered_ids_by_dataset.setdefault(dataset, set()).add(
            str(report["ordered_sample_ids_sha256"])
        )

    # Native preprocessing may differ, but source sample IDs and order may not.
    for dataset, ordered_hashes in ordered_ids_by_dataset.items():
        if len(ordered_hashes) != 1:
            raise RuntimeError(f"native models use different ordered sample IDs: {dataset}")

    aggregate = {
        "schema_version": 1,
        "scope": "Stage 1 Track V complete-Development native-reconstruction aggregate",
        "formal_result": False,
        "sealed_test_forward_count": 0,
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_sha256,
        "aggregation_entrypoint_sha256": file_sha256(Path(__file__)),
        "completed_task_count": len(reports),
        "expected_task_count": len(protocol["task_groups"]),
        "cross_model_ranking_allowed": False,
        "reports": reports,
    }
    markdown = render_markdown(reports)
    with LockedOutputDirectory(args.output_dir) as temporary:
        aggregate_path = temporary / "aggregate.json"
        aggregate_path.write_text(
            json.dumps(aggregate, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        markdown_path = temporary / "native_reconstruction_development_table.md"
        markdown_path.write_text(markdown)
        csv_path = temporary / "native_reconstruction_development_table.csv"
        with csv_path.open("w", newline="") as stream:
            fieldnames = [
                "dataset", "modality", "model_code", "sample_count", "metric",
                "mean", "ci95_low", "ci95_high", "native_input_domain", "mask_ratio",
            ]
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for report in reports:
                for metric, summary in report["metrics"].items():
                    writer.writerow(
                        {
                            "dataset": report["dataset"],
                            "modality": report["modality"],
                            "model_code": report["model_code"],
                            "sample_count": report["sample_count"],
                            "metric": metric,
                            "mean": summary["mean"],
                            "ci95_low": summary["lower"],
                            "ci95_high": summary["upper"],
                            "native_input_domain": report["native_input_domain"],
                            "mask_ratio": report["mask_ratio"],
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
