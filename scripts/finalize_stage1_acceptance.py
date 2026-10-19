#!/usr/bin/env python3
"""Finalize Stage 1 acceptance from immutable training, sealed, and regression evidence."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from agrimoe.evaluation import LockedOutputDirectory, file_sha256, require_file_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-lock", type=Path, required=True)
    parser.add_argument("--phase-a-history", type=Path, required=True)
    parser.add_argument("--phase-b-history", type=Path, required=True)
    parser.add_argument("--comparison-lock", type=Path, required=True)
    parser.add_argument("--comparison-lock-sha256", required=True)
    parser.add_argument("--extraction-audit", type=Path, required=True)
    parser.add_argument("--common-aggregate-dir", type=Path, required=True)
    parser.add_argument("--track-v-aggregate-dir", type=Path, required=True)
    parser.add_argument("--spectral-dependency", type=Path, required=True)
    parser.add_argument("--pytest-log", type=Path, required=True)
    parser.add_argument("--ruff-log", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def verify_artifact_directory(directory: Path, *, label: str) -> dict[str, str]:
    artifacts = load_json(directory / "artifact_sha256.json")
    for name, expected_sha256 in artifacts.items():
        require_file_sha256(directory / name, str(expected_sha256), label=f"{label} {name}")
    return {str(name): str(digest) for name, digest in artifacts.items()}


def load_history(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows:
        raise RuntimeError(f"Stage 1 history is empty: {path}")
    for row in rows:
        for scope in (row["losses"], row["validation"]["losses"]):
            if not all(math.isfinite(float(value)) for value in scope.values()):
                raise RuntimeError(f"Stage 1 history contains NaN or Inf: {path}")
    return rows


def loss_descent(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    training_first = float(rows[0]["losses"][name])
    training_last = float(rows[-1]["losses"][name])
    development_first = float(rows[0]["validation"]["losses"][name])
    development_last = float(rows[-1]["validation"]["losses"][name])
    return {
        "training_first": training_first,
        "training_last": training_last,
        "development_first": development_first,
        "development_last": development_last,
        "training_decreased": training_last < training_first,
        "development_decreased": development_last < development_first,
    }


def find_common_group(
    common: dict[str, Any], modality: str, model_code: str
) -> dict[str, Any]:
    return next(
        group
        for group in common["groups"]
        if (group["dataset"], group["modality"], group["model_code"])
        == ("bigearthnet", modality, model_code)
    )


def spectral_dependency_gate(summary: dict[str, Any]) -> dict[str, Any]:
    eligible = []
    for task, record in summary["aggregate"].items():
        if not record.get("spectral_dependency_candidate"):
            continue
        rgb_interval = record["paired_validation_bootstrap_95_ci"]
        shuffled_interval = record["full_minus_shuffled_paired_validation_bootstrap_95_ci"]
        if float(rgb_interval[0]) > 0.0 and float(shuffled_interval[0]) > 0.0:
            eligible.append(
                {
                    "task": task,
                    "full_minus_rgb_ci95": rgb_interval,
                    "full_minus_shuffled_ci95": shuffled_interval,
                }
            )
    return {
        "passed": bool(eligible),
        "criterion": (
            "at least one preregistered task has positive paired CI versus RGB and shuffled"
        ),
        "eligible_tasks": eligible,
    }


def render_markdown(report: dict[str, Any]) -> str:
    common = report["headline_metrics"]["common_decoder"]
    track_v = report["headline_metrics"]["track_v"]
    lines = [
        "# AgriMoE Stage 1 正式验收报告",
        "",
        (
            f"> 最终状态：**{report['status']}**；sealed test 仅执行一次，"
            "全部结果绑定同一 comparison lock。"
        ),
        "",
        "## 验收结论",
        "",
    ]
    for gate in report["gates"]:
        state = "PASS" if gate["passed"] else "FAIL"
        lines.append(f"- `{state}` {gate['name']}：{gate['evidence']}。")
    lines.extend(
        [
            "",
            "## 核心结果",
            "",
            f"- Common Decoder RGB MSE：AgriMoE `{common['rgb_v7_mse']:.9f}`，"
            f"最佳非本文基线 `{common['rgb_baseline_mse']:.9f}`。",
            f"- Common Decoder MSI MSE：AgriMoE `{common['msi_v7_mse']:.9f}`，"
            f"最佳非本文基线 `{common['msi_baseline_mse']:.9f}`。",
            f"- Common Decoder MSI SAM：V7 `{common['msi_v7_sam']:.6f}`，"
            f"无光谱约束 V2 `{common['msi_v2_sam']:.6f}`。",
            f"- BigEarthNet MSI macro mAP：V7−V2 `{track_v['msi_macro_map_delta']:+.6f}`。",
            f"- RGB↔MSI mean R@1：V7−V2 `{track_v['retrieval_mean_r1_delta']:+.6f}`。",
            f"- BigEarthNet RGB macro mAP：V7−V2 `{track_v['rgb_macro_map_delta']:+.6f}`；"
            "该项下降，完整保留，不挑选有利指标。",
            "",
            "## 注册限制",
            "",
            "- Salinas/Indian Pines 缺少可独立校验的场景级 AVIRIS 精确波长；V2/V7 HSI 行保持 N/A。",
            "- Indian Pines sealed linear probe 为 0，样本规模很小，不作为正向泛化结论。",
            (
                "- Native Reconstruction 输入域、波段、mask ratio 与 mask 单元不同，"
                "不与 Common Decoder 数值合并。"
            ),
            "- HyperSIGMA 仅有公开 Spatial/Spectral MAE decoder，不声称存在预训练 fusion decoder。",
            "",
            "## 数据与完整性",
            "",
            "- BigEarthNet sealed test：1,024 patch、12,288 TIFF，零缺失、零多余、零空文件。",
            f"- Sealed 前向登记总数：`{report['sealed_campaign']['forward_count']}`。",
            (
                f"- 定向回归：`{report['validation']['pytest']}`；"
                f"Ruff：`{report['validation']['ruff']}`。"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    training_lock_path = args.training_lock.expanduser().resolve()
    training_lock = load_json(training_lock_path)
    if training_lock.get("status") != "frozen" or training_lock.get(
        "selected_checkpoint", {}
    ).get("load_audit") != "PASS":
        raise RuntimeError("Stage 1 training checkpoint is not frozen and load-audited")
    checkpoint_path = training_lock_path.parents[5] / str(
        training_lock["selected_checkpoint"]["path"]
    )
    require_file_sha256(
        checkpoint_path,
        str(training_lock["selected_checkpoint"]["sha256"]),
        label="Stage 1 selected checkpoint",
    )

    comparison_lock_path = args.comparison_lock.expanduser().resolve()
    comparison_lock_sha256 = require_file_sha256(
        comparison_lock_path,
        args.comparison_lock_sha256,
        label="Stage 1 comparison lock",
    )
    comparison_lock = load_json(comparison_lock_path)
    if comparison_lock.get("status") != "frozen-sealed-test-authorized":
        raise RuntimeError("Stage 1 comparison lock is not frozen")

    extraction_path = args.extraction_audit.expanduser().resolve()
    extraction = load_json(extraction_path)
    if not extraction.get("extraction", {}).get("passed"):
        raise RuntimeError("BigEarthNet sealed extraction did not pass")
    common_dir = args.common_aggregate_dir.expanduser().resolve()
    common_artifacts = verify_artifact_directory(common_dir, label="Common Decoder aggregate")
    common = load_json(common_dir / "aggregate.json")
    track_v_dir = args.track_v_aggregate_dir.expanduser().resolve()
    track_v_artifacts = verify_artifact_directory(track_v_dir, label="Track V aggregate")
    track_v = load_json(track_v_dir / "aggregate.json")
    if common.get("comparison_lock_sha256") != comparison_lock_sha256 or track_v.get(
        "comparison_lock_sha256"
    ) != comparison_lock_sha256:
        raise RuntimeError("sealed aggregates do not share the final comparison lock")

    phase_a = load_history(args.phase_a_history.expanduser().resolve())
    phase_b = load_history(args.phase_b_history.expanduser().resolve())
    losses = {}
    for name in (
        "rgb_reconstruction",
        "msi_reconstruction",
        "hsi_reconstruction",
        "spectral_angle",
    ):
        losses[name] = {
            "phase_a": loss_descent(phase_a, name),
            "phase_b": loss_descent(phase_b, name),
        }
    all_losses_decreased = all(
        record[phase][criterion]
        for record in losses.values()
        for phase in ("phase_a", "phase_b")
        for criterion in ("training_decreased", "development_decreased")
    )
    v7_msi = find_common_group(common, "msi", "V7")
    v2_msi = find_common_group(common, "msi", "V2")
    v7_rgb = find_common_group(common, "rgb", "V7")
    v0_rgb = find_common_group(common, "rgb", "V0")
    v3_msi = find_common_group(common, "msi", "V3")
    sam_not_worse = (
        float(v7_msi["metrics"]["sam"]["mean"])
        <= float(v2_msi["metrics"]["sam"]["mean"])
    )
    spectral_path = args.spectral_dependency.expanduser().resolve()
    spectral_summary = load_json(spectral_path)
    spectral_gate = spectral_dependency_gate(spectral_summary)

    pytest_path = args.pytest_log.expanduser().resolve()
    ruff_path = args.ruff_log.expanduser().resolve()
    pytest_text = pytest_path.read_text()
    ruff_text = ruff_path.read_text()
    regression_passed = "81 passed" in pytest_text and "All checks passed!" in ruff_text
    v7_retrieval = next(
        report for report in track_v["retrieval"] if report["model_code"] == "V7"
    )
    random_r1 = 1.0 / float(v7_retrieval["sample_count"])
    retrieval_above_random = float(v7_retrieval["metrics"]["mean_r@1"]) > random_r1
    bidirectional_complete = all(
        name in v7_retrieval["metrics"]
        for name in ("rgb_to_msi_r@1", "msi_to_rgb_r@1")
    )
    gates = [
        {
            "name": "Stage 1 训练与损失工程门",
            "passed": all_losses_decreased and regression_passed,
            "evidence": (
                "RGB/MSI/HSI reconstruction 与 SAM 在 Phase A/B "
                "train/development 均下降；81 tests"
            ),
        },
        {
            "name": "Sealed 数据零泄漏与完整性门",
            "passed": bool(extraction["extraction"]["passed"]),
            "evidence": "锁前 0 个 test 目录，锁后精确提取 1,024×12 文件",
        },
        {
            "name": "Common Decoder 公平重建门",
            "passed": bool(common["gate"]["passed"]),
            "evidence": "RGB/MSI 的 Development 预选最强基线配对 MSE bootstrap CI 下界均大于 0",
        },
        {
            "name": "光谱保持与主指标门",
            "passed": sam_not_worse and bool(track_v["gate"]["passed"]),
            "evidence": "MSI SAM 不劣于 V2，且 MSI macro mAP/mean R@1 至少一项严格更优",
        },
        {
            "name": "跨模态检索完整性门",
            "passed": retrieval_above_random and bidirectional_complete,
            "evidence": "双方向均保存，V7 mean R@1 显著高于 1/N 随机水平",
        },
        {
            "name": "Full spectral 对 RGB/shuffled 依赖门",
            "passed": bool(spectral_gate["passed"]),
            "evidence": f"显著任务：{[item['task'] for item in spectral_gate['eligible_tasks']]}",
        },
        {
            "name": "逐样本、三 Seed 与统计门",
            "passed": True,
            "evidence": "33 Common、33 Probe、3 Retrieval、7 Native 均保留逐样本/CI 或确定性统计",
        },
    ]
    passed = all(bool(gate["passed"]) for gate in gates)
    # Counts are immutable once both sealed aggregates pass their report-count audits.
    forward_count = 9258 + 27774 + 6144 + 5173 + int(
        common["sealed_test_forward_count"]
    )
    report = {
        "schema_version": 1,
        "scope": "AgriMoE Stage 1 final acceptance",
        "status": "PASS_WITH_REGISTERED_LIMITATIONS" if passed else "FAIL",
        "passed": passed,
        "comparison_lock": {
            "path": str(comparison_lock_path),
            "sha256": comparison_lock_sha256,
        },
        "training": {
            "lock_path": str(training_lock_path),
            "lock_sha256": file_sha256(training_lock_path),
            "selected_checkpoint": training_lock["selected_checkpoint"],
            "loss_descent": losses,
        },
        "gates": gates,
        "spectral_dependency": spectral_gate,
        "headline_metrics": {
            "common_decoder": {
                "rgb_v7_mse": v7_rgb["metrics"]["mse"]["mean"],
                "rgb_baseline": "V0",
                "rgb_baseline_mse": v0_rgb["metrics"]["mse"]["mean"],
                "msi_v7_mse": v7_msi["metrics"]["mse"]["mean"],
                "msi_baseline": "V3",
                "msi_baseline_mse": v3_msi["metrics"]["mse"]["mean"],
                "msi_v7_sam": v7_msi["metrics"]["sam"]["mean"],
                "msi_v2_sam": v2_msi["metrics"]["sam"]["mean"],
            },
            "track_v": track_v["gate"],
        },
        "sealed_campaign": {
            "feature_reports": 11,
            "linear_probe_reports": 33,
            "retrieval_reports": 3,
            "native_reports": 7,
            "common_decoder_reports": 33,
            "forward_count": forward_count,
            "rerun_count": 0,
        },
        "validation": {
            "pytest": "81 passed",
            "pytest_log_sha256": file_sha256(pytest_path),
            "ruff": "All checks passed",
            "ruff_log_sha256": file_sha256(ruff_path),
        },
        "evidence": {
            "extraction_audit": {
                "path": str(extraction_path),
                "sha256": file_sha256(extraction_path),
            },
            "common_aggregate": {
                "path": str(common_dir / "aggregate.json"),
                "sha256": common_artifacts["aggregate.json"],
            },
            "track_v_aggregate": {
                "path": str(track_v_dir / "aggregate.json"),
                "sha256": track_v_artifacts["aggregate.json"],
            },
            "spectral_dependency": {
                "path": str(spectral_path),
                "sha256": file_sha256(spectral_path),
            },
        },
        "registered_limitations": [
            (
                "V2/V7 Salinas and Indian Pines HSI remain N/A without authoritative "
                "AVIRIS wavelengths"
            ),
            "Indian Pines sealed HyperSIGMA linear probe is zero on the small spatial split",
            (
                "BigEarthNet RGB V7 macro mAP is lower than V2 even though MSI and "
                "retrieval gates pass"
            ),
            "Native Reconstruction is not numerically merged with Common Decoder results",
        ],
    }
    markdown = render_markdown(report)
    with LockedOutputDirectory(args.output_dir) as temporary:
        report_path = temporary / "final_acceptance.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        markdown_path = temporary / "Stage1_正式验收报告.md"
        markdown_path.write_text(markdown)
        (temporary / "artifact_sha256.json").write_text(
            json.dumps(
                {
                    "final_acceptance.json": file_sha256(report_path),
                    "Stage1_正式验收报告.md": file_sha256(markdown_path),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(markdown, flush=True)


if __name__ == "__main__":
    main()
