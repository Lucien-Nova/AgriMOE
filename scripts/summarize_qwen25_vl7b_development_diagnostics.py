#!/usr/bin/env python3
"""Aggregate complete Qwen2.5-VL-7B Development diagnostics without Test access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / "outputs/qwen25_vl7b_development_comparison_20260920_v1/report.json"
DEFAULT_C1 = (
    ROOT / "outputs/qwen25_vl7b_development_c1_comparison_20260920_v1/report.json"
)
DEFAULT_NATIVE_DENSE = (
    ROOT
    / "outputs/qwen25_vl7b_native_dense_development_comparison_20260920_v1/report.json"
)
DEFAULT_SCALE = (
    ROOT
    / "outputs/qwen25_vl7b_scale3072_development_comparison_20260920_v1/report.json"
)
DEFAULT_OUTPUT = (
    ROOT / "outputs/qwen25_vl7b_development_diagnostic_matrix_20260920_v1/report.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--c1", type=Path, default=DEFAULT_C1)
    parser.add_argument("--native-dense", type=Path, default=DEFAULT_NATIVE_DENSE)
    parser.add_argument("--scale", type=Path, default=DEFAULT_SCALE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def validate_report(
    report: dict[str, Any], *, label: str, expected_arms: set[str]
) -> None:
    policy = report.get("policy_audit", {})
    if (
        int(report.get("sample_count", -1)) != 4_867
        or set(report.get("arms", {})) != expected_arms
        or policy.get("partition") != "development"
        or int(policy.get("parameter_updates", -1)) != 0
        or int(policy.get("test_forwards", -1)) != 0
        or policy.get("test_for_model_selection") is not False
    ):
        raise ValueError(f"{label} is not a complete Development-only report")


def primary(report: dict[str, Any], arm: str) -> dict[str, Any]:
    return report["arms"][arm]["metrics"]["primary"]


def score_row(
    *,
    label: str,
    report: dict[str, Any],
    arm: str,
    stage_exposures: int,
    optimizer_updates: int,
) -> dict[str, Any]:
    values = primary(report, arm)
    routing = report["arms"][arm].get("routing")
    visual = report["arms"][arm]["visual_dependence"]
    return {
        "label": label,
        "arm": arm,
        "stage_train_exposures": stage_exposures,
        "stage_optimizer_updates": optimizer_updates,
        "macro_dataset_task": float(values["macro_dataset_task"]),
        "generation_token_f1": float(values["answer_mode"]["generation"]),
        "short_task_correct": float(values["answer_mode"]["short"]),
        "visual_ablation_drop": float(visual["macro_dataset_task_drop"]),
        "visual_prediction_change_fraction": float(
            visual["prediction_change_fraction"]
        ),
        "task_route_mutual_information": (
            None
            if routing is None
            else float(routing["task_expert_mutual_information"])
        ),
    }


def macro_difference(
    candidate_report: dict[str, Any],
    candidate_arm: str,
    baseline_report: dict[str, Any],
    baseline_arm: str,
) -> float:
    return float(primary(candidate_report, candidate_arm)["macro_dataset_task"]) - float(
        primary(baseline_report, baseline_arm)["macro_dataset_task"]
    )


def build_summary(
    base: dict[str, Any],
    c1: dict[str, Any],
    native_dense: dict[str, Any],
    scale: dict[str, Any],
) -> dict[str, Any]:
    validate_report(
        base,
        label="initial B0/B1",
        expected_arms={"b0_dense_continue", "b1_warm_moe"},
    )
    validate_report(
        c1,
        label="C1 answer-mode repair",
        expected_arms={"b0_dense_continue", "b1_warm_moe"},
    )
    validate_report(
        native_dense,
        label="native/Dense",
        expected_arms={"a0_native", "a1_dense_bridge"},
    )
    validate_report(
        scale,
        label="Scale3072",
        expected_arms={"b1_warm_moe", "b2_warm_moe_gate"},
    )
    selected = scale.get("selected_candidate")
    if selected not in {None, "b1_warm_moe", "b2_warm_moe_gate"}:
        raise ValueError("Scale3072 selected candidate is invalid")
    matrix = [
        score_row(
            label="A0 native VLM",
            report=native_dense,
            arm="a0_native",
            stage_exposures=768,
            optimizer_updates=96,
        ),
        score_row(
            label="A1 Dense Bridge",
            report=native_dense,
            arm="a1_dense_bridge",
            stage_exposures=768,
            optimizer_updates=96,
        ),
        score_row(
            label="B0 continued Dense",
            report=base,
            arm="b0_dense_continue",
            stage_exposures=768,
            optimizer_updates=96,
        ),
        score_row(
            label="B1 initial warm MoE",
            report=base,
            arm="b1_warm_moe",
            stage_exposures=768,
            optimizer_updates=96,
        ),
        score_row(
            label="C1 repaired warm MoE",
            report=c1,
            arm="b1_warm_moe",
            stage_exposures=768,
            optimizer_updates=96,
        ),
        score_row(
            label="Scale3072 B1 no gate",
            report=scale,
            arm="b1_warm_moe",
            stage_exposures=3_072,
            optimizer_updates=384,
        ),
        score_row(
            label="Scale3072 B2 gate",
            report=scale,
            arm="b2_warm_moe_gate",
            stage_exposures=3_072,
            optimizer_updates=384,
        ),
    ]
    delivery_ready = selected is not None
    return {
        "format_version": 1,
        "status": (
            "QWEN25_VL7B_RGB_DELIVERY_CANDIDATE_READY_FOR_MULTIMODAL_EXTENSION"
            if delivery_ready
            else "QWEN25_VL7B_RGB_NO_DELIVERY_CANDIDATE"
        ),
        "scope": "complete 4,867-sample Development diagnostic matrix; no Test",
        "sample_count": 4_867,
        "score_matrix": matrix,
        "causal_differences": {
            "dense_bridge_minus_native": macro_difference(
                native_dense, "a1_dense_bridge", native_dense, "a0_native"
            ),
            "initial_moe_minus_continued_dense": macro_difference(
                base, "b1_warm_moe", base, "b0_dense_continue"
            ),
            "answer_mode_repair_c1_minus_initial_moe": macro_difference(
                c1, "b1_warm_moe", base, "b1_warm_moe"
            ),
            "scale3072_b1_minus_c1": macro_difference(
                scale, "b1_warm_moe", c1, "b1_warm_moe"
            ),
            "answer_gate_b2_minus_b1": macro_difference(
                scale, "b2_warm_moe_gate", scale, "b1_warm_moe"
            ),
        },
        "pre_registered_scale_selected_candidate": selected,
        "multimodal_extension_authorized": delivery_ready,
        "next_stage": (
            "MSI_HSI_PAIRED_TRAIN_ONLY_EXTENSION"
            if delivery_ready
            else "RETURN_TO_RGB_TRAIN_ONLY_TUNING"
        ),
        "policy_audit": {
            "partition": "development",
            "parameter_updates": 0,
            "test_forwards": 0,
            "test_for_model_selection": False,
        },
    }


def checked_report(path: Path, label: str) -> tuple[dict[str, Any], dict[str, str]]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} report is missing: {resolved}")
    report = json.loads(resolved.read_text())
    protocol_spec = report.get("protocol", {})
    protocol_path = Path(protocol_spec.get("path", "")).expanduser().resolve()
    if not protocol_path.is_file() or sha256_file(protocol_path) != protocol_spec.get(
        "sha256"
    ):
        raise ValueError(f"{label} protocol identity differs")
    protocol = json.loads(protocol_path.read_text())
    manifest = protocol.get("inputs", {}).get("manifest", {})
    if int(manifest.get("record_count", -1)) != 4_867:
        raise ValueError(f"{label} protocol does not use the complete Development manifest")
    return report, {
        "report_path": str(resolved),
        "report_sha256": sha256_file(resolved),
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_spec["sha256"],
        "manifest_sha256": str(manifest["sha256"]),
        "ordered_identity_sha256": str(manifest["ordered_identity_sha256"]),
    }


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Qwen2.5-VL-7B AgriMoE 完整 Development 诊断矩阵",
        "",
        f"- 状态：`{report['status']}`",
        f"- Scale3072预注册候选：`{report['pre_registered_scale_selected_candidate'] or '无'}`",
        f"- 下一阶段：`{report['next_stage']}`",
        "- 数据边界：4,867条Development；Test forwards = 0。",
        "",
        "| 阶段 | macro dataset-task | generation F1 | short correct | visual drop | route MI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["score_matrix"]:
        route = row["task_route_mutual_information"]
        route_text = "N/A" if route is None else f"{route:.10f}"
        lines.append(
            f"| {row['label']} | {row['macro_dataset_task']:.10f} | "
            f"{row['generation_token_f1']:.10f} | "
            f"{row['short_task_correct']:.10f} | "
            f"{row['visual_ablation_drop']:.10f} | {route_text} |"
        )
    lines.extend(["", "## 单变量差值", ""])
    lines.extend(
        f"- `{name}`：{value:.10f}"
        for name, value in report["causal_differences"].items()
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite diagnostic report: {output}")
    paths = {
        "initial_b0_b1": args.base,
        "answer_mode_repair_c1": args.c1,
        "native_dense": args.native_dense,
        "scale3072": args.scale,
    }
    reports: dict[str, dict[str, Any]] = {}
    sources: dict[str, dict[str, str]] = {}
    for label, path in paths.items():
        reports[label], sources[label] = checked_report(path, label)
    manifest_identities = {
        (source["manifest_sha256"], source["ordered_identity_sha256"])
        for source in sources.values()
    }
    if len(manifest_identities) != 1:
        raise ValueError("Development reports do not share one frozen manifest identity")
    summary = build_summary(
        reports["initial_b0_b1"],
        reports["answer_mode_repair_c1"],
        reports["native_dense"],
        reports["scale3072"],
    )
    summary["sources"] = sources
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, summary)
    markdown = output.with_suffix(".md")
    markdown.write_text(markdown_report(summary), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": summary["status"],
                "selected_candidate": summary["pre_registered_scale_selected_candidate"],
                "next_stage": summary["next_stage"],
                "output": str(output),
                "markdown": str(markdown),
                "test_forwards": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
