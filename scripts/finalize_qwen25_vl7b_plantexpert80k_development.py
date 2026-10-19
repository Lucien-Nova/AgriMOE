#!/usr/bin/env python3
"""Finalize the single RGB-80k Development candidate without accessing Test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.evaluate_qwen25_vl7b_development import EXPECTED_STATUS, resolve_path
from scripts.finalize_qwen25_vl7b_development import checked_result, scored_primary
from scripts.finalize_qwen25_vl7b_scale3072_development import arm_checks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def select_candidate(arm: str, checks: dict[str, bool]) -> str | None:
    return arm if all(checks.values()) else None


def markdown_report(report: dict[str, Any]) -> str:
    arm = report["arm"]
    primary = report["metrics"]["primary"]
    lines = [
        "# Qwen2.5-VL-7B AgriMoE PlantExpertVQA-80k Development 报告",
        "",
        f"- 状态：`{report['status']}`",
        f"- 冻结候选：`{report['selected_candidate'] or '无'}`",
        "- 数据：完整4,867条Development；Test forwards = 0。",
        "",
        "| 模型 | macro dataset-task | generation F1 | short correct |",
        "|---|---:|---:|---:|",
        (
            f"| {arm} | {primary['macro_dataset_task']:.10f} | "
            f"{primary['answer_mode']['generation']:.10f} | "
            f"{primary['answer_mode']['short']:.10f} |"
        ),
        "",
        "## 交付门槛",
        "",
    ]
    lines.extend(
        f"- {'✅' if passed else '❌'} `{name}`"
        for name, passed in report["decision_checks"].items()
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    protocol_path = args.protocol.expanduser().resolve()
    observed_sha = sha256_file(protocol_path)
    if observed_sha != args.protocol_sha256:
        raise ValueError("RGB-80k Development protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise PermissionError("wrong RGB-80k Development protocol")
    expected_output = resolve_path(protocol["execution"]["final_report"])
    if args.output.expanduser().resolve() != expected_output:
        raise ValueError("final report path differs from registration")
    if expected_output.exists():
        raise FileExistsError(f"refusing to overwrite final report: {expected_output}")
    arms = tuple(protocol["candidates"])
    if len(arms) != 1:
        raise ValueError("RGB-80k finalizer requires exactly one candidate")
    arm = arms[0]
    result, rows = checked_result(protocol, arm)
    metrics, _ = scored_primary(rows)
    checks = arm_checks(protocol, result, metrics)
    selected = select_candidate(arm, checks)
    status = (
        "QWEN25_VL7B_PLANTEXPERT80K_DEVELOPMENT_CANDIDATE_FROZEN"
        if selected
        else "QWEN25_VL7B_PLANTEXPERT80K_DEVELOPMENT_NO_DELIVERY_CANDIDATE"
    )
    report = {
        "format_version": 1,
        "status": status,
        "scope": "RGB-80k candidate selection on complete Development only",
        "protocol": {"path": str(protocol_path), "sha256": observed_sha},
        "sample_count": 4_867,
        "arm": arm,
        "selected_candidate": selected,
        "delivery_gates": protocol["delivery_gates"],
        "metrics": metrics,
        "routing": result["routing"],
        "visual_dependence": result["visual_dependence"],
        "stability": result["stability"],
        "resources": result["resources"],
        "checkpoint": result["audit"]["checkpoint"],
        "result_sha256": sha256_file(
            resolve_path(protocol["execution"]["outputs"][arm]) / "result.json"
        ),
        "decision_checks": checks,
        "policy_audit": {
            "partition": "development",
            "parameter_updates": 0,
            "test_forwards": 0,
            "test_for_model_selection": False,
        },
    }
    expected_output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(expected_output, report)
    markdown_path = expected_output.with_suffix(".md")
    markdown_path.write_text(markdown_report(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": status,
                "selected_candidate": selected,
                "primary": metrics["primary"],
                "decision_checks": checks,
                "report": str(expected_output),
                "markdown": str(markdown_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
