#!/usr/bin/env python3
"""Select a Scale3072 delivery candidate from complete Development only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import paired_stratified_bootstrap
from scripts.evaluate_qwen25_vl7b_development import EXPECTED_STATUS, resolve_path
from scripts.finalize_qwen25_vl7b_development import (
    checked_result,
    paired_differences,
    scored_primary,
)

ARMS = ("b1_warm_moe", "b2_warm_moe_gate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def select_delivery_candidate(
    checks: dict[str, dict[str, bool]], scores: dict[str, float]
) -> str | None:
    eligible = [arm for arm in ARMS if all(checks[arm].values())]
    if not eligible:
        return None
    return max(eligible, key=lambda arm: (scores[arm], arm == "b1_warm_moe"))


def arm_checks(
    protocol: dict[str, Any], result: dict[str, Any], metrics: dict[str, Any]
) -> dict[str, bool]:
    delivery = protocol["delivery_gates"]
    selection = protocol["selection_gates"]
    primary = metrics["primary"]
    return {
        "runner_checks_pass": all(result["checks"].values()),
        "macro_dataset_task_delivery": float(primary["macro_dataset_task"])
        >= float(delivery["minimum_macro_dataset_task"]),
        "generation_token_f1_delivery": float(primary["answer_mode"]["generation"])
        >= float(delivery["minimum_generation_token_f1"]),
        "short_task_correct_delivery": float(primary["answer_mode"]["short"])
        >= float(delivery["minimum_short_task_correct"]),
        "route_load_noncollapsed": min(result["routing"]["top_fractions"])
        >= float(selection["minimum_top_expert_fraction"]),
        "task_route_specialized": float(
            result["routing"]["task_expert_mutual_information"]
        )
        >= float(selection["minimum_task_expert_mutual_information"]),
        "visual_dependence_positive": float(
            result["visual_dependence"]["macro_dataset_task_drop"]
        )
        >= float(protocol["arm_gates"]["minimum_visual_ablation_drop"]),
        "visual_predictions_change": float(
            result["visual_dependence"]["prediction_change_fraction"]
        )
        >= float(protocol["arm_gates"]["minimum_visual_prediction_change_fraction"]),
        "deterministic_replay": float(
            result["stability"]["exact_prediction_replay_fraction"]
        )
        == 1.0
        and float(result["stability"]["maximum_routing_probability_difference"])
        <= float(protocol["arm_gates"]["maximum_replay_routing_difference"]),
        "development_only": int(result["policy_audit"]["parameter_updates"]) == 0
        and int(result["policy_audit"]["test_forwards"]) == 0,
    }


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Qwen2.5-VL-7B AgriMoE Scale3072 Development 报告",
        "",
        f"- 状态：`{report['status']}`",
        f"- 冻结候选：`{report['selected_candidate'] or '无'}`",
        "- 数据：完整 4,867 条 Development；Test forwards = 0。",
        "",
        "| 模型 | macro dataset-task | generation F1 | short correct |",
        "|---|---:|---:|---:|",
    ]
    for arm in ARMS:
        primary = report["arms"][arm]["metrics"]["primary"]
        lines.append(
            f"| {arm} | {primary['macro_dataset_task']:.10f} | "
            f"{primary['answer_mode']['generation']:.10f} | "
            f"{primary['answer_mode']['short']:.10f} |"
        )
    lines.extend(["", "## 交付门槛", ""])
    for arm in ARMS:
        lines.append(f"### {arm}")
        lines.extend(
            f"- {'✅' if passed else '❌'} `{name}`"
            for name, passed in report["decision_checks"][arm].items()
        )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    protocol_path = args.protocol.expanduser().resolve()
    observed_sha = sha256_file(protocol_path)
    if observed_sha != args.protocol_sha256:
        raise ValueError("Scale3072 Development protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise PermissionError("wrong Scale3072 Development protocol")
    expected_output = resolve_path(protocol["execution"]["final_report"])
    if args.output.expanduser().resolve() != expected_output:
        raise ValueError("final report path differs from registration")
    if expected_output.exists():
        raise FileExistsError(f"refusing to overwrite final report: {expected_output}")

    results: dict[str, dict[str, Any]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    scored: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS:
        result, rows = checked_result(protocol, arm)
        results[arm] = result
        metrics[arm], scored[arm] = scored_primary(rows)

    paired = paired_differences(scored["b2_warm_moe_gate"], scored["b1_warm_moe"])
    bootstrap = paired_stratified_bootstrap(
        scored["b2_warm_moe_gate"],
        scored["b1_warm_moe"],
        metric="primary_score",
        repeats=int(protocol["selection_gates"]["bootstrap_repeats"]),
        seed=int(protocol["selection_gates"]["bootstrap_seed"]),
    )
    checks = {
        arm: arm_checks(protocol, results[arm], metrics[arm]) for arm in ARMS
    }
    b1_resources = results["b1_warm_moe"]["resources"]
    b2_resources = results["b2_warm_moe_gate"]["resources"]
    checks["b2_warm_moe_gate"].update(
        {
            "gate_memory_overhead_acceptable": float(b2_resources["peak_memory_mib"])
            / max(float(b1_resources["peak_memory_mib"]), 1e-9)
            <= float(protocol["selection_gates"]["maximum_peak_memory_ratio"]),
            "gate_runtime_overhead_acceptable": float(b2_resources["elapsed_seconds"])
            / max(float(b1_resources["elapsed_seconds"]), 1e-9)
            <= float(protocol["selection_gates"]["maximum_elapsed_time_ratio"]),
            "gate_no_severe_task_regression": float(
                paired["minimum_dataset_task_difference"]
            )
            >= float(protocol["selection_gates"]["minimum_dataset_task_difference"]),
        }
    )
    scores = {
        arm: float(metrics[arm]["primary"]["macro_dataset_task"]) for arm in ARMS
    }
    selected = select_delivery_candidate(checks, scores)
    status = (
        "QWEN25_VL7B_SCALE3072_DEVELOPMENT_CANDIDATE_FROZEN"
        if selected
        else "QWEN25_VL7B_SCALE3072_DEVELOPMENT_NO_DELIVERY_CANDIDATE"
    )
    report = {
        "format_version": 1,
        "status": status,
        "scope": "Scale3072 B1/B2 answer-mode gate selection on complete Development",
        "protocol": {"path": str(protocol_path), "sha256": observed_sha},
        "sample_count": 4_867,
        "selected_candidate": selected,
        "delivery_gates": protocol["delivery_gates"],
        "arms": {
            arm: {
                "metrics": metrics[arm],
                "routing": results[arm]["routing"],
                "visual_dependence": results[arm]["visual_dependence"],
                "stability": results[arm]["stability"],
                "resources": results[arm]["resources"],
                "checkpoint": results[arm]["audit"]["checkpoint"],
                "result_sha256": sha256_file(
                    resolve_path(protocol["execution"]["outputs"][arm]) / "result.json"
                ),
            }
            for arm in ARMS
        },
        "gate_comparison_b2_minus_b1": {
            "macro_dataset_task_difference": scores["b2_warm_moe_gate"]
            - scores["b1_warm_moe"],
            "paired_bootstrap": bootstrap,
            **paired,
        },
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
                "scores": scores,
                "gate_comparison_b2_minus_b1": report[
                    "gate_comparison_b2_minus_b1"
                ],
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
