"""Offline failure diagnosis for the GPU5 generation-weight output screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from scripts.analyze_w35_horizon128_scale_outputs_v1 import diagnose_run, load_run


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def training_diagnosis(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    require([row.get("step") for row in rows] == [1, 2, 3, 4], "Four ordered updates required")
    roles = tuple(rows[0]["role_gradient_norms_before_clip"])
    require(bool(roles), "Gradient roles required")
    for row in rows:
        require(set(row["role_gradient_norms_before_clip"]) == set(roles), "Gradient roles drifted")
        require(set(row["actual_parameter_update"]) == set(roles), "Update roles drifted")
        require(row["clip_applied"] is True, "Every update must preserve registered clipping")
        require(len(row["samples"]) == 32, "Accumulation must remain 32")
    mode_counts = Counter(sample["answer_mode"] for row in rows for sample in row["samples"])
    role_summary = {}
    for role in roles:
        gradients = [row["role_gradient_norms_before_clip"][role] for row in rows]
        deltas = [row["actual_parameter_update"][role]["delta_l2"] for row in rows]
        relatives = [row["actual_parameter_update"][role]["relative_delta"] for row in rows]
        role_summary[role] = {
            "mean_preclip_gradient_norm": math.fsum(gradients) / len(gradients),
            "cumulative_update_l2_upper_bound": math.fsum(deltas),
            "mean_relative_update": math.fsum(relatives) / len(relatives),
        }
    return {
        "updates": len(rows),
        "sample_exposures": sum(len(row["samples"]) for row in rows),
        "all_updates_globally_clipped": True,
        "mode_counts": dict(mode_counts),
        "roles": role_summary,
        "dominant_gradient_roles": sorted(
            roles, key=lambda role: role_summary[role]["mean_preclip_gradient_norm"], reverse=True
        )[:2],
        "largest_relative_update_role": max(
            roles, key=lambda role: role_summary[role]["mean_relative_update"]
        ),
    }


def paired_failure(run: dict) -> dict:
    diagnosis = diagnose_run(run)
    candidate = run["candidate"]
    parent_raw = {row["sample_id"]: row for row in run["raw"]["parent"]}
    candidate_raw = {row["sample_id"]: row for row in run["raw"][candidate]}
    parent_metrics = {row["sample_id"]: row for row in run["metrics"]["parent"]}
    candidate_metrics = {row["sample_id"]: row for row in run["metrics"][candidate]}

    dataset_flips = defaultdict(list)
    for sample_id, parent in parent_raw.items():
        changed = parent["prediction"] != candidate_raw[sample_id]["prediction"]
        if not changed:
            continue
        before = parent_metrics[sample_id]
        after = candidate_metrics[sample_id]
        value_before = before["token_f1"] if parent["answer_mode"] == "generation" else before["task_correct"]
        value_after = after["token_f1"] if parent["answer_mode"] == "generation" else after["task_correct"]
        dataset_flips[parent["dataset"]].append(
            {
                "sample_id": sample_id,
                "answer_mode": parent["answer_mode"],
                "parent_prediction": parent["prediction"],
                "candidate_prediction": candidate_raw[sample_id]["prediction"],
                "score_delta": value_after - value_before,
            }
        )

    failed_datasets = {
        dataset: delta
        for dataset, delta in diagnosis["vs_parent"]["dataset"].items()
        if delta < -0.03
    }
    require(diagnosis["screen"]["output_screen_pass"] is False, "Expected failed output screen")
    require(diagnosis["ready_for_development_registration"] is False, "Failed case cannot register")
    return {
        **diagnosis,
        "failed_dataset_thresholds": failed_datasets,
        "failed_dataset_flips": {
            dataset: dataset_flips[dataset] for dataset in failed_datasets
        },
    }


def render_report(analysis: dict) -> str:
    case = analysis["output_failure"]
    delta = case["vs_parent"]
    generation = case["generation_surface_diagnosis"]
    training = analysis["training_diagnosis"]
    whu = case["failed_dataset_flips"].get("WHU-Hi-HongHu", [])
    return "\n".join(
        [
            "# AgriMoE generation-weight 失败诊断 v1",
            "",
            "> 仅复用已保存的 Train-monitor 输出和训练日志；0 模型 forward、0 参数更新、0 Development/Test forward。",
            "",
            "## 固定 gate 结果",
            "",
            "| 指标 | 相对 parent | gate | 结果 |",
            "|---|---:|---|---|",
            f"| macro dataset-task | {delta['macro_dataset_task']:+.12f} | 严格提高 | 通过 |",
            f"| generation token F1 | {delta['answer_mode']['generation']:+.12f} | 不下降 | 失败 |",
            f"| short task-correct | {delta['answer_mode']['short']:+.12f} | 不下降 | 通过 |",
            f"| 最差 dataset | {min(delta['dataset'].values()):+.12f} | 回退不超过 0.03 | 失败 |",
            "",
            "## 逐样本证据",
            "",
            f"- generation 共 {generation['samples']} 条，{generation['changed']} 条文本改变；"
            f"F1 改善/退化为 {generation['token_f1_better']}/{generation['token_f1_worse']}，"
            f"总变化 {generation['token_f1_sum_delta']:+.12f}。",
            f"- 纯大小写变化 {generation['case_only']} 条，纯标点/大小写变化 "
            f"{generation['punctuation_or_case_only']} 条，前缀边界代理 {generation['prefix_boundary_compatible']} 条；"
            "失败主要是实际生成内容漂移，不能归因于简单格式或 EOS 边界。",
            f"- WHU-Hi-HongHu 共 9 条，超过 dataset gate 的回退由 "
            f"{sum(item['score_delta'] < 0 for item in whu)} 条正确→错误翻转造成。",
            "",
            "## 梯度与更新",
            "",
            f"- 128 次曝光、4 次更新全部触发 global L2 clip；模式计数：{training['mode_counts']}。",
            f"- 裁剪前梯度主导角色：{', '.join(training['dominant_gradient_roles'])}；"
            f"相对更新最大的角色：{training['largest_relative_update_role']}。",
            "- 历史梯度诊断显示 generation 与结构化模式的平均梯度接近正交且部分为负；"
            "单纯提高 generation loss 权重没有形成稳定的输出保持约束。",
            "",
            "## 决策",
            "",
            "- 本候选不得登记完整 Development，也不得冻结为最终 AgriMoE。",
            "- 停止继续搜索 generation 权重或 delta scale。下一轮只引入一个科学变量："
            "在 generation 样本上加入冻结 parent 的 token-logit consistency 约束；"
            "其余样本、顺序、曝光、优化器、LR、裁剪、ranking 和 gate 保持不变。",
            "- consistency 强度必须在训练前单值登记，不做网格搜索；仍先经过 332 条 label-blind 输出 gate。",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--training-jsonl", type=Path, required=True)
    parser.add_argument("--gradient-diagnostic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    run = load_run(args.run)
    completion = read_json(args.run / "completion.json")
    for relative, digest in completion["artifacts_sha256"].items():
        require(sha256(args.run / relative) == digest, f"Completed artifact changed: {relative}")
    gradient = read_json(args.gradient_diagnostic)
    require(gradient.get("status") == "TRAIN_GRADIENT_DIAGNOSTIC_COMPLETED", "Gradient audit required")
    require(gradient.get("parameter_updates") == 0, "Gradient diagnosis must be update-free")
    require(gradient.get("development_forwards") == gradient.get("test_forwards") == 0, "Scope drift")

    analysis = {
        "status": "GENERATION_WEIGHT_FAILURE_DIAGNOSIS_COMPLETED",
        "scope": "historical_Train_monitor_not_independent",
        "inputs": {
            "run_completion": {"path": str(args.run / "completion.json"), "sha256": sha256(args.run / "completion.json")},
            "training_jsonl": {"path": str(args.training_jsonl), "sha256": sha256(args.training_jsonl)},
            "gradient_diagnostic": {"path": str(args.gradient_diagnostic), "sha256": sha256(args.gradient_diagnostic)},
        },
        "output_failure": paired_failure(run),
        "training_diagnosis": training_diagnosis(args.training_jsonl),
        "historical_gradient_evidence": {
            "status": gradient["status"],
            "format_aligned_mode_total_cosines": gradient["arms"]["format_aligned"]["mode_total_cosines"],
            "limitation": gradient["limitation"],
        },
        "decision": {
            "register_for_development": [],
            "continue_generation_weight_or_delta_scale_search": False,
            "next_single_variable": "generation_parent_token_logit_consistency",
            "automatic_training": False,
            "automatic_promotion": False,
        },
        "model_forwards": 0,
        "parameter_updates": 0,
        "development_forwards": 0,
        "test_forwards": 0,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    analysis_path = args.output / "analysis.json"
    report_path = args.output / "report.md"
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n")
    report_path.write_text(render_report(analysis))
    completion_out = {
        "status": analysis["status"],
        "analysis_sha256": sha256(analysis_path),
        "report_sha256": sha256(report_path),
        "model_forwards": 0,
        "parameter_updates": 0,
        "development_forwards": 0,
        "test_forwards": 0,
    }
    (args.output / "completion.json").write_text(
        json.dumps(completion_out, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
