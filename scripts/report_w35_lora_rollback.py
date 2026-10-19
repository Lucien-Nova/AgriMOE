"""CPU-only terminal audit/report; never launches or promotes another model."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scripts import evaluate_w35_lora_rollback as runner
from scripts.evaluate_w35_label_blind_development import checked, sha256, write_json
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge


def primary_difference(candidate: dict, control: dict) -> dict:
    groups = ("dataset_task", "answer_mode", "dataset")
    if any(set(candidate[k]) != set(control[k]) for k in groups):
        raise ValueError("Primary comparison coverage differs")
    return {"macro_dataset_task": candidate["macro_dataset_task"] - control["macro_dataset_task"],
            "micro": candidate["micro"] - control["micro"],
            **{key: {name: value - control[key][name] for name, value in candidate[key].items()}
               for key in groups}}


def diagnostic_screen(difference: dict) -> dict:
    mode = difference["answer_mode"]
    criteria = {"macro_strictly_better": difference["macro_dataset_task"] > 0,
                "short_not_lower": mode["short"] >= 0,
                "generation_not_lower": mode["generation"] >= 0,
                "no_mode_drop_over_002": all(v >= -.02 for v in mode.values()),
                "no_dataset_drop_over_003": all(v >= -.03 for v in difference["dataset"].values())}
    return {"criteria": criteria, "favorable_rollback_signal": all(criteria.values()),
            "automatic_training": False, "automatic_promotion": False,
            "scope": "Engineering screen versus lowLR10, not full Development acceptance; "
                     "rollback is not equivalent to frozen-LoRA training."}


def paired_scores(control: list[dict], candidate: list[dict]) -> dict:
    if (not control or len(control) != len(candidate)
            or len({r["sample_id"] for r in control}) != len(control)):
        raise ValueError("Unique complete paired scores required")
    groups = defaultdict(list)
    for left, right in zip(control, candidate):
        if any(left[k] != right[k] for k in
               ("sample_id", "dataset", "task_category", "answer_mode")):
            raise ValueError("Paired score identity/order differs")
        for key in ("answer_mode", "dataset"):
            groups[(key, left[key])].append((left, right))
        task = f"{left['dataset']}::{left['task_category']}"
        groups[("dataset_task", task)].append((left, right))
    result = {"answer_mode": {}, "dataset": {}, "dataset_task": {}}
    for (kind, name), pairs in groups.items():
        differences = [right["token_f1"] - left["token_f1"]
                       if left["answer_mode"] == "generation"
                       else right["task_correct"] - left["task_correct"] for left, right in pairs]
        value = {"n": len(pairs), "candidate_better": sum(d > 0 for d in differences),
                 "equal": sum(d == 0 for d in differences),
                 "candidate_worse": sum(d < 0 for d in differences)}
        if all(left["answer_mode"] != "generation" for left, _ in pairs):
            value.update(
                control_correct=sum(int(left["task_correct"]) for left, _ in pairs),
                candidate_correct=sum(int(right["task_correct"]) for _, right in pairs),
                correct_to_incorrect=sum(left["task_correct"] == 1 and right["task_correct"] == 0
                                         for left, right in pairs),
                incorrect_to_correct=sum(left["task_correct"] == 0 and right["task_correct"] == 1
                                         for left, right in pairs),
            )
        result[kind][name] = value
    return result


def read_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 332 or len({r["sample_id"] for r in rows}) != 332:
        raise ValueError("Expected all332 unique rows")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--implementation-sha256", required=True)
    args = parser.parse_args()
    checked({"path": __file__, "sha256": args.implementation_sha256})
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("Reporter must not expose a GPU")
    config, bound = runner.load_registration(args.config, args.sha256, "cpu")
    out = ROOT / config["output"]
    if any((out / name).exists() for name in ("analysis.json", "report.md")):
        raise FileExistsError("Refusing to overwrite a previous terminal report")
    completion = json.loads((out / "completion.json").read_text())
    runner.source.require_fields(completion, {
        "status": "COMPLETED", "config_sha256": args.sha256, "sample_count": 332,
        **runner.ZERO_WORK, "automatic_promotion": False,
    }, "Terminal completion")
    required_artifacts = {"cpu_audit.json", "gpu/resource_launch.json", "gpu/identity.json",
                          "gpu/lora_step0_composite.pt", "gpu/restoration.json"}
    required_artifacts.update(f"gpu/{case}_{kind}.jsonl"
                              for case in runner.CASES for kind in ("raw", "scored"))
    if set(completion["artifacts_sha256"]) != required_artifacts:
        raise ValueError("Terminal artifact digest coverage differs")
    for name, digest in completion["artifacts_sha256"].items():
        path = (out / name).resolve()
        if out.resolve() not in path.parents:
            raise ValueError("Completion artifact escaped its directory")
        checked({"path": str(path), "sha256": digest})
    result_path = checked({"path": str(out / "result.json"),
                           "sha256": completion["result_sha256"]})
    result = json.loads(result_path.read_text())
    runner.source.require_fields(result, {
        "status": "TRAIN_LORA_ROLLBACK_COMPLETED", "config_sha256": args.sha256,
        "sample_count": 332, "sample_request_budget": 664,
        "all_case_raw_prediction_barrier_before_scoring": True, "model_collected": True,
        **runner.ZERO_WORK, "automatic_promotion": False,
    }, "Terminal result")
    if set(result["cases"]) != set(runner.CASES):
        raise ValueError("Exactly two registered cases required")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    install_registered_bridge(checked(bound["frozen"]["runtime_snapshot"]))
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import w35_visual_dependence as visual

    metrics, raw = {}, {}
    for name in runner.CASES:
        raw[name] = read_rows(out / "gpu" / f"{name}_raw.jsonl")
        scored = read_rows(out / "gpu" / f"{name}_scored.jsonl")
        if (any("reference" in r or "answer" in r for r in raw[name])
                or [{k: v for k, v in r.items() if k != "reference"} for r in scored] != raw[name]):
            raise ValueError("Raw/scored output barrier or identity differs")
        metrics[name] = common.grouped_metrics(scored)
        if metrics[name] != result["cases"][name]["metrics"]:
            raise ValueError("Full stored metrics did not reproduce")
    low, candidate = (metrics[name] for name in runner.CASES)
    parent = result["parent_metrics_reused_without_new_forwards"]
    prior = runner.source.read_bound(config["input_result"])
    if (parent != prior["cases"]["parent"]["metrics"]["matched"]
            or low != prior["cases"][runner.CASES[0]]["metrics"]["matched"]):
        raise ValueError("Parent or lowLR10 source attribution differs")
    sensitivity = visual.paired_visual_summary(*(raw[name] for name in runner.CASES))
    sensitivity["intervention"] = "LoRA step10 -> step0; NOT a visual intervention"
    if sensitivity != result["label_free_prediction_sensitivity"]:
        raise ValueError("Prediction sensitivity did not reproduce")
    delta = primary_difference(candidate["primary"], low["primary"])
    analysis = {"status": "LOCAL_CPU_TERMINAL_AUDIT_PASS", "config_sha256": args.sha256,
                "source_result_sha256": completion["result_sha256"],
                "reporter_sha256": args.implementation_sha256,
                "artifact_hashes_checked": len(completion["artifacts_sha256"]),
                "new_model_forwards": 0, **runner.ZERO_WORK,
                "automatic_promotion": False, "versus_lowLR10": delta,
                "versus_parent": primary_difference(candidate["primary"], parent["primary"]),
                "diagnostic_screen": diagnostic_screen(delta),
                "paired_vs_lowLR10": paired_scores(low["overall"]["per_sample"],
                                                   candidate["overall"]["per_sample"]),
                "prediction_sensitivity": sensitivity,
                "independent_agent_review": "Not performed; attempted agent had a capacity error."}
    write_json(out / "analysis.json", analysis)
    lines = ["# AgriMoE LoRA 单角色回退诊断：完整结果", "",
             "> 本报告由完成后的只读CPU审计生成，不是独立验证、正式Test或最终模型验收。", "",
             "## 1. 三个完整方案的比较", "",
             "固定332条历史Train-monitor、22个dataset×task_category组。generation用token F1，"
             "其他模式用task-correct；先任务组内平均，再22组等权，不另按答案模式拆组。"
             "父模型引用已完成结果，低LR10在本轮逐条重放，回退案例仅144个LoRA张量使用step0。", "",
             "| 权重方案 | macro | generation F1 | short（109） | choice（4） | "
             "numeric（25） | range（16） |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, value in (("父模型（引用）", parent), ("低LR10（重放）", low),
                        ("低LR10，仅LoRA回退step0", candidate)):
        primary = value["primary"]
        modes = primary["answer_mode"]
        counts = [f"{round(modes[m]*n)}/{n}" for m, n in
                  (("short", 109), ("choice", 4), ("numeric", 25), ("numeric_range", 16))]
        lines.append(f"| {name} | {primary['macro_dataset_task']:.9f} | "
                     f"{modes['generation']:.9f} | " + " | ".join(counts) + " |")
    lines += ["", "## 2. 已登记工程筛选（不是最终gate）", "",
              "| 条件（相对低LR10） | 通过 |", "|---|---|"]
    for name, passed in analysis["diagnostic_screen"]["criteria"].items():
        lines.append(f"| {name} | {'是' if passed else '否'} |")
    favorable = analysis["diagnostic_screen"]["favorable_rollback_signal"]
    lines += ["", ("本次通过有利回退信号筛选，仅支持考虑另行登记冻结LoRA训练对照。" if favorable
                   else "本次未通过有利回退信号筛选，不沿本次回退直接晋升或自动开训。"),
              "**当前不晋升最终模型。** 回退共同训练后的参数并不等价于训练时始终冻结LoRA，"
              "不能证明LoRA是唯一根因。", "", "## 3. 分模式成对变化", "",
              "下表方向为低LR10→回退案例；generation统计逐样本F1升降，其他模式统计正确性。", "",
              "| 模式 | n | 更好 | 相同 | 更差 |", "|---|---:|---:|---:|---:|"]
    for mode, value in analysis["paired_vs_lowLR10"]["answer_mode"].items():
        lines.append(f"| {mode} | {value['n']} | {value['candidate_better']} | "
                     f"{value['equal']} | {value['candidate_worse']} |")
    lines += ["", "## 4. 分数据集样本平均主分", "",
              "此处是各数据集样本平均，不是任务等权macro。", "",
              "| 数据集 | 父模型 | 低LR10 | 回退案例 | 回退−低LR10 |", "|---|---:|---:|---:|---:|"]
    for name, value in candidate["primary"]["dataset"].items():
        lines.append(f"| {name} | {parent['primary']['dataset'][name]:.9f} | "
                     f"{low['primary']['dataset'][name]:.9f} | {value:.9f} | "
                     f"{delta['dataset'][name]:+.9f} |")
    sensitivity_all = sensitivity["overall"]
    lines += ["", "## 5. 无标签敏感性与局限", "",
              f"原始输出改变 {sensitivity_all['raw_prediction_changed_count']}/332；候选赢家改变 "
              f"{sensitivity_all['candidate_winner_changed_count']}/93。原始文本/margin变化不等于准确率，"
              "margin不是概率。所有模式、数据集和22任务组差异详见 "
              "[analysis.json](analysis.json)。", "",
              "历史Train-monitor已参与开发，不独立；choice仅4条、WHU9条、SICKLE13条；"
              "EarthVQA numeric16条中15条参考为0，不把局部常数偏好当作计数能力。"
              "本次没有换视觉Token，不得套用视觉错配实验的因果解释。", "",
              "## 6. 完整性与后续边界", "",
              f"- 结果SHA：`{completion['result_sha256']}`。",
              f"- 配置SHA：`{args.sha256}`。",
              f"- CPU重算分析SHA：`{sha256(out / 'analysis.json')}`。",
              f"- 核对completion全部{analysis['artifact_hashes_checked']}项工件SHA；"
              "4份raw/scored文件各332唯一样本；原scorer全部metrics和敏感性重算吻合。",
              "- 2个固定案例共664样本请求；本次参数更新、Development/Test forwards为0，"
              "本报告额外model forwards为0。不能将这些计数混同于底层forward总数。",
              "- 源step0与完整父模型一致，step10原样重放，组合状态及LoRA恢复检查通过；模型已回收。",
              "- 未执行独立完结Agent审查，不将本地CPU重算称为独立审查通过。", "",
              "原最终要求仍为完整4867 Development/24组、RGB-common4683另报；macro≥0.42，"
              "generationF1≥0.4174573135829538，short≥0.3894736842105263，"
              "相对W28 cross-fitted control任一模式下降≤0.02、任一数据集下降≤0.03。"
              "本次工程筛选的比较对象是低LR10，不能与最终gate的W28对照混用。", "",
              "[预注册协议](protocol.md) · [完成清单](completion.json) · "
              "[原始结果](result.json)", ""]
    (out / "report.md").write_text("\n".join(lines))
    checked({"path": __file__, "sha256": args.implementation_sha256})
    write_json(out / "report_completion.json", {
        "status": "LOCAL_CPU_TERMINAL_REPORT_COMPLETED", "config_sha256": args.sha256,
        "source_result_sha256": completion["result_sha256"],
        "reporter_sha256": args.implementation_sha256,
        "report_sha256": sha256(out / "report.md"),
        "analysis_sha256": sha256(out / "analysis.json"),
        "new_model_forwards": 0, **runner.ZERO_WORK, "automatic_promotion": False,
    })
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    with (ROOT / "outputs/agrimoe_finalization_goal_20260907_v1.md").open("a") as stream:
        stream.write(
            f"\n### {stamp}（UTC+8）：LoRA回退诊断完成，CPU汇总核验通过\n\n"
            "完整报告：[LoRA回退](w35_lora_rollback_20260908_v1/report.md)。"
            f"结果SHA `{completion['result_sha256']}`。"
            f"回退macro {candidate['primary']['macro_dataset_task']:.9f}，"
            f"相对低LR10 {delta['macro_dataset_task']:+.9f}；"
            f"有利回退工程筛选={favorable}。两完整案例原scorer全部metrics及敏感性重算吻合，"
            "未自动开训或晋升；仍须原4867 Development五gate。"
            "报告由预先启动的CPU后处理生成，非独立Agent审查，不代表总目标完成。\n"
        )
    print(json.dumps({"status": analysis["status"], "report": str(out / "report.md"),
                      "favorable_rollback_signal": favorable, "automatic_promotion": False,
                      "completed_at": datetime.now(timezone.utc).isoformat()}), flush=True)


if __name__ == "__main__":
    main()
