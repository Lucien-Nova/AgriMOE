"""Audit all completed common-exposure outputs and report the unchanged metric contract."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from collections import Counter
from pathlib import Path

from scripts import evaluate_w35_equal_exposure_outputs as runner
from scripts.evaluate_w35_label_blind_development import checked, sha256, write_json
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge


def read_terminal_artifacts(out: Path, cases: list[dict], digest: str) -> tuple[dict, dict]:
    completion = json.loads((out / "completion.json").read_text())
    runner.source.require_fields(
        completion,
        {
            "status": "COMPLETED",
            "config_sha256": digest,
            "sample_count": 332,
            "cases": cases,
            **runner.ZERO_WORK,
        },
        "Complete output termination",
    )
    required = {
        "cpu_audit.json",
        "result.json",
        "public_output_barrier.json",
        "gpu/resource_launch.json",
        "gpu/model_identity.json",
    }
    required.update(
        f"gpu/{case['name']}_{kind}.jsonl" for case in cases for kind in ("raw", "scored")
    )
    hashes = completion["artifacts_sha256"]
    if set(hashes) != required:
        raise ValueError("Terminal artifact coverage differs")
    for name, expected in hashes.items():
        path = (out / name).resolve()
        if out.resolve() not in path.parents:
            raise ValueError("Terminal artifact escaped the output directory")
        checked({"path": str(path), "sha256": expected})
    result = json.loads((out / "result.json").read_text())
    runner.source.require_fields(
        result,
        {
            "status": "EQUAL_EXPOSURE_COMPLETE_MONITOR_OUTPUTS_COMPLETED",
            "config_sha256": digest,
            "sample_count": 332,
            "cases": cases,
            "sample_requests": 332 * len(cases),
            "model_collected": True,
            "automatic_promotion": False,
            **runner.ZERO_WORK,
        },
        "Complete fixed-case inference",
    )
    names = [c["name"] for c in cases]
    if set(result["metrics"]) != set(names) or set(result["case_audits"]) != set(names):
        raise ValueError("Every registered case must have full metrics and guards")
    barrier = json.loads((out / "public_output_barrier.json").read_text())
    runner.source.require_fields(
        barrier,
        {
            "status": "ALL_COMMON_CASES_SAVED_BEFORE_REFERENCE_SCORING",
            "config_sha256": digest,
            "sample_count": 332,
            "cases": cases,
            "artifacts_sha256": {
                f"gpu/{name}_raw.jsonl": hashes[f"gpu/{name}_raw.jsonl"] for name in names
            },
            **runner.ZERO_WORK,
        },
        "All-case public output barrier",
    )
    scored, identity = {}, None
    for name in names:
        runner.source.require_fields(
            result["case_audits"][name],
            {
                "sample_count": 332,
                "parameters_unchanged": True,
                "buffers_unchanged": True,
                "high_level_calls": {"generation_calls": 239, "candidate_score_calls": 93},
                "baseline_replayed_exactly": name == "parent",
            },
            "Frozen case accounting",
        )
        raw = [
            json.loads(line)
            for line in (out / "gpu" / f"{name}_raw.jsonl").read_text().splitlines()
        ]
        rows = [
            json.loads(line)
            for line in (out / "gpu" / f"{name}_scored.jsonl").read_text().splitlines()
        ]
        ids = [r["sample_id"] for r in raw]
        if (
            len(raw) != 332
            or len(set(ids)) != 332
            or len(rows) != 332
            or any("reference" in r or "answer" in r for r in raw)
            or any("reference" not in r for r in rows)
            or [{k: v for k, v in r.items() if k != "reference"} for r in rows] != raw
        ):
            raise ValueError("Full reference-free raw/scored identity did not replay")
        current = [
            {k: r[k] for k in ("sample_id", "dataset", "task_category", "answer_mode", "reference")}
            for r in rows
        ]
        if identity is None:
            identity = current
        elif current != identity:
            raise ValueError("Paired cohort or reference changed between cases")
        scored[name] = rows
    return result, scored


def render_report(
    metrics: dict,
    cases: list[dict],
    training: dict,
    analysis: dict,
    config_sha: str,
    result_sha: str,
) -> str:
    lines = [
        "# AgriMoE 等曝光梯度累积：完整监控输出报告",
        "",
        "> 历史Train-monitor诊断，不是独立验证、正式Test或最终模型验收。",
        "",
        "## 1. 实验及指标口径",
        "",
        "固定同一332条历史Train-monitor / 22个dataset×task_category组。"
        "generation每样本用token F1，其他模式用原task-correct；先任务组内平均，"
        "再22组等权得到macro。分模式/数据集是各自样本平均，不等于任务等权macro。"
        "CE使用task/mode组，不能与本表macro混用；数值和区间保持原exact评分，没有新增容差。",
        "",
        "两arm同一父链/低LR/目标/Train顺序，micro1×accum4或32；最多各320曝光。"
        "仅报告实际共同曝光快照，不比较不等曝光的末步。所有case先保存全部无标签输出，"
        "哈希屏障后才计分；固定aligned_native，不按样本/任务混权或换解码。",
        "",
        "| 训练arm | 实际曝光 | 更新数 | 原CE最终best曝光 | 停止原因 |",
        "|---|---:|---:|---:|---|",
    ]
    for arm, value in training["arms"].items():
        lines.append(
            f"| {arm} | {value['sample_exposures']} | {value['optimizer_updates']} | "
            f"{value['best_exposures']} | {value['stop_reason']} |"
        )
    lines += [
        "",
        "## 2. 全部注册案例",
        "",
        "| 案例 | macro | generation F1 | short | choice | numeric | range |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    modes = ("short", "choice", "numeric", "numeric_range")
    for case in cases:
        name = case["name"]
        value = metrics[name]
        primary = value["primary"]
        counts = Counter(r["answer_mode"] for r in value["overall"]["per_sample"])
        correct = [
            sum(
                int(r["task_correct"])
                for r in value["overall"]["per_sample"]
                if r["answer_mode"] == mode
            )
            for mode in modes
        ]
        fractions = [f"{n}/{counts[mode]}" for n, mode in zip(correct, modes)]
        lines.append(
            f"| {name} | {primary['macro_dataset_task']:.9f} | "
            f"{primary['answer_mode']['generation']:.9f} | " + " | ".join(fractions) + " |"
        )
    lines += [
        "",
        "## 3. 全部成对差异",
        "",
        "以下同时列出每快照−parent和相同曝光的accum32−accum4；不省略不利模式/数据集/任务。",
    ]
    from scripts.report_w35_lora_rollback import primary_difference

    comparisons = [
        (case["name"] + " − parent", case["name"], "parent")
        for case in cases
        if case["name"] != "parent"
    ]
    comparisons += [
        (
            f"{exposure}曝光：accum32 − accum4",
            f"accumulation_32_exposure_{exposure:04d}",
            f"accumulation_4_exposure_{exposure:04d}",
        )
        for exposure in training["common_exposures"]
    ]
    for title, candidate, control in comparisons:
        delta = primary_difference(metrics[candidate]["primary"], metrics[control]["primary"])
        lines += [
            "",
            f"### {title}",
            "",
            f"macro差异：**{delta['macro_dataset_task']:+.9f}**。",
            "",
            "| 分组类型 | 分组 | 主分差异 |",
            "|---|---|---:|",
        ]
        for kind in ("answer_mode", "dataset", "dataset_task"):
            for key, value in delta[kind].items():
                lines.append(f"| {kind} | {key} | {value:+.9f} |")
    lines += [
        "",
        "## 4. 事前工程筛选与CE资格",
        "",
        "相对parent：macro严格提高、short/generation不降、任一mode下降≤.02、"
        "任一dataset下降≤.03。只有原CE终态最终best位于共同曝光且原工程检查通过，"
        "并同时通过本输出筛选，才有资格考虑另行登记完整Development。"
        "不是从全表输出最高的任意快照中事后挑选，不覆盖CE拒绝；不自动晋升。",
        "",
        "各case筛选、CE资格、成对错误转移和候选名单详见[analysis.json](analysis.json)。",
        "本报告不自动选winner、不自动训练、不替换权重。",
        "",
        "| 案例 | 原CE最终best且合格 | 输出工程筛选 | 可考虑登记Development | 未通过条件 |",
        "|---|---|---|---|---|",
    ]
    for case in cases:
        name = case["name"]
        value = analysis["cases"][name]
        screen = value["screen"]
        failures = [key for key, passed in screen["criteria"].items() if not passed]
        flags = [
            value["ce_selected_eligible"],
            screen["output_screen_pass"],
            value["candidate_ready_for_development_registration"],
        ]
        lines.append(
            f"| {name} | "
            + " | ".join("是" if v else "否" for v in flags)
            + " | "
            + (", ".join(failures) or "无输出筛选失败项")
            + " |"
        )
    candidates = analysis["candidates_for_development_registration"]
    lines += [
        "",
        "**可考虑另行登记Development的候选：** "
        + (", ".join(candidates) if candidates else "无")
        + "。这不是最终模型晋升或完整五gate通过。",
        "",
        "## 5. 局限与最终交付边界",
        "",
        "历史monitor反复参与开发，不独立；choice只有4条，EarthVQA计数16条中15条参考为0，"
        "小样本和类不平衡可能放大偶然波动。本实验没有解决Train-fit缺失标签，"
        "自然不同的更新/裁剪次数也不支持纯梯度噪声因果解释。",
        "",
        "完整Development仍须4867条/24组、RGB-common4683条另报；macro≥.42，"
        "generation F1≥.4174573135829538，short≥.3894736842105263；相对W28 "
        "cross-fitted control，任一mode下降≤.02、任一dataset下降≤.03。"
        "还需唯一完整权重链/配置和可复现无标签推理入口；本报告不代替最终验收。",
        "",
        f"本输出阶段样本请求：{332 * len(cases)}；新增参数更新、Development/Test forwards均0。"
        "每case239次generation API+93次candidate-score API；底层自回归forward未计量。"
        "本CPU报告新增model forwards为0，不能写成本次没有推理。",
        "",
        f"- 输出配置SHA：`{config_sha}`。",
        f"- 原始结果SHA：`{result_sha}`。",
        "- 本报告是本地CPU终态复算，不冒称独立Agent终态认证。",
        "- [训练/输出协议](../w35_equal_exposure_audit_20260908_v1/protocol.md)",
        "",
    ]
    lines += [
        "### 训练进程内allocator观察",
        "",
        "model对象回收不等于每arm结束时所有CUDA tensor归零。"
        "本输出阶段在整个训练进程退出后另起进程，仍执行原显存准入检查。",
        "",
        "| arm | model已回收 | allocated bytes | reserved bytes |",
        "|---|---|---:|---:|",
    ]
    for arm, value in analysis["training_cleanup_observations"].items():
        lines.append(
            f"| {arm} | {value['model_collected']} | {value['cuda_allocated_bytes']} | "
            f"{value['cuda_reserved_bytes']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("Terminal reporter is CPU-only")
    config, train, training, bound, cases = runner.load_registration(
        args.config, args.sha256, "cpu"
    )
    out = ROOT / config["output"]
    with (ROOT / config["logdir"] / "report.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(
            (out / name).exists()
            for name in ("analysis.json", "report.md", "report_completion.json")
        ):
            raise FileExistsError("Never replace a previous terminal report")
        result, scored = read_terminal_artifacts(out, cases, args.sha256)
        if result["common_exposures"] != training["common_exposures"]:
            raise ValueError("Common exposure identity changed")
        install_registered_bridge(checked(bound["frozen"]["runtime_snapshot"]))
        from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
        from scripts.w35_equal_exposure_report import analyze_cases

        metrics = {name: common.grouped_metrics(rows) for name, rows in scored.items()}
        if metrics != result["metrics"]:
            raise ValueError("Original scorer full metrics did not reproduce")
        expected = runner.source.read_bound(config["parent_metrics_result"])["cases"]["parent"][
            "metrics"
        ]["aligned_native"]
        if metrics["parent"] != expected:
            raise ValueError("Full original parent metrics differ")
        analysis = analyze_cases(metrics, cases, training)
        result_sha = sha256(out / "result.json")
        analysis.update(
            {
                "status": "LOCAL_CPU_TERMINAL_AUDIT_PASS",
                "config_sha256": args.sha256,
                "source_result_sha256": result_sha,
                "new_model_forwards": 0,
                "training_cleanup_observations": json.loads((out / "cpu_audit.json").read_text())[
                    "training_cleanup_observations"
                ],
                **runner.ZERO_WORK,
            }
        )
        runner.load_registration(args.config, args.sha256, "cpu")
        read_terminal_artifacts(out, cases, args.sha256)
        write_json(out / "analysis.json", analysis)
        (out / "report.md").write_text(
            render_report(metrics, cases, training, analysis, args.sha256, result_sha)
        )
        write_json(
            out / "report_completion.json",
            {
                "status": "LOCAL_CPU_TERMINAL_REPORT_COMPLETED",
                "config_sha256": args.sha256,
                "source_result_sha256": result_sha,
                "analysis_sha256": sha256(out / "analysis.json"),
                "report_sha256": sha256(out / "report.md"),
                "new_model_forwards": 0,
                "automatic_promotion": False,
                "automatic_training": False,
                **runner.ZERO_WORK,
            },
        )
        print(
            json.dumps(
                {
                    "status": "LOCAL_CPU_TERMINAL_REPORT_COMPLETED",
                    "report": str(out / "report.md"),
                    "automatic_promotion": False,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
