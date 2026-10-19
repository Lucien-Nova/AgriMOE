"""SHA-bound CPU audit of fixed Train fit/exposure and all three historical outputs."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from scripts import evaluate_w35_visual_dependence as source
from scripts import w35_numeric_failure_audit as audit
from scripts.evaluate_w35_label_blind_development import checked, sha256, write_json
from scripts.w35_complete_monitor_audit import public_monitor_plan
from scripts.w35_controlled_alignment import coverage_order
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge

SOURCE_CONFIG = ROOT / "configs/formal_comparisons/stage3/w35_visual_dependence_gpu2_v1.json"
SOURCE_SHA = "8fcee59d1f166d4f4d6f45808145835e7a57d29172f6f156723aaa5524f36498"
CASES = ["parent", "recent_diagnostic_lr", "original_adapter_lr"]
TRAIN_OUT = ROOT / "outputs/w35_lr_control_gpu2_20260907_v3"
MONITOR_OUT = ROOT / "outputs/w35_complete_monitor_outputs_20260907_v2"
ZERO_WORK = {
    "new_model_forwards": 0,
    "parameter_updates": 0,
    "development_forwards": 0,
    "test_forwards": 0,
}
FIXED = {
    "status": "TRAIN_NUMERIC_FAILURE_AUDIT_REGISTERED",
    "sample_count": 332,
    "fit_count": 1449,
    "cases": CASES,
    "common_step": 10,
    "decoder_variant": "aligned_native",
    "micro_batch": 1,
    "accumulation": 4,
    "modes": list(audit.MODES),
    "tie_break": "first_original_candidate_index",
    "correctness": "unchanged_formal_parser_exact_string",
    "prediction_changes": 0,
    "automatic_promotion": False,
    "automatic_training": False,
    **ZERO_WORK,
}


def expected_inputs() -> dict[str, Path]:
    paths = {
        f"prediction_{case}": MONITOR_OUT / "gpu" / f"{case}_aligned_native.jsonl" for case in CASES
    }
    for arm in CASES[1:]:
        for name, suffix in (
            ("training", "training.jsonl"),
            ("plan", "exposure_plan.json"),
            ("before", "monitor_before.json"),
            ("step10", "monitor_step_0010.json"),
        ):
            paths[f"{arm}_{name}"] = TRAIN_OUT / f"{arm}_{suffix}"
    paths["training_result"] = TRAIN_OUT / "result.json"
    return paths


def load_registration(path: Path, digest: str) -> tuple[dict, dict]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("CPU-only visibility required")
    config = source.read_bound({"path": str(path), "sha256": digest})
    source.require_fields(config, FIXED, "Fixed post-hoc numeric audit")
    if (
        checked(config["source_config"]).resolve() != SOURCE_CONFIG
        or config["source_config"]["sha256"] != SOURCE_SHA
    ):
        raise ValueError("Wrong fixed source configuration")
    required = {
        Path(__file__).resolve(),
        ROOT / "scripts/w35_numeric_failure_audit.py",
        ROOT / "tests/test_w35_numeric_failure_audit.py",
    }
    if not required <= source.check_implementation(config):
        raise ValueError("New implementation/tests must be bound")
    expected = expected_inputs()
    if set(config["inputs"]) != set(expected):
        raise ValueError("All fixed predictions, CE and exposure artifacts required")
    for key, path in expected.items():
        if checked(config["inputs"][key]).resolve() != path:
            raise ValueError("Unexpected historical source path")
    bound = source.load_registration(SOURCE_CONFIG, SOURCE_SHA, "cpu")
    if config["inputs"]["training_result"] != bound["source"]["training_result"]:
        # Registered paths may be relative or absolute, but the file and digest must be identical.
        if (
            checked(bound["source"]["training_result"]).resolve() != expected["training_result"]
            or config["inputs"]["training_result"]["sha256"]
            != bound["source"]["training_result"]["sha256"]
        ):
            raise ValueError("Training result identity drift")
    output = (ROOT / config["output"]).resolve()
    if output != ROOT / "outputs/w35_numeric_failure_audit_20260908_v1":
        raise ValueError("Audit must use its separate registered output")
    return config, bound


def read_jsonl(entry: dict) -> list[dict]:
    return [json.loads(line) for line in checked(entry).read_text().splitlines()]


def prepare_records(bound: dict) -> dict:
    import torch

    install_registered_bridge(checked(bound["frozen"]["runtime_snapshot"]))
    pack = torch.load(bound["pack_path"], map_location="cpu", weights_only=False)
    if pack["config_sha256"] != bound["train"]["controlled_parent_config"]["sha256"]:
        raise ValueError("Wrong registered Train pack")
    source.require_fields(
        pack["context"], {"development_shards_loaded": 0, "test_forwards": 0}, "Train-only context"
    )
    dictionaries = {
        key: {
            "canonical": tuple(v["canonical"] for v in values),
            "aligned": tuple(v["train_fit_surface"] for v in values),
        }
        for key, values in bound["source_audit"]["train_fit_surface_dictionary"].items()
    }
    result = {}
    for partition, count in (("fit", 1449), ("monitor", 332)):
        records = pack["arms"]["format_aligned"][partition]
        plans = [public_monitor_plan(r["sample"], r["metadata"], dictionaries) for r in records]
        ids = [p["sample_id"] for p in plans]
        if (
            len(records) != count
            or len(set(ids)) != count
            or ids != bound["source_audit"][f"{partition}_sample_ids"]
            or (partition == "monitor" and plans != bound["plans"])
        ):
            raise ValueError("Complete original partition/public-plan identity differs")
        result[partition] = [
            {
                **{k: p[k] for k in (*audit.IDENTITY, "task_id")},
                "answer": r["sample"].answer,
                "record_candidates": list(r["candidates"]),
                "public_candidates": p["candidates"]["aligned_native"],
            }
            for r, p in zip(records, plans)
        ]
    if set(r["sample_id"] for r in result["fit"]) & set(r["sample_id"] for r in result["monitor"]):
        raise ValueError("Fit/monitor sample IDs overlap")
    counts = defaultdict(Counter)
    for record in result["fit"]:
        counts[audit.group_key(record)][record["answer"]] += 1
    if dict(counts) != bound["source_audit"]["fit_answer_support"]:
        raise ValueError("Selected fit label support did not replay")
    return result


def run_audit(config: dict, bound: dict, records: dict) -> dict:
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common

    inputs = config["inputs"]
    train_result = source.read_bound(inputs["training_result"])
    order = coverage_order([audit.group_key(r) for r in records["fit"]], bound["train"]["seed"])
    budget = min(bound["train"]["steps_per_arm"], len(order) // 4)
    expected_plan = {
        "optimizer_update_budget": budget,
        "replacement": False,
        "fit_count": 1449,
        "ordered_sample_ids": [records["fit"][i]["sample_id"] for i in order[: budget * 4]],
    }
    exposures, ce = {}, {}
    before = None
    for arm in CASES[1:]:
        plan = source.read_bound(inputs[f"{arm}_plan"])
        if plan != expected_plan:
            raise ValueError("Original coverage_order/seed did not reproduce exposure plan")
        logs = read_jsonl(inputs[f"{arm}_training"])
        exposures[arm] = audit.audit_exposure(
            logs,
            plan,
            records["fit"],
            accumulation=4,
            common_step=10,
            expected_updates=train_result["arms"][arm]["optimizer_updates"],
        )
        current_before = source.read_bound(inputs[f"{arm}_before"])
        if before is not None and current_before != before:
            raise ValueError("Paired step0 CE reports differ")
        before = current_before
        ce[arm] = audit.ce_index(source.read_bound(inputs[f"{arm}_step10"]), records["monitor"])
    ce["parent"] = audit.ce_index(before, records["monitor"])
    if (
        exposures[CASES[1]]["actual_sample_ids"][:40]
        != exposures[CASES[2]]["actual_sample_ids"][:40]
    ):
        raise ValueError("Paired common-step training exposures differ")
    cases = {}
    for case in CASES:
        entry = inputs[f"prediction_{case}"]
        public = source.baseline_rows(entry, bound["plans"])
        rows = read_jsonl(entry)
        if [{k: v for k, v in r.items() if k != "reference"} for r in rows] != public:
            raise ValueError("Original public predictions changed")
        if [r["reference"] for r in rows] != [r["answer"] for r in records["monitor"]]:
            raise ValueError("Stored references differ from complete original Train-monitor")
        metrics = common.grouped_metrics(rows)
        if metrics != bound["source_result"]["cases"][case]["metrics"]["aligned_native"]:
            raise ValueError("Complete 332-row original formal metrics did not replay")
        details = [audit.candidate_diagnostic(r) for r in rows if r["answer_mode"] in audit.MODES]
        for row in details:
            row["ce"] = ce[case][row["sample_id"]]
        groups = sorted({audit.group_key(r) for r in details})
        by_mode = {
            mode: audit.summarize_diagnostics([r for r in details if r["answer_mode"] == mode])
            for mode in audit.MODES
        }
        for mode in audit.MODES:
            if (
                by_mode[mode]["formal_task_correct"]
                != metrics["by_answer_mode"][mode]["micro"]["task_correct"]
            ):
                raise ValueError("Diagnostic exact differs from frozen formal scorer")
        cases[case] = {
            "case": next(v for v in bound["all_cases"] if v["name"] == case),
            "complete_metrics_replayed": True,
            "complete_metrics": metrics,
            "numeric_rows": details,
            "by_mode": by_mode,
            "by_group": {
                key: audit.summarize_diagnostics([r for r in details if audit.group_key(r) == key])
                for key in groups
            },
        }
    for case in CASES:
        cases[case]["paired_ce_vs_parent"] = {
            mode: audit.paired_ce_summary(
                [r for r in cases[case]["numeric_rows"] if r["answer_mode"] == mode],
                [r for r in cases["parent"]["numeric_rows"] if r["answer_mode"] == mode],
            )
            for mode in audit.MODES
        }
    return {
        "fit": audit.support_summary(records["fit"]),
        "monitor": audit.support_summary(records["monitor"]),
        "exposure": exposures,
        "cases": cases,
        "input_plan_replayed": True,
        "fit_label_support_replayed": True,
        "exposure_plan_reconstructed": True,
        "paired_common_step_exposure_equal": True,
    }


def report_markdown(result: dict) -> str:
    lines = [
        "# AgriMoE 数值／区间失败诊断（历史 Train，CPU）",
        "",
        "> 不是完整 Development、RGB-common 或 Test 结果；不晋升模型，不改变预测。",
        "",
        "## 范围与口径",
        "",
        "- 原固定 Train-fit 1449、Train-monitor 332；三案例均重放完整332条原评分结果。",
        "- 重点为 numeric 25 条与 numeric_range 16 条；没有候选的请求也保留。",
        "- parent 对照两个共同第10步快照；高LR全程20步、低LR全程30步不混作等步对比。",
        "- numeric/range 的 task-correct 是原 formal parser **字符串精确相等**，没有数值容差。",
        "- Decimal数值等价、数值绝对误差、区间中点/端点百分点评估仅用于诊断，不替代论文指标。",
        "- 正确项按原解析契约确定；分数降序、原候选索引打破并列，缺失正确候选不删除。",
        "- 候选表面字典来自既有、cap选择前的Train-fit；不是新用1449条或monitor重选。",
        "- 历史monitor可能已被父模型见过，不是独立泛化证据。",
        "",
        "## 实际训练曝光",
        "",
        "| 案例 | 全程更新 / 样本曝光 | 前10步曝光 | 前10步按模式计数 |",
        "|---|---:|---:|---|",
    ]
    for arm, entry in result["exposure"].items():
        counts = entry["common_step_exposure_support"]["mode_counts"]
        lines.append(
            f"| {arm} | {entry['optimizer_updates']} / {entry['exposures']} | "
            f"{entry['common_step_exposures']} | `{json.dumps(counts)}` |"
        )
    lines += [
        "",
        "两arm前10步顺序完全相同；全程日志均等于原seed覆盖计划的不放回前缀。",
        "完整fit标签分布、公开候选支持和训练record候选过滤差异见 `result.json` 的 `fit`；"
        "逐update、标签实际曝光见 `exposure`。有效batch=4是本次短诊断配置，不是正式训练batch128。",
        "",
        "## 固定数值／区间输出",
        "",
        "| 案例 | 模式 | 正确 / 总数 | 有候选 / gold覆盖 | 解析失败 | "
        "数值等价但原评分错误 | 平均gold排名 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for case, entry in result["cases"].items():
        for mode, v in entry["by_mode"].items():
            lines.append(
                f"| {case} | {mode} | {v['formal_correct']}/{v['count']} | "
                f"{v['candidate_requests']} / {v['gold_covered']} | "
                f"{v['prediction_parse_failures']} | {v['equivalent_but_formally_wrong']} | "
                f"{v['mean_gold_rank']} |"
            )
    lines += ["", "## 分组错误与预测分布", ""]
    for case, entry in result["cases"].items():
        lines.append(f"### {case}\n")
        for key, v in entry["by_group"].items():
            lines += [
                f"- **{key}**：正确{v['formal_correct']}/{v['count']}；"
                f"无候选{v['unconstrained_requests']}；"
                f"gold候选缺失{v['gold_missing_from_candidates']}；"
                f"gold−最佳错误项平均margin={v['mean_gold_minus_best_wrong_margin']}。",
                f"  - 预测分布：`{json.dumps(v['prediction_histogram'], ensure_ascii=False)}`",
                f"  - 标签分布：`{json.dumps(v['reference_histogram'], ensure_ascii=False)}`",
                f"  - 原单位/区间中点平均绝对误差={v['mean_absolute_error']}，"
                f"有效分母={v['distance_denominator']}，单位={v['distance_units']}。",
            ]
    lines += [
        "",
        "## CE下降但输出仍错",
        "",
        "| 案例 | 模式 | CE分量 | parent均值 | step10均值 | CE下降条数 | 其中输出仍错 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for case in CASES[1:]:
        for mode, pair in result["cases"][case]["paired_ce_vs_parent"].items():
            for component, v in pair["by_component"].items():
                lines.append(
                    f"| {case} | {mode} | {component} | {v['parent_mean']:.6f} | "
                    f"{v['current_mean']:.6f} | {v['improved_count']} | "
                    f"{v['improved_but_formally_wrong']} |"
                )
    lines += [
        "",
        "## 使用边界",
        "",
        "以上是后验诊断，不是新解码搜索、因果证明或晋升gate。降低teacher-forced CE不保证正确候选"
        "超过错误候选，也不保证自由生成正确；有限曝光不能单独证明扩大batch或训练必然有效。",
        "新增model forwards、参数更新、Development/Test forwards均为0。",
        "最终仍需4867 Development / 24组、4683 RGB-common和原五gate，不能缩小交付目标。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    config, bound = load_registration(args.config, args.sha256)
    out = ROOT / config["output"]
    if out.exists():
        raise FileExistsError("Never overwrite a completed or partial audit")
    result = {
        **FIXED,
        "status": "TRAIN_NUMERIC_FAILURE_AUDIT_COMPLETED",
        "config_sha256": args.sha256,
        "source_config": config["source_config"],
        "source_inputs": config["inputs"],
        **run_audit(config, bound, prepare_records(bound)),
    }
    # Check all explicitly bound inputs again before committing the report.
    for entry in [config["source_config"], *config["inputs"].values(), *config["implementation"]]:
        checked(entry)
    checked({"path": str(args.config), "sha256": args.sha256})
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "result.json", result)
    (out / "report.md").write_text(report_markdown(result))
    write_json(
        out / "completion.json",
        {
            "status": "COMPLETED",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "config_sha256": args.sha256,
            "sample_count": 332,
            "cases": CASES,
            "artifacts_sha256": {name: sha256(out / name) for name in ("result.json", "report.md")},
            **ZERO_WORK,
            "automatic_promotion": False,
        },
    )
    print(json.dumps({"status": result["status"], "output": str(out), **ZERO_WORK}))


if __name__ == "__main__":
    main()
