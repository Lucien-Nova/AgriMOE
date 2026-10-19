"""Recompute complete frozen W35/external Development results; never score partial runs."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import time
from pathlib import Path

from scripts.queue_w35_external_gpu1 import process_start_ticks
from scripts.run_w35_external_development import (
    COUNTS,
    MODELS,
    ROOT,
    checked,
    digest,
    join_references,
    resume_rows,
    validate_policy,
    validate_requests,
    write_json,
)

MODEL_NAMES = {
    "agrimoe": "AgriMoE",
    MODELS[0]: "Qwen2.5-VL-3B-Instruct",
    MODELS[1]: "LLaVA-1.5-7B",
    MODELS[2]: "GeoChat-7B",
    MODELS[3]: "SkySenseGPT-7B",
}
IDENTITY_FIELDS = (
    "sample_id", "dataset", "task_category", "answer_mode", "reference", "options", "valid_letters"
)


def read_rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def wait_for_queue(pid: int, start_ticks: str):
    while process_start_ticks(pid) == start_ticks:
        print(json.dumps({"phase": "WAITING_FOR_IDENTIFIED_EXTERNAL_QUEUE", "pid": pid,
                          "start_ticks": start_ticks, "model_forwards": 0,
                          "test_forwards": 0}), flush=True)
        time.sleep(30)


def require_aligned(rows, expected, *, fields=IDENTITY_FIELDS):
    if len(rows) != len(expected) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Comparison requires a complete unique cohort")
    for row, other in zip(rows, expected):
        if any(row.get(field) != other.get(field) for field in fields):
            raise ValueError("Comparison sample, reference or prompt identity drift")


def require_candidate_decisions(rows, frozen):
    from scripts.evaluate_uft_r2s_w24_development_choice_v6 import select_candidate

    lookup = {r["sample_id"]: r for r in frozen}
    if len(rows) != len(frozen) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Complete candidate cohort required")
    for row in rows:
        other = lookup.get(row["sample_id"])
        if other is None:
            raise ValueError("Candidate sample not in the frozen cohort")
        require_aligned([row], [other], fields=(*IDENTITY_FIELDS, "candidate_group",
                                               "train_candidates", "prompt_sha256"))
        scores = row["candidate_scores"]
        if not all(math.isfinite(value) for value in scores):
            raise ValueError("Non-finite candidate likelihood")
        if row["prediction"] != select_candidate(row["train_candidates"], scores):
            raise ValueError("Candidate output differs from the frozen no-prior decoder")


def result_after_completion(output: Path, *, status: str, identity: dict, count: int):
    completion = json.loads((output / "completion.json").read_text())
    result_path = output / "result.json"
    if (completion.get("status") != status or completion.get("sample_count") != count
            or completion.get("identity") != identity or completion.get("parameter_updates") != 0
            or completion.get("test_forwards") != 0
            or completion.get("result_sha256") != digest(result_path)):
        raise ValueError("Result lacks a complete intact frozen execution record")
    report = json.loads(result_path.read_text())
    if (report.get("status") != status or report.get("identity") != identity
            or report.get("sample_count") != count or report.get("parameter_updates") != 0
            or report.get("test_forwards") != 0
            or report.get("reference_passed_to_model") is not False):
        raise ValueError("External result violated the registered comparison boundary")
    return report


def render_markdown(metrics, full_metrics, comparisons, gates):
    lines = [
        "# AgriMoE 完整 Development 对比报告", "",
        "> Development 结果，不是正式 Test；AgriMoE 经过领域训练，外部使用登记官方/基座权重，"
        "不属于同训练预算 Track B。W36 不参与任何输出选择。", "",
        "## 1. RGB-common（完整 4,683 条）", "",
        "| 模型 | 样本数 | macro dataset-task | generation Token F1 | short task-correct |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_id in ("agrimoe", *MODELS):
        value = metrics[model_id]
        primary = value["primary"]
        mode = primary["answer_mode"]
        lines.append(
            f"| {MODEL_NAMES[model_id]} | {len(value['overall']['per_sample'])} | "
            f"{primary['macro_dataset_task']:.6f} | "
            f"{mode['generation']:.6f} | {mode['short']:.6f} |"
        )
    lines += ["", "### 分数据集主要指标", "",
              "| 模型 | " + " | ".join(COUNTS) + " |",
              "|---|" + "---:|" * len(COUNTS)]
    for model_id in ("agrimoe", *MODELS):
        values = metrics[model_id]["primary"]["dataset"]
        lines.append(f"| {MODEL_NAMES[model_id]} | " +
                     " | ".join(f"{values[ds]:.6f}" for ds in COUNTS) + " |")
    lines += ["", "### 按答案模式的主要指标", "",
              "generation 使用 Token F1，其余模式使用 task-correct；完整逐任务值见 JSON。", "",
              "| 模型 | 答案模式 | 指标 |", "|---|---|---:|"]
    for model_id in ("agrimoe", *MODELS):
        for mode, value in sorted(metrics[model_id]["primary"]["answer_mode"].items()):
            lines.append(f"| {MODEL_NAMES[model_id]} | {mode} | {value:.6f} |")
    lines += ["", "## 2. Full-modality（AgriMoE 完整 4,867 条）", "",
              f"macro dataset-task：**{full_metrics['primary']['macro_dataset_task']:.6f}**。", "",
              "| 数据集 | AgriMoE 样本数 | AgriMoE 主要指标 | RGB-only 外部模型 |",
              "|---|---:|---:|---|"]
    for dataset, value in sorted(full_metrics["by_dataset"].items()):
        available = "见 RGB-common 表" if dataset in COUNTS else "不适用"
        score = full_metrics["primary"]["dataset"][dataset]
        lines.append(f"| {dataset} | {len(value['per_sample'])} | {score:.6f} | {available} |")
    lines += ["", "RGB-only 外部模型在 184 条光谱任务上记为“不适用”，不填零、不虚构光谱结果。", "",
              "## 3. 配对统计（RGB-common）", "",
              "差值方向为 AgriMoE − 外部模型；按 dataset/task 分层，bootstrap 2,000 次。"
              "95% 区间是探索性、未做多重比较校正的区间；同图多问不是独立图像重复实验。", "",
              "| 对比模型 | macro 差值 | 95% CI |", "|---|---:|---|"]
    for model_id in MODELS:
        ci = comparisons[model_id]["paired_macro_dataset_task_bootstrap"]
        lines.append(f"| {MODEL_NAMES[model_id]} | {ci['difference']:.6f} | "
                     f"[{ci['ci95_lower']:.6f}, {ci['ci95_upper']:.6f}] |")
    failed = [name for name, value in gates.items() if not value]
    lines += ["", "## 4. 原 Development gate 诊断", "",
              "未通过项：" + ("、".join(failed) if failed else "无") + "。", "",
              "门槛未更改。无论 gate 是否通过，本报告均不授权正式 Test。", "",
              "## 5. 比较边界", "",
              "- 用户提示词和输出 token 上限匹配；原生系统模板、图像预处理和解码策略不完全相同。",
              "- AgriMoE 使用生成与 Train-only 候选似然组合；外部模型使用原生贪心生成。",
              "- 不声明上游预训练去重已经独立验证，不把 Development 当作论文 Test 成绩。",
              "- 当前原图按登记引用和文件哈希核验；没有独立重建全部历史视觉缓存来证明像素一致。",
              "- 既有已消费 retained/Test 不得作为本次选模或再次推理的数据。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--wait-queue-pid", type=int)
    parser.add_argument("--wait-queue-start-ticks")
    args = parser.parse_args()
    if bool(args.wait_queue_pid) != bool(args.wait_queue_start_ticks):
        raise ValueError("Queue waiting requires both PID and its verified start ticks")
    if args.audit_only and args.wait_queue_pid:
        raise ValueError("Preflight cannot also wait for execution")
    if digest(args.config) != args.sha256:
        raise ValueError("Reporting protocol hash mismatch")
    config = json.loads(args.config.read_text())
    if (config["status"] != "W35_COMPLETE_DEVELOPMENT_REPORTING_REGISTERED"
            or config["test_allowed"] is not False or config["w36_allowed"] is not False
            or config["holdout_allowed"] is not False or config["parameter_updates"] != 0
            or config["bootstrap_repeats"] != 2000 or config["bootstrap_seed"] != 20260931):
        raise PermissionError("Reporting policy drift")
    for entry in config["implementation"]:
        checked(entry)
    external = json.loads(checked(config["external_protocol"]).read_text())
    validate_policy(external)
    w35_protocol = json.loads(checked(config["w35_protocol"]).read_text())
    original = json.loads(checked(config["original_protocol"]).read_text())
    seal = json.loads(checked(config["test_seal"]).read_text())
    if seal["test_allowed"] is not False or seal["allowed_test_manifests"] != []:
        raise PermissionError("Development reporting cannot authorize W35 Test")
    historical_path = checked(config["historical_result"])
    requests = read_rows(checked(external["requests"]))
    references = read_rows(checked(external["references"]))
    validate_requests(requests)
    w35_output = ROOT / w35_protocol["output"]
    outputs = {"agrimoe": w35_output, **{
        model_id: ROOT / external["models"][model_id]["output"] for model_id in MODELS
    }}
    if not args.audit_only:
        logdir = ROOT / "logs/w35_external_rgb_development_20260906_v1"
        logdir.mkdir(parents=True, exist_ok=True)
        guard = (logdir / "reporting.lock").open("a")
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.wait_queue_pid:
            wait_for_queue(args.wait_queue_pid, args.wait_queue_start_ticks)
        for entry in config["implementation"]:
            checked(entry)
        for key in ("external_protocol", "w35_protocol", "original_protocol",
                    "historical_result", "test_seal"):
            checked(config[key])
        checked(external["requests"])
        checked(external["references"])
    readiness = {
        model_id: (path / "completion.json").exists() for model_id, path in outputs.items()
    }
    if args.audit_only:
        print(json.dumps({"status": "REPORTING_INPUTS_VERIFIED_RESULTS_PENDING_OR_UNCHECKED",
                          "completion_marker_presence_only": readiness,
                          "model_forwards": 0, "test_forwards": 0}), flush=True)
        return
    if not all(readiness.values()):
        raise RuntimeError("All five complete runs are required; partial tables are forbidden")

    from scripts.audit_w35_frozen_development import assert_same
    from scripts.evaluate_uft_r2s_w24_development_answer_modes import (
        grouped_metrics,
        paired_primary_comparison,
    )
    from scripts.evaluate_uft_r2s_w24_development_train_candidates_v7 import compose_rows
    from scripts.evaluate_uft_r2s_w29_development_raw import RAW_LABEL, W28_LABEL, raw_gate_checks
    from scripts.queue_w35_external_gpu1 import require_w35_completion

    require_w35_completion(w35_output)
    historical = json.loads(historical_path.read_text())
    w35 = json.loads((w35_output / "result.json").read_text())
    generated = read_rows(w35_output / "generation.jsonl")
    candidates = read_rows(w35_output / "candidates.jsonl")
    require_aligned(generated, historical["generation_predictions"],
                    fields=(*IDENTITY_FIELDS, "prompt_sha256", "max_new_tokens", "task_id"))
    require_candidate_decisions(candidates, historical["candidate_predictions"])
    full_rows = compose_rows(generated, (candidates,))
    assert_same(w35["composite_predictions"], full_rows, "frozen_decoder_recomposition")
    full_metrics = grouped_metrics(full_rows)
    assert_same(w35["metrics"], full_metrics, "w35_full_metrics")
    rgb_lookup = {r["sample_id"]: r for r in full_rows if r["dataset"] in COUNTS}
    if rgb_lookup.keys() != {r["sample_id"] for r in references}:
        raise ValueError("W35 and external RGB-common sample identities differ")
    rgb_rows = [rgb_lookup[r["sample_id"]] for r in references]
    require_aligned(rgb_rows, references)
    metrics = {"agrimoe": grouped_metrics(rgb_rows)}
    # The original W35 stored RGB order may differ, so compare against its own order first.
    assert_same(w35["rgb_common_metrics"], grouped_metrics(
        [r for r in full_rows if r["dataset"] in COUNTS]
    ), "w35_rgb_metrics")
    gates = raw_gate_checks(
        original, {RAW_LABEL: full_metrics, W28_LABEL: historical["metrics"][W28_LABEL]},
        candidates, parameters_unchanged=True,
    )
    assert_same(w35["original_gate_diagnostics"], gates, "unchanged_gate_diagnostics")
    comparisons = {}
    artifacts = {"agrimoe": {"result": digest(w35_output / "result.json"),
                              "generation": digest(w35_output / "generation.jsonl"),
                              "candidates": digest(w35_output / "candidates.jsonl")}}
    for model_id in MODELS:
        output = outputs[model_id]
        identity = {"config_sha256": config["external_protocol"]["sha256"], "model_id": model_id}
        result = result_after_completion(
            output, status="EXTERNAL_RGB_DEVELOPMENT_COMPLETED", identity=identity, count=4683
        )
        predictions_path = output / "predictions.jsonl"
        if result["predictions_sha256"] != digest(predictions_path):
            raise ValueError("External predictions drifted since scoring")
        predictions = resume_rows(predictions_path, requests, model_id)
        if any(set(row) != {"sample_id", "model_id", "request_sha256", "prediction"}
               for row in predictions):
            raise ValueError("External inference artifact contains unexpected fields")
        rows = join_references(predictions, requests, references)
        metrics[model_id] = grouped_metrics(rows)
        assert_same(result["metrics"], metrics[model_id], f"{model_id}_rescored")
        comparisons[model_id] = paired_primary_comparison(
            metrics["agrimoe"], metrics[model_id], repeats=config["bootstrap_repeats"],
            seed=config["bootstrap_seed"],
        )
        artifacts[model_id] = {"result": digest(output / "result.json"),
                               "predictions": digest(predictions_path)}
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "result.json", {
        "status": "COMPLETE_W35_EXTERNAL_DEVELOPMENT_COMPARISON", "config_sha256": args.sha256,
        "rgb_common_metrics": metrics, "full_modality_metrics": full_metrics,
        "paired_comparisons": comparisons, "original_gate_diagnostics": gates,
        "artifact_sha256": artifacts, "formal_test_authorized": False, "w36_used": False,
        "test_boundary_protocol": config["test_seal"],
        "model_forwards": 0, "parameter_updates": 0, "test_forwards": 0,
    })
    (output / "report.md").write_text(render_markdown(metrics, full_metrics, comparisons, gates))
    write_json(output / "completion.json", {
        "status": "COMPLETE_W35_EXTERNAL_DEVELOPMENT_COMPARISON",
        "result_sha256": digest(output / "result.json"),
        "report_sha256": digest(output / "report.md"),
        "formal_test_authorized": False,
    })
    print(f"Complete Development comparison written to {output}", flush=True)


if __name__ == "__main__":
    main()
