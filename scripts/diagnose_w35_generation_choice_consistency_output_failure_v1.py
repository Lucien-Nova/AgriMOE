"""CPU-only diagnosis of the failed generation-choice-consistency output gate."""

# Complete Markdown report lines are intentionally kept together.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = "accumulation_32_horizon128_generation_choice_consistency_exposure_0128"
ZERO = {
    "model_forwards": 0,
    "parameter_updates": 0,
    "development_forwards": 0,
    "test_forwards": 0,
}
REUSED_OUTPUT_ZERO = {
    "parameter_updates": 0,
    "development_forwards": 0,
    "test_forwards": 0,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(left: float, right: float, label: str, *, tolerance: float = 1e-10) -> None:
    require(
        type(left) in (int, float)
        and type(right) in (int, float)
        and math.isfinite(left)
        and math.isfinite(right)
        and math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance),
        f"Numeric mismatch: {label}",
    )


def validate_zero_counters(value: dict, expected: dict[str, int], label: str) -> None:
    for key, target in expected.items():
        require(
            key in value and value[key] == target,
            f"{label}: {key}",
        )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_json(data: str | bytes) -> object:
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")

    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


class Inputs:
    def __init__(self) -> None:
        self.artifacts: dict[str, dict[str, str]] = {}

    @staticmethod
    def path(value: str | Path) -> Path:
        path = Path(value)
        return (path if path.is_absolute() else ROOT / path).resolve()

    def bind(self, entry: dict[str, str]) -> Path:
        require(set(entry) == {"path", "sha256"}, "Binding schema")
        require(len(entry["sha256"]) == 64, "Binding SHA schema")
        path = self.path(entry["path"])
        observed = sha256(path)
        require(observed == entry["sha256"], f"SHA mismatch: {path}")
        key = str(path)
        previous = self.artifacts.get(key)
        require(previous is None or previous["sha256"] == observed, f"Input changed: {path}")
        self.artifacts[key] = {"path": key, "sha256": observed, "binding": "registered"}
        return path

    def json(self, entry: dict[str, str]) -> dict:
        value = decode_json(self.bind(entry).read_bytes())
        require(isinstance(value, dict), "Expected JSON object")
        return value

    def jsonl(self, entry: dict[str, str]) -> list[dict]:
        lines = self.bind(entry).read_bytes().splitlines()
        require(bool(lines) and all(lines), "Empty JSONL")
        rows = [decode_json(line) for line in lines]
        require(all(isinstance(row, dict) for row in rows), "JSONL row schema")
        return rows

    def recheck(self) -> None:
        for artifact in self.artifacts.values():
            require(
                sha256(Path(artifact["path"])) == artifact["sha256"],
                f"Input changed before publication: {artifact['path']}",
            )


def mean(values) -> float:
    values = list(values)
    require(bool(values), "Cannot average an empty sequence")
    return math.fsum(float(value) for value in values) / len(values)


def change_class(parent: str, candidate: str, normalize) -> str:
    if parent == candidate:
        return "exact_same"
    if parent.casefold() == candidate.casefold():
        return "case_only"
    parent_normalized = normalize(parent)
    candidate_normalized = normalize(candidate)
    if parent_normalized == candidate_normalized:
        return "normalization_only"
    parent_tokens = parent_normalized.split()
    candidate_tokens = candidate_normalized.split()
    shorter = min(len(parent_tokens), len(candidate_tokens))
    if parent_tokens[:shorter] == candidate_tokens[:shorter]:
        return "termination_boundary_proxy"
    return "content_divergence"


def overlap_count(left: list[str], right: list[str]) -> int:
    left_counts, right_counts = Counter(left), Counter(right)
    return sum(min(count, right_counts[token]) for token, count in left_counts.items())


def validate_prediction_pair(raw: list[dict], scored: list[dict], label: str) -> None:
    require(len(raw) == len(scored) == 332, f"{label}: complete 332 rows required")
    require(len({row["sample_id"] for row in raw}) == 332, f"{label}: duplicate identity")
    for public, attached in zip(raw, scored):
        require("reference" not in public and "answer" not in public, f"{label}: raw leakage")
        require(set(attached) == set(public) | {"reference"}, f"{label}: scored schema")
        require(
            all(attached[key] == value for key, value in public.items()),
            f"{label}: raw output changed during scoring",
        )
        require(isinstance(attached["reference"], str), f"{label}: reference schema")


def generation_output_summary(parent: list[dict], candidate: list[dict], normalize, token_f1, rouge_l_f1) -> dict:
    require(
        [row["sample_id"] for row in parent] == [row["sample_id"] for row in candidate],
        "Paired output identity/order drift",
    )
    rows = []
    for control, treatment in zip(parent, candidate):
        require(
            all(
                control[key] == treatment[key]
                for key in (
                    "sample_id",
                    "dataset",
                    "task_category",
                    "answer_mode",
                    "reference",
                )
            ),
            "Paired output metadata drift",
        )
        if control["answer_mode"] != "generation":
            continue
        parent_f1 = float(token_f1(control["prediction"], control["reference"]))
        candidate_f1 = float(token_f1(treatment["prediction"], treatment["reference"]))
        parent_rouge = float(rouge_l_f1(control["prediction"], control["reference"]))
        candidate_rouge = float(rouge_l_f1(treatment["prediction"], treatment["reference"]))
        parent_tokens = normalize(control["prediction"]).split()
        candidate_tokens = normalize(treatment["prediction"]).split()
        reference_tokens = normalize(control["reference"]).split()
        rows.append(
            {
                "sample_id": control["sample_id"],
                "dataset": control["dataset"],
                "task_category": control["task_category"],
                "change_class": change_class(
                    control["prediction"], treatment["prediction"], normalize
                ),
                "parent_token_f1": parent_f1,
                "candidate_token_f1": candidate_f1,
                "token_f1_delta": candidate_f1 - parent_f1,
                "parent_rouge_l": parent_rouge,
                "candidate_rouge_l": candidate_rouge,
                "rouge_l_delta": candidate_rouge - parent_rouge,
                "parent_normalized_tokens": len(parent_tokens),
                "candidate_normalized_tokens": len(candidate_tokens),
                "normalized_token_delta": len(candidate_tokens) - len(parent_tokens),
                "parent_reference_overlap": overlap_count(parent_tokens, reference_tokens),
                "candidate_reference_overlap": overlap_count(candidate_tokens, reference_tokens),
            }
        )
    require(len(rows) == 178, "Generation row count drift")

    def direction(value: float) -> str:
        if value > 1e-15:
            return "better"
        if value < -1e-15:
            return "worse"
        return "equal"

    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['dataset']}::{row['task_category']}"] .append(row)
    by_task = {}
    for task, members in sorted(groups.items()):
        directions = Counter(direction(row["token_f1_delta"]) for row in members)
        by_task[task] = {
            "count": len(members),
            "changed": sum(row["change_class"] != "exact_same" for row in members),
            "better": directions["better"],
            "equal": directions["equal"],
            "worse": directions["worse"],
            "mean_token_f1_delta": mean(row["token_f1_delta"] for row in members),
            "mean_normalized_token_delta": mean(
                row["normalized_token_delta"] for row in members
            ),
            "reference_overlap_delta": sum(
                row["candidate_reference_overlap"] - row["parent_reference_overlap"]
                for row in members
            ),
        }

    directions = Counter(direction(row["token_f1_delta"]) for row in rows)
    classes = dict(sorted(Counter(row["change_class"] for row in rows).items()))
    largest_regressions = [
        {
            key: row[key]
            for key in (
                "sample_id",
                "dataset",
                "task_category",
                "parent_token_f1",
                "candidate_token_f1",
                "token_f1_delta",
                "parent_normalized_tokens",
                "candidate_normalized_tokens",
                "parent_reference_overlap",
                "candidate_reference_overlap",
                "change_class",
            )
        }
        for row in sorted(rows, key=lambda item: item["token_f1_delta"])[:12]
    ]
    return {
        "count": len(rows),
        "change_classes": classes,
        "changed": len(rows) - classes.get("exact_same", 0),
        "better": directions["better"],
        "equal": directions["equal"],
        "worse": directions["worse"],
        "parent_token_f1": mean(row["parent_token_f1"] for row in rows),
        "candidate_token_f1": mean(row["candidate_token_f1"] for row in rows),
        "mean_token_f1_delta": mean(row["token_f1_delta"] for row in rows),
        "parent_rouge_l": mean(row["parent_rouge_l"] for row in rows),
        "candidate_rouge_l": mean(row["candidate_rouge_l"] for row in rows),
        "mean_rouge_l_delta": mean(row["rouge_l_delta"] for row in rows),
        "parent_mean_normalized_tokens": mean(
            row["parent_normalized_tokens"] for row in rows
        ),
        "candidate_mean_normalized_tokens": mean(
            row["candidate_normalized_tokens"] for row in rows
        ),
        "mean_normalized_token_delta": mean(
            row["normalized_token_delta"] for row in rows
        ),
        "parent_reference_overlap": sum(row["parent_reference_overlap"] for row in rows),
        "candidate_reference_overlap": sum(
            row["candidate_reference_overlap"] for row in rows
        ),
        "by_dataset_task": by_task,
        "largest_regressions": largest_regressions,
    }


def teacher_forced_decomposition(before: dict, after: dict) -> dict:
    require(before["count"] == after["count"] == 332, "Monitor row count")
    require(
        [row["sample_id"] for row in before["rows"]]
        == [row["sample_id"] for row in after["rows"]],
        "Monitor identity/order drift",
    )
    rows = []
    for parent, candidate in zip(before["rows"], after["rows"]):
        require(
            all(
                parent[key] == candidate[key]
                for key in ("sample_id", "answer_mode", "dataset", "task_category")
            ),
            "Monitor metadata drift",
        )
        if parent["answer_mode"] != "generation":
            continue
        content_tokens = int(parent["content_tokens"])
        require(
            content_tokens > 0
            and candidate["content_tokens"] == content_tokens
            and parent["original_content_tokens"] == candidate["original_content_tokens"],
            "Generation content-token contract drift",
        )
        denominator = content_tokens + 1
        content = (
            (float(candidate["content_ce"]) - float(parent["content_ce"]))
            * content_tokens
            / denominator
        )
        eos = (
            float(candidate["eos_ce"]) - float(parent["eos_ce"])
        ) / denominator
        gold = float(candidate["gold_ce"]) - float(parent["gold_ce"])
        first = float(candidate["first_token_ce"]) - float(parent["first_token_ce"])
        close(content + eos, gold, f"CE decomposition {parent['sample_id']}", tolerance=2e-6)
        rows.append(
            {
                "sample_id": parent["sample_id"],
                "content_contribution": content,
                "eos_contribution": eos,
                "gold_ce_delta": gold,
                "first_token_ce_delta": first,
            }
        )
    require(len(rows) == 178, "Generation monitor row count drift")
    return {
        "count": len(rows),
        "mean_gold_ce_delta": mean(row["gold_ce_delta"] for row in rows),
        "mean_content_contribution": mean(
            row["content_contribution"] for row in rows
        ),
        "mean_eos_contribution": mean(row["eos_contribution"] for row in rows),
        "mean_first_token_ce_delta": mean(
            row["first_token_ce_delta"] for row in rows
        ),
        "gold_ce_better": sum(row["gold_ce_delta"] < 0 for row in rows),
        "gold_ce_equal": sum(row["gold_ce_delta"] == 0 for row in rows),
        "gold_ce_worse": sum(row["gold_ce_delta"] > 0 for row in rows),
        "reconstruction_residual": mean(
            row["content_contribution"]
            + row["eos_contribution"]
            - row["gold_ce_delta"]
            for row in rows
        ),
    }


def consistency_strength(training: list[dict]) -> dict:
    require([row["step"] for row in training] == [1, 2, 3, 4], "Four updates required")
    selected = []
    steps = []
    all_modes = Counter()
    for step in training:
        require(len(step["samples"]) == 32 and step["clip_applied"] is True, "Training budget/clip drift")
        modes = Counter(sample["answer_mode"] for sample in step["samples"])
        all_modes.update(modes)
        generation = [sample for sample in step["samples"] if sample["answer_mode"] == "generation"]
        for sample in generation:
            require(
                sample["parent_consistency_weight"] == 1.0
                and math.isclose(
                    sample["parent_token_kl"],
                    sample["parent_consistency_contribution"],
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                ),
                "Generation consistency weight drift",
            )
        selected.extend(generation)
        steps.append(
            {
                "step": step["step"],
                "generation_count": len(generation),
                "mean_parent_token_kl": mean(
                    sample["parent_token_kl"] for sample in generation
                ),
                "mean_pre_consistency_objective": mean(
                    sample["optimized_total_before_consistency"] for sample in generation
                ),
                "mean_consistency_contribution": mean(
                    sample["parent_consistency_contribution"] for sample in generation
                ),
                "total_gradient_norm_before_clip": step["total_grad_norm_before_clip"],
            }
        )
    require(
        all_modes
        == Counter(
            {
                "generation": 59,
                "short": 44,
                "choice": 10,
                "numeric": 10,
                "numeric_range": 5,
            }
        ),
        "Training mode exposure counts drift",
    )
    contribution = math.fsum(
        float(sample["parent_consistency_contribution"]) for sample in selected
    )
    base = math.fsum(
        float(sample["optimized_total_before_consistency"]) for sample in selected
    )
    return {
        "optimizer_updates": 4,
        "total_exposures": 128,
        "mode_exposures": dict(sorted(all_modes.items())),
        "generation_consistency_exposures": len(selected),
        "generation_consistency_weight": 1.0,
        "mean_parent_token_kl": mean(sample["parent_token_kl"] for sample in selected),
        "mean_pre_consistency_objective": mean(
            sample["optimized_total_before_consistency"] for sample in selected
        ),
        "mean_consistency_contribution": mean(
            sample["parent_consistency_contribution"] for sample in selected
        ),
        "consistency_to_pre_objective_ratio": contribution / base,
        "all_updates_globally_clipped": True,
        "steps": steps,
    }


def render_report(analysis: dict) -> str:
    gate = analysis["failed_gate"]
    output = analysis["generation_output"]
    teacher = analysis["teacher_forced_generation"]
    strength = analysis["training_consistency_strength"]
    lines = [
        "# AgriMoE generation-choice-consistency 输出 gate 失败诊断 v1",
        "",
        "> 仅复用已冻结 Train-monitor 工件；本诊断 model forwards=0、parameter updates=0、Development/Test forwards=0。",
        "",
        "## 1. 固定 gate 结论",
        "",
        "| 指标 | Parent | 候选 | 差值 | Gate |",
        "|---|---:|---:|---:|---|",
        f"| macro dataset-task | {gate['parent_macro_dataset_task']:.12f} | {gate['candidate_macro_dataset_task']:.12f} | {gate['macro_dataset_task_delta']:+.12f} | 通过 |",
        f"| generation Token F1 | {gate['parent_generation_token_f1']:.12f} | {gate['candidate_generation_token_f1']:.12f} | {gate['generation_token_f1_delta']:+.12f} | **失败** |",
        f"| short task-correct | {gate['parent_short_task_correct']:.12f} | {gate['candidate_short_task_correct']:.12f} | {gate['short_task_correct_delta']:+.12f} | 通过 |",
        "",
        "候选仅因 generation 不下降条件失败；因此候选列表为空，不登记 4,867 条 Development，也不替换冻结父模型。",
        "",
        "## 2. 生成输出逐样本分解",
        "",
        f"- generation 共 {output['count']} 条；文本改变 {output['changed']} 条；F1 改善/持平/退化为 {output['better']}/{output['equal']}/{output['worse']}。",
        f"- 变化类别：`{output['change_classes']}`。其中大小写或规范化差异均为 0；{output['change_classes'].get('content_divergence', 0)} 条属于实际内容分叉，只有 {output['change_classes'].get('termination_boundary_proxy', 0)} 条符合终止/长度边界代理。",
        f"- Token F1 从 {output['parent_token_f1']:.12f} 降至 {output['candidate_token_f1']:.12f}（{output['mean_token_f1_delta']:+.12f}）；ROUGE-L 同时变化 {output['mean_rouge_l_delta']:+.12f}。",
        f"- 平均规范化输出长度变化 {output['mean_normalized_token_delta']:+.6f} token；与 reference 的词袋重叠总数从 {output['parent_reference_overlap']} 变为 {output['candidate_reference_overlap']}。长度变化很小，主要损失来自内容词替换。",
        "",
        "| dataset::task | n | changed | better/equal/worse | F1 Δ | overlap Δ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task, item in output["by_dataset_task"].items():
        lines.append(
            f"| {task} | {item['count']} | {item['changed']} | {item['better']}/{item['equal']}/{item['worse']} | {item['mean_token_f1_delta']:+.9f} | {item['reference_overlap_delta']:+d} |"
        )
    lines += [
        "",
        "## 3. Teacher-forced CE 与自由生成不一致",
        "",
        f"- generation 逐样本 gold CE 平均变化 {teacher['mean_gold_ce_delta']:+.9f}，其中内容 token 贡献 {teacher['mean_content_contribution']:+.9f}，EOS 贡献 {teacher['mean_eos_contribution']:+.9f}。",
        f"- 首内容 token CE 平均反而变化 {teacher['mean_first_token_ce_delta']:+.9f}；178 条中 gold CE 改善/持平/退化为 {teacher['gold_ce_better']}/{teacher['gold_ce_equal']}/{teacher['gold_ce_worse']}。",
        "- 即使平均 teacher-forced gold CE 略降，自由生成仍会在前缀分叉后累积差异；不能用平均 CE 改善替代输出 gate。",
        "",
        "## 4. 当前一致性约束强度",
        "",
        f"- 128 次曝光中 generation 为 {strength['generation_consistency_exposures']} 条；4 次更新全部触发 global L2 clip。",
        f"- 当前权重为 {strength['generation_consistency_weight']:.1f}，平均 KL={strength['mean_parent_token_kl']:.9f}，平均一致性贡献仅占原 generation objective 的 {100 * strength['consistency_to_pre_objective_ratio']:.3f}%。",
        "- 该强度不足以阻止首 token/EOS teacher-forced 回退和 67 条内容序列分叉。",
        "",
        "## 5. 下一项单变量",
        "",
        "- **登记变量：generation parent-token consistency weight，1.0 → 4.0；choice consistency 继续固定为 1.0。**",
        "- 4.0 不是网格搜索结果：按本轮观测 KL 量级，其贡献约从 1.56% 提高到约 6.2%，使约束具有可见作用但不主导原目标；只验证这一单值。",
        "- 保持 gold-prefix、top32+gold+residual、content+EOS 位置、59/10 个 generation/choice teacher 样本、128 exposures、accumulation=32、LR、AdamW、global clip、ranking、prompt、解码、scorer 和 gate 全部不变。",
        "- 本轮不同时改为 parent-rollout 前缀，避免把目标上下文与权重两个变量混在一起；若强约束仍失败，才单独登记 rollout-prefix 机制。",
        "- 顺序仍为 Train-monitor CE gate → 332 条 label-blind 输出 gate → 仅通过后登记完整 Development；Test 永不参与选择。",
        "",
        "## 限制",
        "",
        "- 332 条集合是历史 Train-monitor，非独立验证；generation 的改变分类只能把纯前缀差异作为 EOS/终止边界代理，不能从解码文本恢复隐藏 EOS logit。",
        "- 本诊断只登记下一项可检验假设，不证明权重 4.0 会通过输出或 Development gate。",
        "",
    ]
    return "\n".join(lines)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def publish(output: Path, analysis: dict, inputs: Inputs) -> None:
    inputs.recheck()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "analysis.json", analysis)
    (output / "report.md").write_text(render_report(analysis))
    write_json(
        output / "completion.json",
        {
            "status": analysis["status"],
            "analysis_sha256": sha256(output / "analysis.json"),
            "report_sha256": sha256(output / "report.md"),
            "consumed_artifacts": list(inputs.artifacts.values()),
            **ZERO,
        },
    )


def run(config_path: Path, expected_sha256: str) -> dict:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("Failure diagnosis must hide all GPUs")
    inputs = Inputs()
    config = inputs.json({"path": str(config_path), "sha256": expected_sha256})
    fixed = {
        "schema_version": 1,
        "status": "W35_GENERATION_CHOICE_CONSISTENCY_OUTPUT_FAILURE_DIAGNOSIS_REGISTERED",
        "scope": "Train-only historical diagnostics",
        "output": "outputs/w35_generation_choice_consistency_output_failure_diagnosis_20260914_v1",
        "automatic_training": False,
        "automatic_promotion": False,
        **ZERO,
    }
    for key, value in fixed.items():
        require(config.get(key) == value, f"Diagnosis registration: {key}")

    required_implementation = {
        ROOT / "scripts/diagnose_w35_generation_choice_consistency_output_failure_v1.py",
        ROOT / "tests/test_w35_generation_choice_consistency_output_failure_v1.py",
        ROOT / "agrimoe/evaluation/formal_vlm.py",
    }
    implementation = {inputs.bind(entry) for entry in config["implementation"]}
    require(implementation == required_implementation, "Diagnosis implementation closure")

    output_config = inputs.json(config["output_config"])
    result = inputs.json(config["result"])
    gate_analysis = inputs.json(config["gate_analysis"])
    completion = inputs.json(config["completion"])
    barrier = inputs.json(config["public_output_barrier"])
    training_config = inputs.json(config["training_config"])
    training_result = inputs.json(config["training_result"])
    monitor_before = inputs.json(config["monitor_before"])
    monitor_after = inputs.json(config["monitor_after"])
    training = inputs.jsonl(config["training_log"])
    parent_raw = inputs.jsonl(config["parent_raw"])
    candidate_raw = inputs.jsonl(config["candidate_raw"])
    parent_scored = inputs.jsonl(config["parent_scored"])
    candidate_scored = inputs.jsonl(config["candidate_scored"])

    require(
        output_config["status"]
        == "W35_ACCUM32_HORIZON128_GENERATION_CHOICE_CONSISTENCY_OUTPUTS_REGISTERED"
        and output_config["sample_count"] == 332,
        "Output registration identity",
    )
    output_sha = config["output_config"]["sha256"]
    require(
        result["status"]
        == "ACCUM32_HORIZON128_GENERATION_CHOICE_CONSISTENCY_COMPLETE_MONITOR_OUTPUTS_COMPLETED"
        and result["config_sha256"] == output_sha
        and completion["status"] == "COMPLETED"
        and completion["config_sha256"] == output_sha
        and barrier["status"] == "ALL_CASES_SAVED_BEFORE_REFERENCE_SCORING"
        and barrier["config_sha256"] == output_sha,
        "Output completion closure",
    )
    for label, value in (
        ("Output result boundary", result),
        ("Output completion boundary", completion),
        ("Public output barrier boundary", barrier),
    ):
        validate_zero_counters(value, REUSED_OUTPUT_ZERO, label)
    for relative, digest in completion["artifacts_sha256"].items():
        path = Inputs.path(output_config["output"]) / relative
        require(sha256(path) == digest, f"Completion artifact changed: {relative}")
    require(
        barrier["artifacts_sha256"]["gpu/parent_raw.jsonl"]
        == config["parent_raw"]["sha256"]
        and barrier["artifacts_sha256"][f"gpu/{CANDIDATE}_raw.jsonl"]
        == config["candidate_raw"]["sha256"],
        "Public barrier/raw binding",
    )

    require(
        training_config["answer_parent_consistency"]["enabled_modes"]
        == ["generation", "choice"]
        and training_config["answer_parent_consistency"]["weight"] == 1.0
        and training_result["status"]
        == "TRAIN_ACCUM32_HORIZON128_GENERATION_CHOICE_CONSISTENCY_COMPLETED",
        "Training treatment identity",
    )
    for value in (training_result,):
        require(value["development_forwards"] == value["test_forwards"] == 0, "Training boundary")

    cases = gate_analysis["cases"]
    require(set(cases) == {"parent", CANDIDATE}, "Output cases drift")
    candidate_case = cases[CANDIDATE]
    criteria = candidate_case["screen"]["criteria"]
    require(
        criteria
        == {
            "all_finite": True,
            "all_five_modes_present": True,
            "macro_strictly_better": True,
            "short_not_lower": True,
            "generation_not_lower": False,
            "no_mode_drop_over_002": True,
            "no_dataset_drop_over_003": True,
        }
        and candidate_case["ce_selected_eligible"] is True
        and candidate_case["candidate_ready_for_development_registration"] is False
        and gate_analysis["qualified_candidates"] == []
        and gate_analysis["candidate_ranking"] == []
        and gate_analysis["candidates_for_development_registration"] == [],
        "Expected sole generation gate failure",
    )

    validate_prediction_pair(parent_raw, parent_scored, "parent")
    validate_prediction_pair(candidate_raw, candidate_scored, "candidate")

    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer, rouge_l_f1, token_f1

    output_summary = generation_output_summary(
        parent_scored,
        candidate_scored,
        normalize_vqa_answer,
        token_f1,
        rouge_l_f1,
    )
    parent_primary = cases["parent"]["primary"]
    candidate_primary = candidate_case["primary"]
    close(output_summary["parent_token_f1"], parent_primary["answer_mode"]["generation"], "Parent generation F1")
    close(output_summary["candidate_token_f1"], candidate_primary["answer_mode"]["generation"], "Candidate generation F1")

    gate = {
        "parent_macro_dataset_task": parent_primary["macro_dataset_task"],
        "candidate_macro_dataset_task": candidate_primary["macro_dataset_task"],
        "macro_dataset_task_delta": candidate_primary["macro_dataset_task"]
        - parent_primary["macro_dataset_task"],
        "parent_generation_token_f1": parent_primary["answer_mode"]["generation"],
        "candidate_generation_token_f1": candidate_primary["answer_mode"]["generation"],
        "generation_token_f1_delta": candidate_primary["answer_mode"]["generation"]
        - parent_primary["answer_mode"]["generation"],
        "parent_short_task_correct": parent_primary["answer_mode"]["short"],
        "candidate_short_task_correct": candidate_primary["answer_mode"]["short"],
        "short_task_correct_delta": candidate_primary["answer_mode"]["short"]
        - parent_primary["answer_mode"]["short"],
        "criteria": criteria,
        "candidate_ready_for_development_registration": False,
    }
    teacher = teacher_forced_decomposition(monitor_before, monitor_after)
    strength = consistency_strength(training)
    require(
        output_summary["change_classes"].get("case_only", 0) == 0
        and output_summary["change_classes"].get("normalization_only", 0) == 0
        and output_summary["change_classes"].get("content_divergence", 0) == 67
        and output_summary["change_classes"].get("termination_boundary_proxy", 0) == 1,
        "Observed output mechanism changed",
    )
    require(
        gate["generation_token_f1_delta"] < 0
        and teacher["mean_gold_ce_delta"] < 0
        and teacher["mean_content_contribution"] < 0
        and teacher["mean_eos_contribution"] > 0
        and teacher["mean_first_token_ce_delta"] > 0,
        "Teacher/output disagreement changed",
    )

    analysis = {
        "schema_version": 1,
        "status": "W35_GENERATION_CHOICE_CONSISTENCY_OUTPUT_FAILURE_DIAGNOSIS_COMPLETED",
        "scope": "Train-only historical diagnostics",
        "failed_gate": gate,
        "generation_output": output_summary,
        "teacher_forced_generation": teacher,
        "training_consistency_strength": strength,
        "mechanism_conclusion": {
            "candidate_rejected": True,
            "development_registration_allowed": False,
            "case_or_normalization_is_primary_cause": False,
            "termination_boundary_is_primary_cause": False,
            "content_sequence_divergence_is_primary_cause": True,
            "mean_teacher_forced_ce_predicts_free_generation_gate": False,
            "current_generation_consistency_is_small_relative_to_base_objective": True,
        },
        "decision": {
            "next_single_variable": "generation_parent_token_logit_consistency_weight",
            "source_value": 1.0,
            "treatment_value": 4.0,
            "choice_consistency_weight": 1.0,
            "selection": "single_value_from_observed_1.56_percent_objective_ratio_no_sweep",
            "keep_gold_prefix_teacher_context": True,
            "change_parent_rollout_context": False,
            "change_sampling_or_order": False,
            "change_exposure_or_optimizer": False,
            "automatic_training": False,
            "automatic_promotion": False,
            "development_or_test_selection": False,
            "required_gate_order": [
                "complete_332_Train_monitor_CE",
                "complete_332_label_blind_output_screen",
                "separately_registered_complete_4867_Development",
            ],
        },
        **ZERO,
    }
    inputs.recheck()
    publish(Inputs.path(config["output"]), analysis, inputs)
    return analysis


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    result = run(args.config, args.sha256)
    print(
        json.dumps(
            {
                "status": result["status"],
                "generation_token_f1_delta": result["failed_gate"][
                    "generation_token_f1_delta"
                ],
                "content_divergence": result["generation_output"]["change_classes"].get(
                    "content_divergence", 0
                ),
                "next_single_variable": result["decision"]["next_single_variable"],
                **ZERO,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
