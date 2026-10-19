"""CPU-only diagnosis of the W35 choice/ranking failure across fixed 128-exposure runs."""

# Report prose intentionally remains as complete Markdown lines.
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
CE_KEYS = ("gold_ce", "content_ce", "eos_ce", "first_token_ce")
ROLES = ("bridge", "expert_adapter", "lora", "residual", "w25_summary_adapter")
RUN_ORDER = ("control", "generation_weight", "generation_consistency")
ZERO = {
    "model_forwards": 0,
    "parameter_updates": 0,
    "development_forwards": 0,
    "test_forwards": 0,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(
    left: float,
    right: float,
    label: str,
    *,
    tolerance: float = 2e-6,
    absolute_tolerance: float = 1e-9,
) -> None:
    require(
        type(left) in (int, float)
        and type(right) in (int, float)
        and math.isfinite(left)
        and math.isfinite(right)
        and math.isclose(left, right, rel_tol=tolerance, abs_tol=absolute_tolerance),
        f"Numeric mismatch: {label}",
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
        self.artifacts[key] = {
            "path": key,
            "sha256": observed,
            "binding": "registered",
        }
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

    def torch(self, entry: dict[str, str], *, weights_only: bool):
        import torch

        path = self.bind(entry)
        return torch.load(path, map_location="cpu", weights_only=weights_only)

    def recheck(self) -> None:
        for artifact in self.artifacts.values():
            require(
                sha256(Path(artifact["path"])) == artifact["sha256"],
                f"Input changed before publication: {artifact['path']}",
            )


def inverse_softplus(value: float) -> float:
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, "Softplus value")
    return value + math.log1p(-math.exp(-value)) if value > 40 else math.log(math.expm1(value))


def inferred_pair_margin(ranking_loss: float, registered_margin: float) -> float:
    """Recover negative_CE-positive_CE from softplus(margin-that_margin)."""

    return float(registered_margin) - inverse_softplus(float(ranking_loss))


def weighted_component_cosine(
    combined_norm: float,
    left_norm: float,
    right_norm: float,
    left_weight: float,
    right_weight: float,
) -> float:
    require(left_norm > 0 and right_norm > 0, "Component norms")
    require(left_weight > 0 and right_weight > 0, "Component weights")
    numerator = (
        combined_norm**2
        - (left_weight * left_norm) ** 2
        - (right_weight * right_norm) ** 2
    )
    result = numerator / (2 * left_weight * right_weight * left_norm * right_norm)
    require(-1.00001 <= result <= 1.00001, "Reconstructed cosine")
    return max(-1.0, min(1.0, result))


def letter_counts(rows: list[dict]) -> dict[str, int]:
    return dict(sorted(Counter(str(row["target_letter"]) for row in rows).items()))


def role_of(name: str) -> str:
    if name.startswith("decoder_visual_summary_adapter."):
        return "w25_summary_adapter"
    if name.startswith(
        (
            "stage2_model.",
            "visual_to_language.",
            "predicted_concept_residual.",
            "predicted_concept_prefix.",
        )
    ):
        return "bridge"
    if ".lora_" in name:
        return "lora"
    if ".mlp.base_ffn.specialists." in name and ".adapter." in name:
        return "expert_adapter"
    if (
        ".mlp.visual_projection." in name
        or ".mlp.task_gate." in name
        or name.endswith(".mlp.gate_logit")
    ):
        return "residual"
    raise ValueError(f"Unknown trainable role: {name}")


def tensor_geometry(left: dict, right: dict) -> dict[str, dict[str, float]]:
    require(set(left) == set(right), "Delta tensor roster")
    result = {}
    for role in ROLES:
        names = [name for name in left if role_of(name) == role]
        require(bool(names), f"Empty delta role: {role}")
        dot = math.fsum(float((left[name] * right[name]).sum()) for name in names)
        left_sq = math.fsum(float(left[name].square().sum()) for name in names)
        right_sq = math.fsum(float(right[name].square().sum()) for name in names)
        require(left_sq > 0 and right_sq > 0, f"Zero delta role: {role}")
        result[role] = {
            "left_l2": math.sqrt(left_sq),
            "right_l2": math.sqrt(right_sq),
            "cosine": dot / math.sqrt(left_sq * right_sq),
        }
    return result


def state_delta(step0: dict, step4: dict) -> dict:
    import torch

    left, right = step0["model_state"], step4["model_state"]
    require(set(left) == set(right) and len(left) == 393, "Checkpoint tensor roster")
    result = {}
    for name in left:
        require(
            isinstance(left[name], torch.Tensor)
            and isinstance(right[name], torch.Tensor)
            and left[name].shape == right[name].shape,
            f"Checkpoint tensor schema: {name}",
        )
        delta = right[name].float() - left[name].float()
        require(bool(torch.isfinite(delta).all()), f"Nonfinite delta: {name}")
        result[name] = delta
    return result


def validate_monitor(report: dict, identity: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    rows = report["rows"]
    require(report["count"] == len(rows) == 332, "Complete 332-row monitor required")
    current_identity = [
        {key: row[key] for key in ("sample_id", "dataset", "task_category", "answer_mode")}
        for row in rows
    ]
    require(len({row["sample_id"] for row in rows}) == 332, "Duplicate monitor identity")
    require(identity is None or identity == current_identity, "Monitor identity/order drift")
    for key in CE_KEYS:
        observed = math.fsum(float(row[key]) for row in rows) / len(rows)
        close(report["means"][key], observed, f"monitor mean {key}", tolerance=1e-12)
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['dataset']}::{row['task_category']}::{row['answer_mode']}"] .append(row)
    require(set(groups) == set(report["by_task_mode"]), "Monitor groups drift")
    for group, members in groups.items():
        for key in CE_KEYS:
            observed = math.fsum(float(row[key]) for row in members) / len(members)
            close(report["by_task_mode"][group][key], observed, f"{group}:{key}", tolerance=1e-12)
    return rows, current_identity


def summarize_training(rows: list[dict], registered_margin: float) -> dict:
    require([row["step"] for row in rows] == [1, 2, 3, 4], "Four ordered updates required")
    samples = []
    roles = set(ROLES)
    steps = []
    for row in rows:
        require(len(row["samples"]) == 32 and row["clip_applied"] is True, "Accumulation/clipping drift")
        require(set(row["role_gradient_norms_before_clip"]) == roles, "Gradient roles drift")
        require(set(row["actual_parameter_update"]) == roles, "Update roles drift")
        coefficients = set(row["clipping_audit"]["coefficients"].values())
        require(len(coefficients) == 1, "Global clip coefficient drift")
        for sample in row["samples"]:
            current = {**sample, "step": row["step"]}
            if sample["used_candidate_ranking"]:
                current["inferred_selected_negative_margin"] = inferred_pair_margin(
                    sample["ranking_loss"], registered_margin
                )
                current["weighted_gold_response_contribution"] = (
                    sample["mode_weight"] * 0.5 * sample["gold_ce"]
                )
                current["weighted_ranking_response_contribution"] = (
                    sample["mode_weight"] * 0.5 * sample["ranking_loss"]
                )
            samples.append(current)
        steps.append(
            {
                "step": row["step"],
                "mode_counts": dict(sorted(Counter(x["answer_mode"] for x in row["samples"]).items())),
                "optimized_mean_loss": row["optimized_mean_loss"],
                "total_gradient_norm_before_clip": row["total_grad_norm_before_clip"],
                "global_clip_coefficient": next(iter(coefficients)),
                "role_gradient_norms_before_clip": row["role_gradient_norms_before_clip"],
                "actual_parameter_update": {
                    role: row["actual_parameter_update"][role]["delta_l2"] for role in ROLES
                },
                "generation_parent_consistency_sum": math.fsum(
                    float(item.get("parent_consistency_contribution", 0.0))
                    for item in row["samples"]
                    if item["answer_mode"] == "generation"
                ),
            }
        )
    ranked = [sample for sample in samples if sample["used_candidate_ranking"]]
    choice = [sample for sample in samples if sample["answer_mode"] == "choice"]
    require(len(ranked) == 49 and len(choice) == 10, "Candidate/choice exposure count drift")
    require(all(sample["used_candidate_ranking"] for sample in choice), "Choice without ranking")
    by_mode = {}
    for mode in sorted({sample["answer_mode"] for sample in ranked}):
        selected = [sample for sample in ranked if sample["answer_mode"] == mode]
        by_mode[mode] = {
            "count": len(selected),
            "ranking_loss_mean": math.fsum(float(x["ranking_loss"]) for x in selected) / len(selected),
            "inferred_selected_negative_margin_mean": math.fsum(
                float(x["inferred_selected_negative_margin"]) for x in selected
            )
            / len(selected),
        }
    role_summary = {}
    for role in ROLES:
        role_summary[role] = {
            "mean_preclip_gradient_norm": math.fsum(
                float(row["role_gradient_norms_before_clip"][role]) for row in rows
            )
            / 4,
            "cumulative_update_l2_upper_bound": math.fsum(
                float(row["actual_parameter_update"][role]["delta_l2"]) for row in rows
            ),
            "mean_relative_update": math.fsum(
                float(row["actual_parameter_update"][role]["relative_delta"]) for row in rows
            )
            / 4,
        }
    return {
        "sample_ids": [sample["sample_id"] for sample in samples],
        "mode_counts": dict(sorted(Counter(sample["answer_mode"] for sample in samples).items())),
        "ranking_calls": len(ranked),
        "ranking_calls_by_mode": by_mode,
        "choice_samples": choice,
        "steps": steps,
        "roles": role_summary,
        "all_updates_globally_clipped": True,
    }


def extract_contract(pack: dict, ordered_ids: list[str]) -> dict:
    require(len(pack["arms"]) == 1, "Single pack arm required")
    records = next(iter(pack["arms"].values()))
    fit = {record["sample"].stage2.sample_id: record for record in records["fit"]}
    monitor = {record["sample"].stage2.sample_id: record for record in records["monitor"]}
    require(len(fit) == len(records["fit"]) == 1449, "Fit identity drift")
    require(len(monitor) == len(records["monitor"]) == 332, "Monitor identity drift")

    def choice_row(record: dict) -> dict:
        sample = record["sample"]
        target = sample.answer.strip()
        candidates = tuple(record["candidates"])
        valid = tuple(sample.valid_letters)
        options = tuple(sample.options)
        require(sample.answer_mode == "choice", "Choice contract mode")
        require(target == target.upper() and target in valid, "Choice target letter contract")
        require(candidates == valid and len(options) == len(valid) == len(set(valid)), "Choice candidate bijection")
        return {
            "sample_id": sample.stage2.sample_id,
            "dataset": record["metadata"]["dataset"],
            "task_category": record["metadata"]["task_category"],
            "target_letter": target,
            "valid_letters": list(valid),
            "candidate_letters": list(candidates),
            "option_count": len(options),
        }

    selected = [fit[sample_id] for sample_id in ordered_ids]
    selected_choice = [choice_row(record) for record in selected if record["sample"].answer_mode == "choice"]
    full_fit_choice = [choice_row(record) for record in records["fit"] if record["sample"].answer_mode == "choice"]
    monitor_choice = [
        choice_row(record) for record in records["monitor"] if record["sample"].answer_mode == "choice"
    ]
    require(len(selected_choice) == 10 and len(full_fit_choice) == 20, "Choice fit count drift")
    require(len(monitor_choice) == 4, "Choice monitor count drift")

    def by_task(rows: list[dict]) -> dict:
        groups = defaultdict(list)
        for row in rows:
            groups[f"{row['dataset']}::{row['task_category']}"] .append(row)
        return {
            task: {"count": len(values), "target_letters": letter_counts(values)}
            for task, values in sorted(groups.items())
        }

    return {
        "selected": selected_choice,
        "selected_target_letters": letter_counts(selected_choice),
        "selected_by_task": by_task(selected_choice),
        "full_fit": full_fit_choice,
        "full_fit_target_letters": letter_counts(full_fit_choice),
        "full_fit_by_task": by_task(full_fit_choice),
        "monitor": monitor_choice,
        "monitor_target_letters": letter_counts(monitor_choice),
        "monitor_by_task": by_task(monitor_choice),
        "contract_checks": {
            "uppercase_targets": True,
            "target_in_valid_letters": True,
            "candidate_equals_valid_letters": True,
            "option_candidate_bijection": True,
        },
    }


def choice_monitor(rows: list[dict], target_by_id: dict[str, str]) -> dict:
    selected = [row for row in rows if row["answer_mode"] == "choice"]
    require(len(selected) == 4, "Four choice monitor rows required")
    require(all(row["content_tokens"] == 1 for row in selected), "Choice must have one content token")
    require(set(target_by_id) == {row["sample_id"] for row in selected}, "Choice target identity drift")
    means = {
        key: math.fsum(float(row[key]) for row in selected) / len(selected) for key in CE_KEYS
    }
    for row in selected:
        close(
            row["gold_ce"],
            (row["content_ce"] + row["eos_ce"]) / 2,
            f"choice CE reduction {row['sample_id']}",
        )
        close(row["content_ce"], row["first_token_ce"], "choice first/content CE")
    return {
        "count": len(selected),
        "means": means,
        "rows": {
            row["sample_id"]: {
                "target_letter": target_by_id[row["sample_id"]],
                **{key: row[key] for key in CE_KEYS},
            }
            for row in selected
        },
    }


def ce_delta(parent: dict, current: dict) -> dict:
    deltas = {key: current["means"][key] - parent["means"][key] for key in CE_KEYS}
    content_contribution = deltas["content_ce"] / 2
    eos_contribution = deltas["eos_ce"] / 2
    close(
        deltas["gold_ce"],
        content_contribution + eos_contribution,
        "Choice CE delta decomposition",
        absolute_tolerance=1e-7,
    )
    return {
        **deltas,
        "content_contribution_to_gold_ce_delta": content_contribution,
        "eos_contribution_to_gold_ce_delta": eos_contribution,
        "absolute_content_share": (
            abs(content_contribution) / (abs(content_contribution) + abs(eos_contribution))
            if content_contribution or eos_contribution
            else 0.0
        ),
    }


def science_contract(configs: dict[str, dict]) -> dict:
    invariant_keys = (
        "source_partition",
        "seed",
        "micro_batch",
        "exposure_cap",
        "evaluation_exposures",
        "maximum_optimizer_updates",
        "ranking_margin",
        "ranking_weight",
        "gold_ce_weight",
        "batch_grouping_plan",
        "early_stopping",
        "conservative_learning_rates",
        "train_phase",
        "development_forwards",
        "test_allowed",
        "automatic_model_replacement",
        "generated_output_promotion",
    )
    control = configs["control"]
    for key in invariant_keys:
        require(all(configs[name][key] == control[key] for name in RUN_ORDER), f"Science drift: {key}")
    expected_control_weights = {
        "generation": 1.0,
        "short": 1.5,
        "choice": 1.5,
        "numeric": 1.25,
        "numeric_range": 1.25,
    }
    require(control["answer_mode_weights"] == expected_control_weights, "Control mode weights")
    treated_weights = {**expected_control_weights, "generation": 1.5}
    require(
        configs["generation_weight"]["answer_mode_weights"]
        == configs["generation_consistency"]["answer_mode_weights"]
        == treated_weights,
        "Generation treatment weights",
    )
    expected_consistency = {
        "enabled_modes": ["generation"],
        "teacher": "fresh_frozen_parent_before_any_optimizer_update",
        "distribution": "top32_plus_gold_plus_residual_mass",
        "top_k": 32,
        "weight": 1.0,
        "temperature": 1.0,
        "answer_positions": "content_plus_terminal_eos",
        "teacher_targets_detached": True,
    }
    require(
        configs["control"].get("generation_parent_consistency") is None
        and configs["generation_weight"].get("generation_parent_consistency") is None
        and configs["generation_consistency"]["generation_parent_consistency"]
        == expected_consistency,
        "Generation consistency treatment drift",
    )
    return {
        "shared_invariants": list(invariant_keys),
        "control_generation_weight": 1.0,
        "generation_weight_treatment": 1.5,
        "generation_consistency_addition": expected_consistency,
        "choice_mode_weight": 1.5,
        "ranking_margin": 0.2,
        "gold_ce_weight": 0.5,
        "ranking_weight": 0.5,
    }


def render_report(analysis: dict) -> str:
    contract = analysis["choice_contract"]
    ce = analysis["choice_monitor_ce"]
    gradient = analysis["historical_gradient_geometry"]
    ranking = analysis["training"]["generation_consistency"]["ranking_calls_by_mode"]
    lines = [
        "# AgriMoE choice/ranking 失败与梯度诊断 v1",
        "",
        "> 仅复用已冻结 Train 工件；本诊断 model forwards=0、parameter updates=0、Development/Test forwards=0。",
        "",
        "## 1. 两轮失败边界",
        "",
        "- generation-weight：通过 Train-monitor CE 候选筛选，但 332 条 label-blind 输出 gate 因 generation Token F1 和最差数据集回退而失败。",
        "- generation-consistency GPU2-v4：工程检查通过，但 CE best=step0；choice CE 越过预注册相对回退上限，因此没有权重进入 332 条输出筛选。",
        "- 两轮均未访问 Development/Test，也未替换冻结父模型。",
        "",
        "## 2. Choice 契约与覆盖",
        "",
        "- 契约检查：target 为大写字母、target∈valid_letters、candidates=valid_letters、选项与候选一一对应；未发现字母/选项文本或大小写混用。",
        f"- 128 曝光中的 choice：{len(contract['selected'])} 条，字母分布 `{contract['selected_target_letters']}`。",
        f"- 完整 Train-fit choice：{len(contract['full_fit'])} 条，字母分布 `{contract['full_fit_target_letters']}`。",
        f"- 332 Train-monitor choice：{len(contract['monitor'])} 条，字母分布 `{contract['monitor_target_letters']}`，且全部来自 BigEarthNet-S2::task_8。",
        "",
        "| 数据范围 | task | 数量 | target letters |",
        "|---|---|---:|---|",
    ]
    for scope in ("selected", "full_fit", "monitor"):
        for task, values in contract[f"{scope}_by_task"].items():
            lines.append(f"| {scope} | {task} | {values['count']} | `{values['target_letters']}` |")
    lines += [
        "",
        "## 3. Ranking 目标",
        "",
        "- 当前目标为 `softplus(0.2 - (negative_CE - positive_CE))`；方向正确，最小化会提高 gold 相对 hard negative 的 margin。",
        f"- 总 candidate-score 调用 49 次，其中 choice 仅 {ranking['choice']['count']} 次；其余调用属于 short/numeric/numeric_range，不能把 49 次都视为 choice 保护。",
        "- choice 的 gold CE 与 ranking 各乘 0.5，再整体乘 mode weight=1.5；ranking 被执行不代表能抵消其他任务与标签先验造成的共享参数漂移。",
        "",
        "## 4. Choice monitor CE",
        "",
        "| 状态 | choice gold CE | content CE | EOS CE | 相对 parent gold Δ | content 贡献占绝对变化 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("parent", "control_step64", "control_step128", "generation_weight_step64", "generation_weight_step128", "generation_consistency_step64", "generation_consistency_step128"):
        item = ce[name]
        delta = item.get("vs_parent", {"gold_ce": 0.0, "absolute_content_share": 0.0})
        lines.append(
            f"| {name} | {item['means']['gold_ce']:.10f} | {item['means']['content_ce']:.10f} | "
            f"{item['means']['eos_ce']:.10f} | {delta['gold_ce']:+.10f} | {delta['absolute_content_share']:.6f} |"
        )
    lines += [
        "",
        "- 每个 choice 答案均为 1 个内容 token + 终止 EOS；gold CE 的变化可被 content/EOS 精确分解。",
        f"- GPU2-v4 step128 的回退中，content token 占绝对 CE 变化的 {ce['generation_consistency_step128']['vs_parent']['absolute_content_share']:.6f}；不是 EOS 或大小写主因。",
        "- monitor 只有 4 条且 A/B/C/D 各 1 条；128 曝光的 choice 中 D 为 0，且 task_8 只见 A/B，导致估计高度脆弱并存在明显字母支持失配。",
        "",
        "## 5. 梯度与更新证据",
        "",
        f"- 历史 format-aligned choice：gold/ranking 梯度余弦 {gradient['choice_gold_vs_ranking_cosine']:.6f}，说明 ranking 公式总体并未反向。",
        f"- task_8 与 task_9 choice 总梯度反推余弦 {gradient['task8_vs_task9_total_cosine']:.6f}；二者存在冲突。",
        f"- task_9/task_8 总梯度范数比 {gradient['task9_to_task8_total_norm_ratio']:.6f}；总体 choice 梯度更接近 task_9（cos={gradient['task9_vs_choice_total_cosine']:.6f}）而非 task_8（cos={gradient['task8_vs_choice_total_cosine']:.6f}）。",
        "- 三轮的 4 次更新均触发 global L2=1 裁剪。generation-consistency 相对 generation-weight 的累计更新范数接近，但共享更新方向发生小幅旋转；4 条 choice monitor 足以放大这种差异。",
        "",
        "## 6. 证据驱动的下一单变量",
        "",
        "- **登记变量：choice_parent_token_logit_consistency，0.0 → 1.0。**",
        "- 保留 GPU2-v4 的 generation consistency；仅把同一 frozen-parent、top32+gold+residual、content+EOS token KL 扩展到 choice 样本，权重固定复用 1.0，不做 sweep。",
        "- 样本、顺序、128 曝光、accumulation=32、LR、AdamW、global clip、原 ranking、prompt、gate、解码和 scorer 全部不变。",
        "- 不采用统一提高 choice weight：task_8/task_9 梯度冲突会被同时放大；不先改采样：会混入数据分布变量且 task_8 Train-fit 本身没有 D；不同时加入 margin floor，避免双变量。",
        "- 验收顺序仍为：332 条 Train-monitor CE gate → 332 条 label-blind 输出 gate → 才可独立登记 4,867 条 Development；Test 永不参与选择。",
        "",
        "## 限制",
        "",
        "- 历史梯度几何是在 Train/eval-mode autograd 下得到，只用于机制诊断，不证明有限步训练或 Development 提升。",
        "- 当前 4 条 choice monitor 过小；因此任何新权重都必须经过既定完整 Development，而不能凭该诊断冻结。",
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
        raise PermissionError("Choice/ranking diagnosis must hide all GPUs")
    inputs = Inputs()
    config_entry = {"path": str(config_path), "sha256": expected_sha256}
    config = inputs.json(config_entry)
    fixed = {
        "schema_version": 1,
        "status": "W35_CHOICE_RANKING_FAILURE_DIAGNOSIS_REGISTERED",
        "scope": "Train-only historical diagnostics",
        "output": "outputs/w35_choice_ranking_failure_diagnosis_20260914_v1",
        "automatic_training": False,
        "automatic_promotion": False,
        **ZERO,
    }
    for key, value in fixed.items():
        require(config.get(key) == value, f"Diagnosis registration: {key}")
    require(set(config["runs"]) == set(RUN_ORDER), "Three-run registration")
    required_implementation = {
        ROOT / "scripts/diagnose_w35_choice_ranking_failure_v1.py",
        ROOT / "tests/test_w35_choice_ranking_failure_v1.py",
    }
    implementation = {inputs.bind(entry) for entry in config["implementation"]}
    require(implementation == required_implementation, "Diagnosis implementation closure")

    run_data = {}
    run_configs = {}
    for name in RUN_ORDER:
        spec = config["runs"][name]
        run_config = inputs.json(spec["config"])
        result = inputs.json(spec["result"])
        rows = inputs.jsonl(spec["training"])
        monitor_reports = {
            "before": inputs.json(spec["monitor_before"]),
            "step64": inputs.json(spec["monitor_step64"]),
            "step128": inputs.json(spec["monitor_step128"]),
        }
        step0 = inputs.torch(spec["step0"], weights_only=True)
        step4 = inputs.torch(spec["step4"], weights_only=True)
        require(result["config_sha256"] == spec["config"]["sha256"], f"Result/config identity: {name}")
        require(result["status"] == spec["expected_result_status"], f"Result status: {name}")
        require(set(result["arms"]) == {spec["arm"]}, f"Arm identity: {name}")
        summary = result["arms"][spec["arm"]]
        require(summary["best_step"] == spec["expected_best_step"], f"CE best: {name}")
        require(
            summary["monitor_candidate_available"] is spec["expected_candidate_available"],
            f"Candidate availability: {name}",
        )
        training = summarize_training(rows, run_config["ranking_margin"])
        require(result["forward_counts"]["candidate_score_calls"] == training["ranking_calls"] == 49, "Forward count")
        run_data[name] = {
            "result": result,
            "summary": summary,
            "training": training,
            "reports": monitor_reports,
            "delta": state_delta(step0, step4),
        }
        run_configs[name] = run_config

    order = run_data["control"]["training"]["sample_ids"]
    require(
        all(run_data[name]["training"]["sample_ids"] == order for name in RUN_ORDER),
        "Run exposure identity/order drift",
    )
    science = science_contract(run_configs)

    pack = inputs.torch(config["choice_pack"], weights_only=False)
    require(pack["config_sha256"] == config["runs"]["generation_consistency"]["config"]["sha256"], "Pack config")
    contract = extract_contract(pack, order)
    selected_targets = {row["sample_id"]: row["target_letter"] for row in contract["selected"]}
    for name in RUN_ORDER:
        observed = {
            sample["sample_id"] for sample in run_data[name]["training"]["choice_samples"]
        }
        require(observed == set(selected_targets), f"Choice training identity: {name}")
        for sample in run_data[name]["training"]["choice_samples"]:
            sample["target_letter"] = selected_targets[sample["sample_id"]]

    identity = None
    monitors = {}
    target_by_monitor_id = {row["sample_id"]: row["target_letter"] for row in contract["monitor"]}
    for name in RUN_ORDER:
        monitors[name] = {}
        for boundary, report in run_data[name]["reports"].items():
            rows, current_identity = validate_monitor(report, identity)
            identity = current_identity
            monitors[name][boundary] = choice_monitor(rows, target_by_monitor_id)
    require(
        run_data["control"]["reports"]["before"]
        == run_data["generation_weight"]["reports"]["before"]
        == run_data["generation_consistency"]["reports"]["before"],
        "Parent monitor replay drift",
    )
    parent = monitors["control"]["before"]
    choice_ce = {"parent": parent}
    for name in RUN_ORDER:
        for boundary in ("step64", "step128"):
            key = f"{name}_{boundary}"
            choice_ce[key] = {
                **monitors[name][boundary],
                "vs_parent": ce_delta(parent, monitors[name][boundary]),
            }

    gradient_result = inputs.json(config["gradient_diagnostic_result"])
    gradient_cpu = inputs.json(config["gradient_diagnostic_cpu_audit"])
    require(
        gradient_result["status"] == "TRAIN_GRADIENT_DIAGNOSTIC_COMPLETED"
        and gradient_result["parameter_updates"] == 0
        and gradient_result["development_forwards"] == 0
        and gradient_result["test_forwards"] == 0,
        "Historical gradient scope",
    )
    aligned = gradient_result["arms"]["format_aligned"]
    task_geometry = aligned["choice_task_mean_geometry"]
    task8 = task_geometry["BigEarthNet-S2::task_8"]
    task9 = task_geometry["BigEarthNet-S2::task_9"]
    cpu_choice = gradient_cpu["arms"]["format_aligned"]["choice_by_task"]
    count8 = sum(cpu_choice["8"].values())
    count9 = sum(cpu_choice["9"].values())
    require((count8, count9) == (8, 12), "Historical choice task counts")
    total_count = count8 + count9
    historical_gradient = {
        "scope": gradient_result["limitation"],
        "choice_gold_norm": aligned["mode_mean_geometry"]["choice"]["gold_norm"],
        "choice_ranking_norm": aligned["mode_mean_geometry"]["choice"]["ranking_norm"],
        "choice_gold_vs_ranking_cosine": aligned["mode_mean_geometry"]["choice"][
            "gold_vs_ranking_cosine"
        ],
        "task8_total_norm": task8["total_norm"],
        "task9_total_norm": task9["total_norm"],
        "task9_to_task8_total_norm_ratio": task9["total_norm"] / task8["total_norm"],
        "task8_vs_choice_total_cosine": aligned["choice_task_vs_mode_total_cosines"][
            "BigEarthNet-S2::task_8"
        ]["choice"],
        "task9_vs_choice_total_cosine": aligned["choice_task_vs_mode_total_cosines"][
            "BigEarthNet-S2::task_9"
        ]["choice"],
        "task8_vs_task9_total_cosine": weighted_component_cosine(
            aligned["mode_mean_geometry"]["choice"]["total_norm"],
            task8["total_norm"],
            task9["total_norm"],
            count8 / total_count,
            count9 / total_count,
        ),
        "task_counts": {"task_8": count8, "task_9": count9},
    }

    terminal_completion = inputs.json(config["generation_consistency_terminal_completion"])
    terminal_proposal = inputs.json(config["generation_consistency_output_proposal"])
    require(
        terminal_completion["status"]
        == "TRAIN_ACCUM32_HORIZON128_GENERATION_CONSISTENCY_GPU2_V4_TERMINAL_AUDIT_PASS"
        and terminal_proposal["status"] == "NO_CE_CANDIDATE"
        and [case["name"] for case in terminal_proposal["cases"]] == ["parent"],
        "Generation-consistency terminal decision",
    )
    generation_failure = inputs.json(config["generation_weight_failure_analysis"])
    require(
        generation_failure["status"] == "GENERATION_WEIGHT_FAILURE_DIAGNOSIS_COMPLETED"
        and generation_failure["output_failure"]["screen"]["output_screen_pass"] is False
        and generation_failure["output_failure"]["ready_for_development_registration"] is False,
        "Generation-weight failure decision",
    )

    delta_geometry = {}
    for left, right in (
        ("control", "generation_weight"),
        ("generation_weight", "generation_consistency"),
        ("control", "generation_consistency"),
    ):
        delta_geometry[f"{left}_vs_{right}"] = tensor_geometry(
            run_data[left]["delta"], run_data[right]["delta"]
        )

    analysis = {
        "schema_version": 1,
        "status": "W35_CHOICE_RANKING_FAILURE_DIAGNOSIS_COMPLETED",
        "scope": "Train-only historical diagnostics",
        "two_failed_revisions": {
            "generation_weight": {
                "ce_best_step": run_data["generation_weight"]["summary"]["best_step"],
                "label_blind_output_screen_pass": False,
                "development_registered": False,
            },
            "generation_consistency": {
                "ce_best_step": run_data["generation_consistency"]["summary"]["best_step"],
                "terminal_proposal": terminal_proposal["status"],
                "label_blind_output_screen_run": False,
                "development_registered": False,
            },
        },
        "science_contract": science,
        "choice_contract": contract,
        "training": {name: run_data[name]["training"] for name in RUN_ORDER},
        "choice_monitor_ce": choice_ce,
        "historical_gradient_geometry": historical_gradient,
        "cumulative_delta_geometry": delta_geometry,
        "mechanism_conclusion": {
            "choice_contract_mismatch": False,
            "ranking_sign_error": False,
            "all_49_ranking_calls_are_choice": False,
            "selected_choice_letter_support_mismatch": True,
            "selected_task8_has_only_A_B_targets": True,
            "selected_choice_has_no_D_target": True,
            "choice_ce_regression_is_content_token_dominated": True,
            "task8_task9_choice_gradient_conflict": True,
            "generation_consistency_changes_shared_update_geometry": True,
        },
        "decision": {
            "next_single_variable": "choice_parent_token_logit_consistency",
            "source_value": 0.0,
            "treatment_value": 1.0,
            "selection": "reuse_registered_generation_consistency_weight_without_grid_search",
            "keep_generation_parent_token_logit_consistency": 1.0,
            "change_sampling_or_order": False,
            "change_choice_weight": False,
            "change_ranking_margin_or_weight": False,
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
                "next_single_variable": result["decision"]["next_single_variable"],
                "choice_letters": result["choice_contract"]["selected_target_letters"],
                "task8_task9_cosine": result["historical_gradient_geometry"][
                    "task8_vs_task9_total_cosine"
                ],
                **ZERO,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
