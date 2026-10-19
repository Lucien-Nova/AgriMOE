"""CPU-only diagnosis of the generation-4/choice-1 output-gate failure."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

from scripts import diagnose_w35_generation_choice_consistency_output_failure_v1 as base
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import (
    w35_accum32_horizon128_generation4_choice1_consistency_gpu5_outputs_v1 as contract,
)

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = "accumulation_32_horizon128_generation4_choice1_consistency_exposure_0064"
CONSISTENCY_WEIGHTS = {"generation": 4.0, "choice": 1.0}
SELECTED_STEPS = 2
SELECTED_EXPOSURES = 64
ZERO = {
    "model_forwards": 0,
    "parameter_updates": 0,
    "development_forwards": 0,
    "test_forwards": 0,
}


def selected_consistency_strength(training: list[dict]) -> dict:
    """Measure the consistency objective only through the selected step-2 state."""

    base.require(
        [row["step"] for row in training] == [1, 2, 3, 4],
        "Four-update training log required",
    )
    selected = training[:SELECTED_STEPS]
    samples = [sample for row in selected for sample in row["samples"]]
    counts = Counter(sample["answer_mode"] for sample in samples)
    expected_counts = Counter(
        {"generation": 30, "short": 21, "choice": 5, "numeric": 5, "numeric_range": 3}
    )
    base.require(counts == expected_counts, "Selected exposure mode counts drift")
    for row in selected:
        base.require(len(row["samples"]) == 32, "Selected micro-order budget drift")
        base.require(row["clip_applied"] is True, "Selected update was not globally clipped")
    for sample in samples:
        mode = sample["answer_mode"]
        expected_weight = CONSISTENCY_WEIGHTS.get(mode, 0.0)
        base.close(
            sample["parent_consistency_weight"],
            expected_weight,
            f"{mode} consistency weight",
        )
        base.require(
            sample["parent_consistency_weights"] == CONSISTENCY_WEIGHTS,
            "Consistency weight map drift",
        )
        expected_kl = sample["parent_token_kl"] if mode in CONSISTENCY_WEIGHTS else 0.0
        base.close(sample["parent_token_kl"], expected_kl, f"{mode} parent KL")
        base.close(
            sample["parent_consistency_contribution"],
            expected_weight * expected_kl,
            f"{mode} consistency contribution",
        )
    generation = [sample for sample in samples if sample["answer_mode"] == "generation"]
    contribution = math.fsum(
        float(sample["parent_consistency_contribution"]) for sample in generation
    )
    objective = math.fsum(
        float(sample["optimized_total_before_consistency"]) for sample in generation
    )
    base.require(objective > 0, "Invalid selected generation objective")
    return {
        "optimizer_updates": SELECTED_STEPS,
        "sample_exposures": SELECTED_EXPOSURES,
        "mode_exposures": dict(sorted(counts.items())),
        "generation_consistency_exposures": len(generation),
        "generation_consistency_weight": CONSISTENCY_WEIGHTS["generation"],
        "choice_consistency_weight": CONSISTENCY_WEIGHTS["choice"],
        "mean_parent_token_kl": base.mean(
            sample["parent_token_kl"] for sample in generation
        ),
        "mean_pre_consistency_objective": base.mean(
            sample["optimized_total_before_consistency"] for sample in generation
        ),
        "mean_consistency_contribution": base.mean(
            sample["parent_consistency_contribution"] for sample in generation
        ),
        "consistency_to_pre_objective_ratio": contribution / objective,
        "all_selected_updates_globally_clipped": True,
    }


def compose_mode_selective(parent: list[dict], candidate: list[dict]) -> tuple[list[dict], dict]:
    """Use parent generation rows and candidate rows for all structured modes."""

    base.require(len(parent) == len(candidate) == 332, "Complete paired rows required")
    rows = []
    routes = Counter()
    identity = (
        "sample_id",
        "dataset",
        "task_category",
        "task_id",
        "answer_mode",
        "reference",
        "options",
        "valid_letters",
        "max_new_tokens",
    )
    for control, treatment in zip(parent, candidate):
        base.require(
            all(control.get(key) == treatment.get(key) for key in identity),
            "Selector pair identity/order drift",
        )
        route = "parent_generation" if control["answer_mode"] == "generation" else "residual"
        rows.append(dict(control if route == "parent_generation" else treatment))
        routes[route] += 1
    base.require(routes == Counter({"parent_generation": 178, "residual": 154}), "Route count")
    return rows, dict(sorted(routes.items()))


def primary(name: str, rows: list[dict]) -> dict:
    metrics = common.grouped_metrics(rows)
    validated = contract.original._validate_metrics(name, metrics)
    return contract.validate_primary_summary(metrics, validated)


def mode_selective_counterfactual(parent: list[dict], candidate: list[dict]) -> dict:
    rows, routes = compose_mode_selective(parent, candidate)
    parent_primary = primary("parent", parent)
    candidate_primary = primary("candidate", candidate)
    selector_primary = primary("answer_mode_conditioned_residual", rows)
    for mode, value in selector_primary["answer_mode"].items():
        expected = (
            parent_primary["answer_mode"][mode]
            if mode == "generation"
            else candidate_primary["answer_mode"][mode]
        )
        base.close(value, expected, f"Selector mode composition: {mode}")
    difference = contract.original.primary_difference(selector_primary, parent_primary)
    screen = contract.original.output_screen(difference)
    return {
        "selector": "answer_mode_conditioned_residual_delta",
        "routing_input": "predeclared_answer_mode_from_public_prompt_contract",
        "rule": {
            "generation_delta_scale": 0.0,
            "non_generation_delta_scale": 1.0,
        },
        "route_counts": routes,
        "primary": selector_primary,
        "vs_parent": difference,
        "screen": screen,
    }


def validate_completion(config: dict, completion: dict) -> None:
    output = base.Inputs.path(config["output_config_output"])
    base.require(completion["status"] == "COMPLETED", "Output completion status")
    base.require(
        completion["config_sha256"] == config["output_config"]["sha256"],
        "Output completion config",
    )
    base.validate_zero_counters(completion, base.REUSED_OUTPUT_ZERO, "Output completion")
    for relative, digest in completion["artifacts_sha256"].items():
        base.require(base.sha256(output / relative) == digest, f"Artifact drift: {relative}")


def publish(output: Path, analysis: dict, inputs: base.Inputs) -> None:
    inputs.recheck()
    output.mkdir(parents=True, exist_ok=False)
    (output / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n"
    )
    gate = analysis["failed_gate"]
    selector = analysis["answer_mode_conditioned_residual_counterfactual"]
    report = "\n".join(
        [
            "# AgriMoE generation-4/choice-1 输出失败诊断",
            "",
            "> 仅复用完整 Train-monitor 工件；model forwards、parameter updates、"
            "Development/Test forwards 均为 0。",
            "",
            "## 原候选 gate",
            "",
            "| 指标 | Parent | 候选 | 差值 |",
            "|---|---:|---:|---:|",
            f"| Macro dataset-task | {gate['parent_macro_dataset_task']:.12f} | "
            f"{gate['candidate_macro_dataset_task']:.12f} | "
            f"{gate['macro_dataset_task_delta']:+.12f} |",
            f"| Generation token F1 | {gate['parent_generation_token_f1']:.12f} | "
            f"{gate['candidate_generation_token_f1']:.12f} | "
            f"{gate['generation_token_f1_delta']:+.12f} |",
            f"| Short task-correct | {gate['parent_short_task_correct']:.12f} | "
            f"{gate['candidate_short_task_correct']:.12f} | "
            f"{gate['short_task_correct_delta']:+.12f} |",
            "",
            "候选仅因 generation 不下降条件失败，不得进入 Development。",
            "",
            "## 单变量后续假设",
            "",
            "固定 answer mode 路由：generation 使用父状态；其余模式启用同一 step-2 "
            "residual delta。路由不读取参考答案，不新增训练参数或模型前向。",
            f"反事实 Macro dataset-task={selector['primary']['macro_dataset_task']:.12f}，"
            f"Generation F1={selector['primary']['answer_mode']['generation']:.12f}，"
            f"Short={selector['primary']['answer_mode']['short']:.12f}，"
            f"原 gate pass={selector['screen']['output_screen_pass']}。",
            "该结果仍是 Train-only post-hoc 设计；必须先正式物化 selector 工件，再单独"
            "预注册完整 4,867 Development，不能自动晋升或访问 Test。",
            "",
        ]
    )
    (output / "report.md").write_text(report)
    completion = {
        "status": analysis["status"],
        "analysis_sha256": base.sha256(output / "analysis.json"),
        "report_sha256": base.sha256(output / "report.md"),
        "consumed_artifacts": list(inputs.artifacts.values()),
        **ZERO,
    }
    (output / "completion.json").write_text(
        json.dumps(completion, ensure_ascii=False, indent=2) + "\n"
    )


def run(path: Path, digest: str) -> dict:
    base.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only diagnosis")
    inputs = base.Inputs()
    config = inputs.json({"path": str(path), "sha256": digest})
    fixed = {
        "schema_version": 1,
        "status": "W35_GENERATION4_CHOICE1_CONSISTENCY_FAILURE_DIAGNOSIS_REGISTERED",
        "scope": "Train-only historical diagnostics",
        "automatic_training": False,
        "automatic_promotion": False,
        **ZERO,
    }
    for key, value in fixed.items():
        base.require(config.get(key) == value, f"Diagnosis registration: {key}")
    for entry in config["implementation"]:
        inputs.bind(entry)

    output_config = inputs.json(config["output_config"])
    result = inputs.json(config["result"])
    gate_analysis = inputs.json(config["gate_analysis"])
    completion = inputs.json(config["completion"])
    barrier = inputs.json(config["public_output_barrier"])
    training_config = inputs.json(config["training_config"])
    training_result = inputs.json(config["training_result"])
    monitor_before = inputs.json(config["monitor_before"])
    monitor_selected = inputs.json(config["monitor_selected"])
    training = inputs.jsonl(config["training_log"])
    parent_raw = inputs.jsonl(config["parent_raw"])
    candidate_raw = inputs.jsonl(config["candidate_raw"])
    parent_scored = inputs.jsonl(config["parent_scored"])
    candidate_scored = inputs.jsonl(config["candidate_scored"])
    previous = inputs.json(config["previous_failure_diagnosis"])

    base.require(
        output_config["status"]
        == "W35_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_OUTPUTS_REGISTERED",
        "Output registration",
    )
    base.require(output_config["sample_count"] == 332, "Output sample count")
    validate_completion(config, completion)
    base.require(
        result["status"]
        == "ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_"
        "COMPLETE_MONITOR_OUTPUTS_COMPLETED",
        "Output result status",
    )
    base.require(
        barrier["status"] == "ALL_CASES_SAVED_BEFORE_REFERENCE_SCORING",
        "Public output barrier",
    )
    for value, label in ((result, "result"), (barrier, "barrier")):
        base.validate_zero_counters(value, base.REUSED_OUTPUT_ZERO, label)
    base.require(
        barrier["artifacts_sha256"]["gpu/parent_raw.jsonl"]
        == config["parent_raw"]["sha256"],
        "Parent raw barrier",
    )
    base.require(
        barrier["artifacts_sha256"][f"gpu/{CANDIDATE}_raw.jsonl"]
        == config["candidate_raw"]["sha256"],
        "Candidate raw barrier",
    )
    base.require(
        training_config["answer_parent_consistency"]["mode_weights"]
        == CONSISTENCY_WEIGHTS,
        "Training consistency weights",
    )
    base.require(
        training_result["status"]
        == "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_COMPLETED"
        and training_result["arms"][contract.ARMS[0]]["best_step"] == SELECTED_STEPS,
        "Selected training state",
    )
    base.validate_prediction_pair(parent_raw, parent_scored, "parent")
    base.validate_prediction_pair(candidate_raw, candidate_scored, "candidate")

    cases = gate_analysis["cases"]
    base.require(set(cases) == {"parent", CANDIDATE}, "Output cases")
    candidate_case = cases[CANDIDATE]
    expected_criteria = {
        "all_finite": True,
        "all_five_modes_present": True,
        "macro_strictly_better": True,
        "short_not_lower": True,
        "generation_not_lower": False,
        "no_mode_drop_over_002": True,
        "no_dataset_drop_over_003": True,
    }
    base.require(
        candidate_case["screen"]["criteria"] == expected_criteria
        and candidate_case["screen"]["output_screen_pass"] is False
        and candidate_case["ce_selected_eligible"] is True
        and gate_analysis["candidates_for_development_registration"] == [],
        "Expected sole generation gate failure",
    )

    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer, rouge_l_f1, token_f1

    output_summary = base.generation_output_summary(
        parent_scored,
        candidate_scored,
        normalize_vqa_answer,
        token_f1,
        rouge_l_f1,
    )
    teacher = base.teacher_forced_decomposition(monitor_before, monitor_selected)
    strength = selected_consistency_strength(training)
    selector = mode_selective_counterfactual(parent_scored, candidate_scored)
    parent_primary = cases["parent"]["primary"]
    candidate_primary = candidate_case["primary"]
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
        "criteria": expected_criteria,
    }
    base.require(
        output_summary["change_classes"].get("case_only", 0) == 0
        and output_summary["change_classes"].get("normalization_only", 0) == 0
        and output_summary["change_classes"].get("content_divergence", 0) == 78
        and output_summary["change_classes"].get("termination_boundary_proxy", 0) == 1,
        "Observed generation mechanism changed",
    )
    base.require(
        teacher["mean_content_contribution"] < 0
        and teacher["mean_eos_contribution"] > 0
        and teacher["mean_gold_ce_delta"] > 0,
        "Selected teacher-forced decomposition changed",
    )
    base.require(
        previous["status"]
        == "W35_GENERATION_CHOICE_CONSISTENCY_OUTPUT_FAILURE_DIAGNOSIS_COMPLETED"
        and previous["failed_gate"]["generation_token_f1_delta"]
        < gate["generation_token_f1_delta"]
        < 0,
        "Weight-4 improvement/failure relation changed",
    )
    base.require(
        selector["screen"]["output_screen_pass"] is True
        and selector["vs_parent"]["answer_mode"]["generation"] == 0
        and selector["vs_parent"]["macro_dataset_task"] > 0
        and selector["vs_parent"]["answer_mode"]["short"] >= 0,
        "Mode-selective counterfactual no longer passes fixed screen",
    )

    analysis = {
        "schema_version": 1,
        "status": "W35_GENERATION4_CHOICE1_CONSISTENCY_FAILURE_DIAGNOSIS_COMPLETED",
        "scope": "Train-only historical diagnostics",
        "failed_gate": gate,
        "generation_output": output_summary,
        "teacher_forced_generation_at_selected_step": teacher,
        "selected_training_consistency_strength": strength,
        "previous_weight1_failure": {
            "generation_token_f1_delta": previous["failed_gate"][
                "generation_token_f1_delta"
            ],
            "current_minus_previous": gate["generation_token_f1_delta"]
            - previous["failed_gate"]["generation_token_f1_delta"],
        },
        "answer_mode_conditioned_residual_counterfactual": selector,
        "mechanism_conclusion": {
            "candidate_rejected": True,
            "development_registration_allowed": False,
            "case_or_normalization_is_primary_cause": False,
            "termination_boundary_is_primary_cause": False,
            "content_sequence_divergence_is_primary_cause": True,
            "selected_teacher_content_improved_but_eos_dominated_total": True,
            "weight4_reduced_but_did_not_eliminate_generation_regression": True,
            "historical_delta_scaling_was_nonmonotonic": True,
            "mode_selective_residual_passes_train_screen_posthoc": True,
        },
        "decision": {
            "next_single_variable": "answer_mode_conditioned_residual_delta_scope",
            "source_generation_delta_scale": 1.0,
            "treatment_generation_delta_scale": 0.0,
            "fixed_non_generation_delta_scale": 1.0,
            "routing_input": "predeclared_answer_mode_from_public_prompt_contract",
            "number_of_treatments": 1,
            "weight_or_scale_sweep": False,
            "new_parameter_updates": 0,
            "reference_used_for_routing": False,
            "automatic_training": False,
            "automatic_promotion": False,
            "development_or_test_selection": False,
            "required_next_steps": [
                "materialize_and_audit_complete_332_mode_selective_output",
                "separately_preregister_complete_4867_Development_if_screen_passes",
            ],
        },
        **ZERO,
    }
    inputs.recheck()
    publish(base.Inputs.path(config["output"]), analysis, inputs)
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
                "selector_screen_pass": result[
                    "answer_mode_conditioned_residual_counterfactual"
                ]["screen"]["output_screen_pass"],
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
