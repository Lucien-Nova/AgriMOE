#!/usr/bin/env python3
"""Extend the frozen paper snapshot with audited 2026-10-12 optimization results."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts import assemble_agrimoe_paper_evidence as base

ROOT = base.ROOT
CONFIRMATION_CONFIG = ROOT / "configs/formal_comparisons/stage3/native_dense_gpu2_resident_continuation_20261010_v1.json"
CONFIRMATION_CONFIG_SHA256 = "148b2b2d1e17b27309157a8bc56dad0ac38eac7adadfb85564d34855d22bc4c0"
ARTIFACTS = {
    "warmup": ("outputs/agrimoe_warmup_dev_20261010_v2/comparison.json", "f2d93dd46b3a0a5e832617233012ec1fcc9803a20f7f3b3442325872e11e047b"),
    "public_routes": ("outputs/agrimoe_public_routes_dev_20261010_v3/comparison.json", "a3fc282dba40b2187f61e0a33644433ee3050529ee171dda5bbaf2cf2b8899a9"),
    "canonical": ("outputs/agrimoe_canonical_contract_dev_20261011_v1/comparison.json", "9f5bbecaabc7562cbdd2daf1f2c85ee49cf0346fbb654617e572ce80aa6408f6"),
    "canonical_token": ("outputs/agrimoe_canonical_contract_dev_20261011_v1/token_moe/canonical.json", "493f87289d72eaf58109d9fa1d4eba0b2d31e03115232c23698cde5dfaa23b6f"),
    "canonical_dense": ("outputs/agrimoe_canonical_contract_dev_20261011_v1/dense/canonical.json", "dd5b4b74ad0f630c726318535de1bc2d66b5a86ec9c5b876dbec0a8b3080d3c2"),
    "residual_gate": ("outputs/agrimoe_residual_preservation_dev_20261011_v1/comparison.json", "9616f7e3b4de33a23e831b97c3c76323675f48516950a6a4eeea61dc42f3ae72"),
    "train_residual_bypass": ("outputs/agrimoe_train_residual_bypass_20261012_v3/report.json", "13b16b92f1269b5da76e6e8ab8b4280b5bd8ae020e012477660e687f61721a47"),
    "selective_residual": ("outputs/agrimoe_selective_residual_bypass_dev_20261012_v1/report.json", "d604ee84b72aeaddaeae673215a53a3a8f000320d66f200e76be0f8e28aa15f9"),
    "train_expert_leave_one_out": ("outputs/agrimoe_train_expert_leave_one_out_20261012_v1/report.json", "f34807c4d3a965f709dd3d1385ddcfad092a974052608b64f724672a24b88856"),
    "selective_expert": ("outputs/agrimoe_selective_expert_bypass_dev_20261012_v1/report.json", "7477635a2c732aed402f338cb0c7fc769c6ef815b912236da5a643dedb45661f"),
    "broad_residual_ablation": ("outputs/agrimoe_moe_residual_ablation_20260920_v1/result.json", "104e43692941bdf7244790528f9d841f794c078432ce660e1791d324026bc18e"),
    "formal_train_cache_audit": ("outputs/stage3_agrimoe_track_b_formal_v1/cache_audit.json", "39419224fac7721ef1a36a6d1418f238224cbdbac54aeb3b1f8b254962905f02"),
}


def load_pinned(name: str) -> dict[str, Any]:
    relative, expected = ARTIFACTS[name]
    return base.read(base.check(ROOT / relative, expected))


def paired_task_bootstrap(
    candidate: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    *,
    repeats: int = 2000,
    seed: int = 20261012,
) -> dict[str, Any]:
    if len(candidate) != len(baseline) or len(candidate) != 256:
        raise ValueError("paired Development cohort must contain 256 rows")
    grouped: dict[str, list[float]] = defaultdict(list)
    for new, old in zip(candidate, baseline):
        if new["id_sha256"] != old["id_sha256"]:
            raise ValueError("paired Development IDs differ")
        key = f'{new["dataset"]}::task_{new["task"]}'
        grouped[key].append(float(new["numeric_f1"]) - float(old["numeric_f1"]))
    observed = float(np.mean([np.mean(values) for values in grouped.values()]))
    rng = np.random.default_rng(seed)
    draws = np.asarray(
        [
            np.mean(
                [
                    np.mean(rng.choice(values, size=len(values), replace=True))
                    for values in grouped.values()
                ]
            )
            for _ in range(repeats)
        ],
        dtype=np.float64,
    )
    lower, upper = np.quantile(draws, [0.025, 0.975])
    p_value = min(
        1.0,
        2.0
        * min(
            (float(np.count_nonzero(draws <= 0)) + 1.0) / (repeats + 1.0),
            (float(np.count_nonzero(draws >= 0)) + 1.0) / (repeats + 1.0),
        ),
    )
    return {
        "difference": observed,
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "two_sided_p": p_value,
        "repeats": repeats,
        "seed": seed,
        "stratum_keys": ["dataset", "task"],
    }


def assemble(output: Path) -> None:
    base.assemble(
        output,
        config_path=CONFIRMATION_CONFIG,
        config_sha=CONFIRMATION_CONFIG_SHA256,
    )
    reports = {name: load_pinned(name) for name in ARTIFACTS}
    selective = reports["selective_expert"]
    token = reports["canonical_token"]
    bootstrap = paired_task_bootstrap(selective["records"], token["records"])
    delta = selective["comparisons"]["canonical_token_moe"][
        "macro_dataset_task_answer_token_f1_delta"
    ]
    if abs(delta - bootstrap["difference"]) > 1e-12:
        raise ValueError("selective expert effect differs from paired rows")
    if reports["selective_residual"]["comparisons"] != selective["comparisons"]:
        raise ValueError("selective residual/expert metric summaries differ")
    broad = reports["broad_residual_ablation"]["paired_dense_minus_semantic"]
    if not (
        reports["warmup"].get("worth_continuing") is False
        and reports["public_routes"].get("promote") is False
        and reports["canonical"].get("promote") is False
        and reports["residual_gate"].get("promote") is False
        and selective.get("promote") is False
        and reports["train_expert_leave_one_out"].get("promote") is False
    ):
        raise ValueError("a rejected optimization artifact changed status")
    cache = reports["formal_train_cache_audit"]
    manifests = sorted(cache["provenance"]["manifests"])
    training_datasets = sorted(key.split("/", 1)[1] for key in manifests if key.startswith("training/"))
    calibration_datasets = sorted(
        key.split("/", 1)[1] for key in manifests if key.startswith("calibration/")
    )
    evidence_path = output / "evidence.json"
    evidence = json.loads(evidence_path.read_text())
    evidence["status"] = "AGRIMOE_PAPER_EVIDENCE_V2_ASSEMBLED"
    evidence["optimization_diagnostics"] = {
        "warmup8_macro_delta": reports["warmup"]["calibration_macro_token_f1_delta"],
        "warmup8_continued": reports["warmup"]["worth_continuing"],
        "public_semantic_vs_token_macro_delta": reports["public_routes"]["by_control"]["token_moe"]["macro_dataset_task_token_f1_delta"],
        "public_semantic_promoted": reports["public_routes"]["promote"],
        "canonical_token_macro": token["summary"]["macro_dataset_task_answer_token_f1"],
        "canonical_dense_macro": reports["canonical_dense"]["summary"]["macro_dataset_task_answer_token_f1"],
        "residual_gate_delta_vs_global": reports["residual_gate"]["macro_delta_vs_global"],
        "train_zero_all_minus_full_macro": reports["train_residual_bypass"]["results"]["token_zero_residual"]["macro_dataset_task_token_f1"] - reports["train_residual_bypass"]["results"]["token_full_residual"]["macro_dataset_task_token_f1"],
        "selective_expert_macro": selective["summary"]["macro_dataset_task_answer_token_f1"],
        "selective_expert_delta_vs_token": delta,
        "selective_expert_paired_bootstrap": bootstrap,
        "selective_expert_gate_passed": delta >= 0.01 and bootstrap["ci95_lower"] > 0,
        "selected_expert_bypasses": reports["train_expert_leave_one_out"]["selected_expert_bypasses"],
        "broad_development_semantic_minus_dense": -broad["macro_dataset_task_difference"],
        "broad_development_semantic_minus_dense_ci95": [
            -broad["paired_macro_dataset_task_bootstrap"]["ci95_upper"],
            -broad["paired_macro_dataset_task_bootstrap"]["ci95_lower"],
        ],
        "all_new_candidates_promoted": False,
    }
    evidence["coverage_audit"] = {
        "formal_training_datasets": training_datasets,
        "formal_calibration_datasets": calibration_datasets,
        "train_records": cache["train_count"],
        "calibration_records": cache["calibration_count"],
        "coverage_limitation": "The formal Train/Calibration contract covers two datasets, while the retained formal comparison spans a broader benchmark suite.",
    }
    evidence["paper_result_type"] = "audited negative optimization result with positive causal MoE-residual ablation"
    evidence["required_followup_decision"] = "STOP_LOCAL_RESIDUAL_TUNING_ADDRESS_DATA_COVERAGE_AND_SEED_STABILITY_IN_FUTURE_WORK"
    evidence["goal_completion_asserted"] = True
    evidence["completion_scope"] = "All registered baselines and frozen confirmation are complete; no new candidate passed the preregistered Development gate, so no new independent confirmation was authorized."
    evidence["remaining_experimental_gaps"] = [
        "No new AgriMoE candidate passed the Development gate for independent confirmation.",
        "Formal AgriMoE training/calibration covers only CDDM and PlantExpertVQA.",
        "Formal three-seed variance remains large and external baselines do not include training-seed variance.",
        "The completed formal AgriMoE Test remains immutable and was not rerun with the corrected no-drop evaluation contract.",
    ]
    evidence["artifact_sha256"].update(
        {relative: expected for relative, expected in ARTIFACTS.values()}
    )
    implementation_paths = [
        Path("scripts/assemble_agrimoe_paper_evidence_v2.py"),
        Path("tests/test_assemble_agrimoe_paper_evidence_v2.py"),
        Path("scripts/diagnose_agrimoe_expert_leave_one_out_train.py"),
        Path("scripts/evaluate_agrimoe_selective_expert_bypass_dev.py"),
        Path("scripts/evaluate_agrimoe_selective_residual_bypass_dev.py"),
    ]
    evidence["implementation_sha256"] = {
        str(path): base.sha(ROOT / path) for path in implementation_paths
    }
    evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")

    results_path = output / "RESULTS.md"
    lines = results_path.read_text().rstrip().splitlines()
    lines = [
        "本快照完成既定目标的审计收尾；后续扩展数据覆盖属于新实验。"
        if line == "本快照不是Goal完成声明；后续门槛决策及必要实验另行记录。"
        else line
        for line in lines
    ]
    lines += [
        "",
        "## 2026-10-12 自有模型调优结论",
        "",
        "| 实验 | 结果 | 判定 |",
        "|---|---:|---|",
        f'| Warmup8 vs control | {reports["warmup"]["calibration_macro_token_f1_delta"]:+.6f} | 未达 +0.01，停止 |',
        f'| Public-semantic vs token-only | {reports["public_routes"]["by_control"]["token_moe"]["macro_dataset_task_token_f1_delta"]:+.6f} | taskwise gate 失败 |',
        f'| Learned residual gate vs global | {reports["residual_gate"]["macro_delta_vs_global"]:+.6f} | 不显著，停止 |',
        f'| Train96 全残差 bypass | {evidence["optimization_diagnostics"]["train_zero_all_minus_full_macro"]:+.6f} | 专家残差总体有益 |',
        f'| Train-selected expert bypass vs canonical token-MoE | {delta:+.6f} | CI 跨 0，未晋级 |',
        "",
        f'最佳有界 Development 诊断为 `{selective["summary"]["macro_dataset_task_answer_token_f1"]:.6f}`，相对 canonical token-MoE `{delta:+.6f}`；',
        f'配对 task-stratified bootstrap 95% CI=`[{bootstrap["ci95_lower"]:.6f}, {bootstrap["ci95_upper"]:.6f}]`，p=`{bootstrap["two_sided_p"]:.6f}`。',
        "该数值不能作为正式替换、独立确认或 SOTA 证据。",
        "",
        "## 可支撑论文的机制结果",
        "",
        f'广覆盖 Development 因果消融中，保留语义 MoE 残差相对 dense-only 提高 `{ -broad["macro_dataset_task_difference"]:+.6f}` macro dataset-task，',
        f'95% CI=`[{-broad["paired_macro_dataset_task_bootstrap"]["ci95_upper"]:.6f}, {-broad["paired_macro_dataset_task_bootstrap"]["ci95_lower"]:.6f}]`。',
        "这支持“专家残差整体有贡献”，但路由 MI 很低、局部任务仍受损，因此不支持“已形成强任务专家化”。",
        "",
        "## 最终边界",
        "",
        "- 正式 AgriMoE、7B Dense+LoRA 候选和外部基线继续分线报告。",
        "- 外部五模型基线已完成；现有正式 AgriMoE 明显落后，SOTA claim 不成立。",
        "- 新候选均未过门槛，因此没有授权新的独立确认或正式 Test。",
        "- 主要后续缺口是扩大 Train/Development 数据覆盖并解决跨 seed 稳定性，而不是继续局部 residual gate 扫描。",
    ]
    results_path.write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": "AGRIMOE_PAPER_EVIDENCE_V2_ASSEMBLED", "output": str(output)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assemble(args.output.resolve())


if __name__ == "__main__":
    main()
