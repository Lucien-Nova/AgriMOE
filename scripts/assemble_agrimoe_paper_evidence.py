#!/usr/bin/env python3
"""Assemble audited result tables after confirmation finishes; never read raw references."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("native", "adapted", "adapted_no_image", "adapted_wrong_image")
CONFIG = (
    ROOT
    / "configs/formal_comparisons/stage3/native_dense_gpu3_confirmation_continuation_20261008_v1.json"
)
CONFIG_SHA = "2603eff96fe8ba46b0cbb9267ef17bf0b93f541a2c936e60ba6fb24b71943a80"
NATIVE_SHA = "9d569a58391ed10a845279da6952302e5099ed676ae622dd526cf209faa26a36"
EXPECTED_FORMAL_SHA = {
    20260911: "0de0f38c682ec129dfa5aca644e42567ebe6abea4b19296ab5ff3a4837d81ef3",
    20260912: "23b6da5364ecc884b46a2b5e99fdaad430c7aa5bc71133b4b1ae0a030c9089dd",
    20260913: "decdbc896392ff8dab2a82ecf175fd512e1f79b703803aaee1bb25274349bd58",
}
EXTERNAL_CONFIG = "configs/formal_comparisons/stage2/external_single_run_formal_test_v1.json"
EXTERNAL_CONFIG_SHA = "182522bd652a841d247cf7b7902449904e05a28b8181bec43f635bfab4055ba4"


LATEST_COMPARISON = "outputs/agrimoe_formal_comparison_audit_20261010_v2/comparison_report.json"
LATEST_COMPARISON_SHA = "550e8b39c58d491f1c881608b879ad803f92defcfb089aad2010f821ba3f077c"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2 ** 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(path, expected):
    if path.is_symlink() or sha(path) != expected:
        raise ValueError(f"Evidence artifact changed: {path}")
    return path


def finite_number(value, lower, upper):
    return type(value) in (int, float) and lower <= value <= upper and math.isfinite(value)


def registered_gates(report, thresholds, *, seed):
    metrics = report["metrics"]
    arms = metrics["arms"]
    if set(arms) != set(ARMS):
        raise ValueError("Report must contain all four arms")
    for arm in ARMS:
        values = arms[arm]
        if set(values["per_task"]) != {"health", "direct", "named"}:
            raise ValueError("Confirmation task set differs")
        if not all(
            finite_number(v, 0, 1)
            for v in [
                values["semantic_macro"],
                values["semantic_micro"],
                *values["per_task"].values(),
            ]
        ):
            raise ValueError("Invalid semantic accuracy")
        macro = sum(values["per_task"].values()) / 3
        if abs(macro - values["semantic_macro"]) > 1e-12:
            raise ValueError("Semantic macro does not match task scores")
    delta = arms["adapted"]["semantic_macro"] - arms["native"]["semantic_macro"]
    no_image = arms["adapted"]["semantic_macro"] - arms["adapted_no_image"]["semantic_macro"]
    wrong = arms["adapted"]["semantic_macro"] - arms["adapted_wrong_image"]["semantic_macro"]
    for key, value in [
        ("semantic_delta_vs_native", delta),
        ("no_image_drop", no_image),
        ("wrong_image_drop", wrong),
    ]:
        if not finite_number(metrics[key], -1, 1) or abs(metrics[key] - value) > 1e-12:
            raise ValueError("Reported effect differs from arm metrics")
    bootstrap = metrics["paired_bootstrap"]
    if not all(
        finite_number(bootstrap[key], -1, 1) for key in ("difference", "ci95_lower", "ci95_upper")
    ) or not finite_number(bootstrap["two_sided_p"], 0, 1):
        raise ValueError("Invalid bootstrap numeric range")
    if abs(bootstrap["difference"] - delta) > 1e-12:
        raise ValueError("Bootstrap effect differs from semantic macro delta")
    if not (
        bootstrap["ci95_lower"] <= bootstrap["ci95_upper"]
        and type(bootstrap["seed"]) is int
        and bootstrap["seed"] == seed
        and type(bootstrap["repeats"]) is int
        and bootstrap["repeats"] == 2000
        and bootstrap["stratum_keys"] == ["public_subtype"]
    ):
        raise ValueError("Bootstrap contract differs")
    return {
        "semantic_macro_delta_vs_native_ge_0_05": delta
        >= thresholds["macro_delta_vs_native"] - 1e-12,
        "paired_bootstrap_low_positive": bootstrap["ci95_lower"] > thresholds["bootstrap95_lower"],
        "each_task_not_down_more_than_0_02": all(
            arms["adapted"]["per_task"][task] - arms["native"]["per_task"][task]
            >= -thresholds["maximum_task_drop"] - 1e-12
            for task in arms["native"]["per_task"]
        ),
        "no_image_macro_drop_ge_0_02": no_image >= thresholds["image_control_min_drop"] - 1e-12,
        "wrong_image_macro_drop_ge_0_02": wrong >= thresholds["image_control_min_drop"] - 1e-12,
    }


def validate_confirmation(output, config, config_sha, *, native_sha=NATIVE_SHA):
    required = [
        "prediction_seal.json",
        "scoring_started.json",
        "confirmation_report.json",
        "donors.json",
        "progress.json",
    ]
    required += [f"{arm}_predictions.json" for arm in ARMS]
    if any(not (output / name).is_file() for name in required):
        raise RuntimeError("Independent confirmation incomplete; cannot assemble final evidence")
    for spec in config["implementation"]:
        check(ROOT / spec["path"], spec["sha256"])
    donor_sha = config["source_files"]["donors.json"]
    check(ROOT / config["source_output"] / "donors.json", donor_sha)
    check(output / "donors.json", donor_sha)
    replay_spec = config["engineering_replay"]
    replay = read(check(ROOT / replay_spec["path"], replay_spec["sha256"]))
    replay_registration = config["engineering_replay_registration"]
    check(ROOT / replay_registration["path"], replay_registration["sha256"])
    gpu2 = config.get("status") == "NATIVE_DENSE_GPU2_RESIDENT_CONTINUATION_REGISTERED"
    replay_status = (
        "NATIVE_RESIDENT_GPU2_ISOLATED_ENGINEERING_REPLAY_COMPLETE"
        if gpu2
        else "NATIVE_BF16_STREAM_ENGINEERING_REPLAY_COMPLETE"
    )
    if (
        replay.get("status") != replay_status
        or replay.get("passed") is not True
        or replay.get("config_sha256") != replay_registration["sha256"]
        or replay.get("reference_answers_read") is not False
        or replay.get("new_confirmation_cohort_consumed") is not False
        or replay.get("parameter_updates") != 0
        or set(replay.get("results", {})) != {"native", "native_lora"}
        or any(
            r.get("n") != 5
            or r.get("exact_matches") != 5
            or r.get("frozen_weights_unchanged") is not True
            for r in replay["results"].values()
        )
    ):
        raise ValueError("Registered engineering replay differs")
    if gpu2 and replay.get("gpu_uuid") != config["gpu_uuid"]:
        raise ValueError("GPU2 replay hardware differs")
    original_prefix = None
    if gpu2:
        original = ROOT / config["source_output"] / "adapted_checkpoint.json"
        original_prefix = read(check(original, config["source_files"]["adapted_checkpoint.json"]))[
            "records"
        ]
        if len(original_prefix) != config["source_adapted_count"] or len(original_prefix) != 169:
            raise ValueError("Registered adapted prefix count differs")
    expected_fingerprint = replay["results"]["native_lora"]["frozen_weight_fingerprint_sha256"]
    seal = read(output / "prediction_seal.json")
    if seal.get("status") != "ALL_FOUR_ARMS_SEALED" or set(seal["sha256"]) != {
        f"{a}_predictions.json" for a in ARMS
    }:
        raise ValueError("Invalid four-arm seal")
    ids = None
    fingerprints = set()
    for arm in ARMS:
        path = check(output / f"{arm}_predictions.json", seal["sha256"][f"{arm}_predictions.json"])
        payload = read(path)
        rows = payload["records"]
        if any(
            set(r) != {"sample_id", "prediction"} or not isinstance(r["prediction"], str)
            for r in rows
        ):
            raise ValueError("Prediction record schema differs")
        ordered = [r["sample_id"] for r in rows]
        if (
            payload.get("status") != "SEALED_REFERENCE_FREE"
            or len(rows) != 400
            or len(set(ordered)) != 400
        ):
            raise ValueError("Prediction completeness/schema differs")
        if ids is not None and ordered != ids:
            raise ValueError("Four-arm sample order differs")
        ids = ordered
        if (
            arm == "adapted"
            and original_prefix is not None
            and rows[: len(original_prefix)] != original_prefix
        ):
            raise ValueError("Immutable migrated adapted prefix differs")
        if arm != "native":
            fingerprint = payload["frozen_weight_fingerprint_sha256"]
            if (
                not isinstance(fingerprint, str)
                or len(fingerprint) != 64
                or any(c not in "0123456789abcdef" for c in fingerprint)
            ):
                raise ValueError("Missing frozen-weight fingerprint")
            if fingerprint != expected_fingerprint:
                raise ValueError("Frozen weights differ from registered native_lora replay")
            fingerprints.add(fingerprint)
    if len(fingerprints) != 1:
        raise ValueError("Frozen adapted/control weights differ")
    check(output / "native_predictions.json", native_sha)
    scoring = read(output / "scoring_started.json")
    report = read(output / "confirmation_report.json")
    progress = read(output / "progress.json")
    if scoring != {"config_sha256": config_sha} or report.get("config_sha256") != config_sha:
        raise ValueError("Scoring registration differs")
    if not (
        (output / "prediction_seal.json").stat().st_mtime_ns
        <= (output / "scoring_started.json").stat().st_mtime_ns
        <= (output / "confirmation_report.json").stat().st_mtime_ns
    ):
        raise ValueError("Seal/scoring/report artifact ordering differs")
    report_status = (
        "NATIVE_DENSE_GPU2_RESIDENT_CONTINUATION_CONFIRMATION_COMPLETE"
        if gpu2
        else "NATIVE_DENSE_GPU3_CONTINUATION_CONFIRMATION_COMPLETE"
    )
    if (
        report.get("status") != report_status
        or report.get("sample_count") != 400
        or report.get("references_read_after_four_arm_seal") is not True
        or report.get("parameter_updates") != 0
        or report.get("test_forwards") != 0
        or report.get("development_forwards") != 0
        or report.get("confirmation_only_not_sota") is not True
        or report.get("candidate_only_not_final_model") is not True
        or report.get("original_gpu4_only_confirmation_completed") is not False
        or report.get("hardware_amendment") != config["hardware_amendment"]
        or progress.get("phase") != "FINISHED"
        or progress.get("references_read") is not True
    ):
        raise ValueError("Confirmation scope/final state differs")
    gates = registered_gates(report, config["gate_thresholds"], seed=config["seed"])
    if (
        report["gates"] != gates
        or any(type(v) is not bool for v in report["gates"].values())
        or report["passed"] is not all(gates.values())
    ):
        raise ValueError("Pre-registered gate decision differs")
    expected_next = (
        "INDEPENDENT_MULTI_SEED_REPLICATION"
        if report["passed"]
        else "RETURN_TO_TRAIN_ONLY_CONTRACT_OR_COVERAGE_REPAIR"
    )
    if report["next_action"] != expected_next:
        raise ValueError("Candidate decision differs from gates")
    return report


def validate_comparison_sources(comparison):
    external = read(check(ROOT / EXTERNAL_CONFIG, EXTERNAL_CONFIG_SHA))
    formal_keys = {f"agrimoe_seed_{seed}": seed for seed in EXPECTED_FORMAL_SHA}
    external_keys = set(external["model_ids"])
    sources = comparison["sources"]
    if not set(formal_keys) <= set(sources) or not set(sources) <= set(formal_keys) | external_keys:
        raise ValueError("Comparison source identities differ")
    for key, source in sources.items():
        formal = key in formal_keys
        folder = (
            ROOT / "outputs/agrimoe_track_b_formal_test_v1" / f"seed_{formal_keys[key]}"
            if formal
            else ROOT / "outputs/external_single_run_formal_test_v1" / key
        )
        fields = {"prediction_sha256", "report_sha256"}
        if not formal:
            fields.add("seal_sha256")
        if set(source) != fields:
            raise ValueError("Comparison source SHA schema differs")
        prediction = folder / "predictions.jsonl"
        check(prediction, source["prediction_sha256"])
        if formal:
            check(prediction, EXPECTED_FORMAL_SHA[formal_keys[key]])
        summary = read(check(folder / "formal_test_summary.json", source["report_sha256"]))
        if not formal:
            seal = read(check(folder / "predictions_complete.json", source["seal_sha256"]))
            if (
                summary.get("predictions_sha256") != source["prediction_sha256"]
                or seal.get("predictions_sha256") != source["prediction_sha256"]
            ):
                raise ValueError("Comparison prediction/report/seal binding differs")


def assemble(output, *, config_path=None, config_sha=None):
    if (config_path is None) != (config_sha is None):
        raise ValueError("Explicit config path and SHA must be supplied together")
    config_path = CONFIG if config_path is None else config_path
    config_sha = CONFIG_SHA if config_sha is None else config_sha
    check(config_path, config_sha)
    config = read(config_path)
    confirmation = ROOT / config["output"]
    report = validate_confirmation(confirmation, config, config_sha)
    comparison_path = ROOT / LATEST_COMPARISON
    comparison = read(check(comparison_path, LATEST_COMPARISON_SHA))
    if (
        comparison.get("status") != "AGRIMOE_FROZEN_FORMAL_COMPARISON_AUDIT_COMPLETE"
        or comparison.get("sample_count") != 188743
        or comparison.get("existing_metrics_reproduced") is not True
        or comparison.get("identical_compound_row_order_verified") is not True
        or comparison.get("new_predictions") != 0
        or comparison.get("test_forwards") != 0
        or comparison.get("baseline_suite_complete") is not True
        or comparison.get("pending_registered_baselines") != []
    ):
        raise ValueError("Unified formal audit is incomplete")
    validate_comparison_sources(comparison)
    aggregate_path = ROOT / "outputs/agrimoe_track_b_formal_test_v1/aggregate_report.json"
    check(aggregate_path, "490b66dceb761ed8ed481c6fe9836c411343cac7affb24f3a376c92108c10dbf")
    aggregate = read(aggregate_path)
    rejection_path = (
        ROOT / "outputs/agrimoe_fullscale_development_20260917_v1/acceptance_result.json"
    )
    check(rejection_path, "d67d7cd96e47b8dad6ca51228adee4ec904d853288dfdd8017603b67c341eae2")
    rejected = read(rejection_path)
    if any(
        rejected[k] is not False
        for k in ["development_gate_passed", "replacement_gate_passed", "freeze_recommended"]
    ):
        raise ValueError("Rejected development candidate status changed")
    if output.exists():
        raise FileExistsError("Paper evidence output already exists")
    output.mkdir(parents=True, exist_ok=False)
    evidence = {
        "status": "AGRIMOE_PAPER_EVIDENCE_SNAPSHOT_ASSEMBLED",
        "formal_agrimoe": {
            "sample_count_per_seed": 188743,
            "seeds": aggregate["seeds"],
            "metrics": aggregate["metrics"]["micro"],
            "macro_task": aggregate["metrics"]["macro_task"],
        },
        "native_dense_confirmation": report,
        "unified_formal_comparison": comparison,
        "fullscale_candidate_rejected": True,
        "sota_claim_supported": False,
        "candidate_promoted_to_final_model": False,
        "required_followup_decision": report["next_action"],
        "goal_completion_asserted": False,
        "references_opened_by_assembler": False,
        "limitations": [
            "Formal AgriMoE and Dense+LoRA are different model lines",
            "400 author-label controlled Train QA is an auxiliary benchmark, not the188743 Retained Test",
            "Mixed-hardware execution segments are explicitly registered in the confirmation report",
            "Confirmation is one frozen adapter seed; seed replication remains separate",
            *comparison["limitations"],
        ],
        "artifact_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                config_path,
                confirmation / "prediction_seal.json",
                confirmation / "confirmation_report.json",
                comparison_path,
                aggregate_path,
                rejection_path,
            ]
        },
    }
    (output / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    lines = [
        "# AgriMoE 论文证据快照",
        "",
        "本快照不宣称SOTA、不将Dense候选混称为正式AgriMoE，不自动promote模型。",
        "",
        "## 正式AgriMoE：三随机种子",
        "",
        "| 指标 | Micro mean ± sample std | Macro-task mean ± sample std |",
        "|---|---:|---:|",
    ]
    for metric in ["task_correct", "exact_match", "token_f1", "rouge_l", "parse_failure"]:
        micro = aggregate["metrics"]["micro"][metric]
        macro = aggregate["metrics"]["macro_task"][metric]
        lines.append(
            f'| {metric} | {micro["mean"]:.6f} ± {micro["std"]:.6f} | '
            f'{macro["mean"]:.6f} ± {macro["std"]:.6f} |'
        )
    lines += [
        "",
        "## Dense+LoRA独立确认：400样本、四臂",
        "",
        "| Arm | Semantic micro | Semantic macro | Raw strict | Raw token F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        values = report["metrics"]["arms"][arm]
        lines.append(
            f'| {arm} | {values["semantic_micro"]:.6f} | {values["semantic_macro"]:.6f} | '
            f'{values["raw_strict"]:.6f} | {values["raw_token_f1"]:.6f} |'
        )
    lines += [
        "",
        "## 预注册判定",
        "",
        f'全部gates通过：{report["passed"]}',
        f'下一步：`{report["next_action"]}`',
        "",
        "```json",
        json.dumps(report["gates"], indent=2),
        "```",
        "",
        "## 实验缺口与结论边界",
        "",
        f'尚未完成的注册基线：{comparison["pending_registered_baselines"]}',
        "正式比较是冻结checkpoint的事后样本bootstrap，未估计外部模型的训练seed方差。",
        "400样本确认不能代替正式Retained Test，也不能证明MoE组件带来收益。",
        "本快照不是Goal完成声明；后续门槛决策及必要实验另行记录。",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "status": evidence["status"],
                "output": str(output),
                "confirmation_passed": report["passed"],
                "next_action": report["next_action"],
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--config-sha256")
    args = parser.parse_args()
    assemble(
        args.output.resolve(),
        config_path=args.config.resolve() if args.config else None,
        config_sha=args.config_sha256,
    )


if __name__ == "__main__":
    main()
