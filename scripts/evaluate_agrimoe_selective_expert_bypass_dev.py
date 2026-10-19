#!/usr/bin/env python3
"""Evaluate Train96-selected single-expert bypasses on canonical Development."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from scripts import diagnose_agrimoe_expert_leave_one_out_train as leave_one_out
from scripts import evaluate_agrimoe_selective_residual_bypass_dev as residual_dev
from scripts import run_gpu2_shared_agrimoe_v2 as resources
from scripts import tune_agrimoe_residual_preservation_dev as gate_api
from scripts.native_streaming_frozen_guard import FrozenStreamingGuard
from scripts.resume_native_dense_gpu4_confirmation import atomic_json

ROOT = residual_dev.ROOT
canonical = residual_dev.canonical
STATUS = "AGRIMOE_SELECTIVE_EXPERT_BYPASS_DEV_REGISTERED"
EXPECTED_SELECTED_EXPERTS = {"cddm::task_3": 0}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def selected_experts_from_report(report: dict[str, Any]) -> dict[str, int]:
    require(report.get("status") == "TRAIN_EXPERT_LEAVE_ONE_OUT_COMPLETE", "bad Train report")
    require(
        report.get("optimizer_updates") == 0
        and report.get("calibration_forwards") == 0
        and report.get("test_forwards") == 0
        and report.get("formal_test_used") is False
        and report.get("plantdoc400_references_read") is False
        and report.get("promote") is False,
        "Train report is not a frozen diagnostic",
    )
    rule = report.get("selection_rule")
    require(
        rule
        == {
            "metric": "single_expert_zero_minus_full_task_f1",
            "operator": ">=",
            "threshold": 0.05,
            "maximum_selected_experts_per_task": 1,
            "tie_break": "lowest_expert_index",
        },
        "Train selection rule drift",
    )
    recomputed = leave_one_out.select_expert_bypasses(
        report["single_expert_zero_minus_full_task_f1"]
    )
    require(recomputed == report.get("selected_expert_bypasses"), "Train selection differs")
    return recomputed


def validate(config: dict[str, Any], *, verify_data: bool) -> tuple[Any, ...]:
    require(config.get("status") == STATUS, "fixed selective expert registration required")
    require(config.get("expected_selected_experts") == EXPECTED_SELECTED_EXPERTS, "expert pin drift")
    require(
        config.get("development_samples") == 256
        and config.get("optimizer_updates") == 0
        and config.get("calibration_forwards") == 0
        and config.get("test_forwards") == 0
        and config.get("plantdoc400_references_allowed") is False
        and config.get("promote") is False,
        "bounded Development-only scope required",
    )
    source = config.get("source_science")
    require(
        source == {"path": str(canonical.CONFIG_REL), "sha256": canonical.CONFIG_SHA256},
        "canonical science source drift",
    )
    require(len(config.get("implementation", [])) >= 2, "implementation pins missing")
    for spec in config["implementation"]:
        residual_dev.checked(spec)
    train_report = residual_dev.read_checked(config["train_expert_report"])
    selected_experts = selected_experts_from_report(train_report)
    require(selected_experts == EXPECTED_SELECTED_EXPERTS, "selected experts differ")
    science, paths, data = canonical.load_fixed_registration(
        residual_dev.checked(source), canonical.CONFIG_SHA256, verify_data=verify_data
    )
    ordered_ids = science["calibration_id_sha256"]
    token = residual_dev._validate_canonical_report(
        residual_dev.read_checked(config["canonical_token_report"]), "token_moe", ordered_ids
    )
    dense = residual_dev._validate_canonical_report(
        residual_dev.read_checked(config["canonical_dense_report"]), "dense", ordered_ids
    )
    resource = config.get("resource", {})
    require(
        resource.get("gpu_uuid") == "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0"
        and 0 < resource.get("memory_fraction", 0) <= 1
        and resource.get("load_min_free_mib", 0) > 0
        and resource.get("resident_min_free_mib", 0) > 0
        and isinstance(resource.get("approved_owner_uids"), list),
        "resource guard missing",
    )
    return science, paths, data, train_report, selected_experts, token, dense


def run(config: dict[str, Any], config_sha256: str) -> dict[str, Any]:
    science, paths, data, train_report, selected_experts, token, dense = validate(
        config, verify_data=True
    )
    output = ROOT / config["output"]
    require(output.parent == ROOT / "outputs", "output must be a direct outputs child")
    require(not output.exists(), "selective expert output already exists; rerun forbidden")
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == config["resource"]["gpu_uuid"],
        "CUDA_VISIBLE_DEVICES must equal registered GPU UUID",
    )

    import torch
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
    from scripts.evaluate_agrimoe_track_b_calibration import TaskBatchSampler

    resources.check_resources(config["resource"])
    torch.cuda.set_per_process_memory_fraction(config["resource"]["memory_fraction"])
    model = gate_api.load_token(paths)
    canonical.set_eval_capacity_factor(model, "token_moe")
    model.requires_grad_(False).eval()
    guard = FrozenStreamingGuard(model)
    require(
        guard.sha256 == token["weight_fingerprint_sha256"],
        "loaded token-MoE fingerprint differs",
    )
    before = guard.check(full=True)
    install_generation_repair(model)
    samples = [sanitize_sample(sample, format_question=True) for sample in data["calibration"]]
    require(
        [canonical.sample_identity(sample) for sample in samples]
        == science["calibration_id_sha256"],
        "Development identity/order differs",
    )
    collator = VisionLanguageCollator(ConceptVocabulary.load(paths["concept_vocabulary"]))
    records: list[dict[str, Any] | None] = [None] * len(samples)
    bypassed_count = 0
    with torch.no_grad():
        for indices in TaskBatchSampler(samples, 4):
            resources.check_resources(config["resource"], resident=True)
            subset = [samples[index] for index in indices]
            keys = {residual_dev.task_key(sample) for sample in subset}
            require(len(keys) == 1, "task-batch sampler mixed dataset-task keys")
            task = next(iter(keys))
            zeroed = {selected_experts[task]} if task in selected_experts else set()
            for layer in model.moe_controller.layers:
                require(layer.config.num_specialists == 4, "expert topology differs")
                layer.router.zero_specialist_routes(zeroed)
            predictions = model.generate(
                collator(subset).to("cuda:0"), max_new_tokens=96, min_new_tokens=2
            )
            require(len(predictions) == len(subset), "Development generation count drift")
            bypassed_count += len(subset) if zeroed else 0
            for index, prediction, sample in zip(indices, predictions, subset):
                records[index] = canonical.score_output(sample, prediction)
    for layer in model.moe_controller.layers:
        layer.router.zero_specialist_routes(set())
    after = guard.check(full=True)
    require(before == after, "frozen parameter byte fingerprint changed")
    final_records = [record for record in records if record is not None]
    require(
        len(final_records) == 256
        and [row["id_sha256"] for row in final_records] == science["calibration_id_sha256"],
        "candidate Development output identity/order differs",
    )
    summary = canonical.summarize(final_records)
    result = {
        "status": "AGRIMOE_SELECTIVE_EXPERT_BYPASS_DEV_COMPLETE",
        "scope": "Train96-selected single-expert diagnostic on canonical Development",
        "config_sha256": config_sha256,
        "selection": {
            "selected_experts": selected_experts,
            "train_task_deltas": train_report["single_expert_zero_minus_full_task_f1"],
            "bypassed_development_samples": bypassed_count,
        },
        "records": final_records,
        "summary": summary,
        "comparisons": {
            "canonical_token_moe": residual_dev._comparison(summary, token["summary"]),
            "canonical_dense": residual_dev._comparison(summary, dense["summary"]),
        },
        "weight_fingerprint_sha256": before,
        "weight_fingerprint_after_sha256": after,
        "eval_capacity_factor": 2.0,
        "optimizer_updates": 0,
        "train_updates": 0,
        "calibration_forwards": 0,
        "test_forwards": 0,
        "formal_test_used": False,
        "plantdoc400_references_read": False,
        "train_selected_diagnostic": True,
        "independent_confirmation": False,
        "promote": False,
    }
    output.mkdir()
    atomic_json(output / "registration.json", config)
    atomic_json(output / "report.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    config = json.loads(
        residual_dev.checked({"path": str(args.config.resolve()), "sha256": args.sha256}).read_text()
    )
    result = run(config, args.sha256)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
