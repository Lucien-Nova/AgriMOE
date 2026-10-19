#!/usr/bin/env python3
"""Run a fixed Train96 single-expert leave-one-out causal diagnostic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts import diagnose_agrimoe_train_contract as probe
from scripts import run_gpu2_shared_agrimoe_v2 as resource
from scripts import tune_agrimoe_residual_preservation_dev as gate_api
from scripts.native_streaming_frozen_guard import FrozenStreamingGuard
from scripts.resume_native_dense_gpu4_confirmation import atomic_json

ROOT = probe.ROOT
STATUS = "AGRIMOE_TRAIN_EXPERT_LEAVE_ONE_OUT_REGISTERED"
SELECTION_THRESHOLD = 0.05
NUM_EXPERTS = 4
CONDITIONS = ["full_residual", *[f"zero_expert_{index}" for index in range(NUM_EXPERTS)]]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def select_expert_bypasses(
    task_deltas: dict[str, dict[str, float]], threshold: float = SELECTION_THRESHOLD
) -> dict[str, int]:
    """Choose at most one expert per task, breaking equal deltas by expert index."""

    require(type(threshold) is float and threshold == SELECTION_THRESHOLD, "threshold drift")
    selected: dict[str, int] = {}
    expected = {f"zero_expert_{index}" for index in range(NUM_EXPERTS)}
    for task, values in sorted(task_deltas.items()):
        require(isinstance(task, str) and "::task_" in task, "invalid task key")
        require(isinstance(values, dict) and set(values) == expected, "expert conditions differ")
        ranked: list[tuple[float, int]] = []
        for label, value in values.items():
            require(
                isinstance(value, (int, float)) and not isinstance(value, bool),
                "invalid expert delta",
            )
            ranked.append((float(value), int(label.rsplit("_", 1)[1])))
        best_delta, best_expert = min(ranked, key=lambda item: (-item[0], item[1]))
        if best_delta >= threshold:
            selected[task] = best_expert
    return selected


def _validate_config(config: dict[str, Any]) -> None:
    require(config.get("status") == STATUS, "fixed leave-one-out registration required")
    require(config.get("conditions") == CONDITIONS, "leave-one-out conditions differ")
    require(config.get("sample_count") == 96, "Train96 sample count required")
    require(config.get("generation_requests") == 96 * len(CONDITIONS), "generation budget differs")
    require(
        config.get("optimizer_updates") == 0
        and config.get("calibration_forwards") == 0
        and config.get("test_forwards") == 0
        and config.get("plantdoc400_references_allowed") is False
        and config.get("promote") is False,
        "Train-only non-promoting diagnostic required",
    )
    require(config.get("selection_threshold") == SELECTION_THRESHOLD, "selection threshold drift")
    require(len(config.get("implementation", [])) >= 2, "implementation pins missing")
    for spec in config["implementation"]:
        probe.checked(spec)


def run(config: dict[str, Any], config_sha256: str) -> None:
    _validate_config(config)
    source = json.loads(probe.checked(config["source_train_probe_registration"]).read_text())
    paths, selected = probe.validate_probe(source)
    require(config["probe_id_sha256"] == source["probe_id_sha256"], "fixed Train96 IDs differ")
    out = ROOT / config["output"]
    require(not out.exists(), "leave-one-out output already exists; rerun forbidden")

    import torch
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from scripts.agrimoe_development_repair import sanitize_sample

    resource.check_resources(config)
    out.mkdir()
    atomic_json(out / "registration.json", config)
    torch.cuda.set_per_process_memory_fraction(config["memory_fraction"])
    model = gate_api.load_token(paths)
    model.requires_grad_(False).eval()
    guard = FrozenStreamingGuard(model)
    expected = json.loads(probe.checked(config["token_canonical_report"]).read_text())[
        "weight_fingerprint_sha256"
    ]
    require(guard.sha256 == expected, "token inherited fingerprint differs")
    samples = [sanitize_sample(sample, format_question=True) for sample in selected]
    collator = VisionLanguageCollator(ConceptVocabulary.load(paths["concept_vocabulary"]))
    summaries: dict[str, dict[str, Any]] = {}
    for condition in CONDITIONS:
        zeroed = set() if condition == "full_residual" else {int(condition.rsplit("_", 1)[1])}
        for layer in model.moe_controller.layers:
            require(layer.config.num_specialists == NUM_EXPERTS, "expert topology differs")
            layer.router.zero_specialist_routes(zeroed)
        scored: list[dict[str, Any]] = []
        with torch.no_grad():
            for start in range(0, 96, 4):
                resource.check_resources(config, resident=True)
                part = samples[start : start + 4]
                values = model.generate(
                    collator(part).to("cuda:0"), max_new_tokens=96, min_new_tokens=2
                )
                require(len(values) == len(part), "leave-one-out generation count differs")
                scored += [probe.score_output(sample, value) for sample, value in zip(part, values)]
        guard.check(full=True)
        summary = probe.summarize(scored)
        summaries[condition] = summary
        atomic_json(
            out / f"{condition}.json",
            {
                "scope": "FIXED96_TRAIN_SINGLE_EXPERT_LEAVE_ONE_OUT",
                "config_sha256": config_sha256,
                "condition": condition,
                "zeroed_experts": sorted(zeroed),
                "weight_fingerprint_sha256": guard.sha256,
                "optimizer_updates": 0,
                "records": scored,
                "summary": summary,
            },
        )
        print("EXPERT_LEAVE_ONE_OUT_COMPLETE", condition, summary["macro_dataset_task_token_f1"], flush=True)
    for layer in model.moe_controller.layers:
        layer.router.zero_specialist_routes(set())
    guard.check(full=True)
    baseline = summaries["full_residual"]["groups"]
    task_deltas = {
        task: {
            condition: summaries[condition]["groups"][task]["token_f1"] - values["token_f1"]
            for condition in CONDITIONS[1:]
        }
        for task, values in baseline.items()
    }
    selected_experts = select_expert_bypasses(task_deltas)
    report = {
        "status": "TRAIN_EXPERT_LEAVE_ONE_OUT_COMPLETE",
        "conditions": CONDITIONS,
        "results": summaries,
        "single_expert_zero_minus_full_task_f1": task_deltas,
        "selection_rule": {
            "metric": "single_expert_zero_minus_full_task_f1",
            "operator": ">=",
            "threshold": SELECTION_THRESHOLD,
            "maximum_selected_experts_per_task": 1,
            "tie_break": "lowest_expert_index",
        },
        "selected_expert_bypasses": selected_experts,
        "optimizer_updates": 0,
        "calibration_forwards": 0,
        "test_forwards": 0,
        "formal_test_used": False,
        "plantdoc400_references_read": False,
        "promote": False,
        "limits": "Train96 diagnostic only; selected expert masks require a separate fixed Development evaluation",
    }
    atomic_json(out / "report.json", report)
    print("TRAIN_EXPERT_LEAVE_ONE_OUT_COMPLETE_NO_PROMOTION", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    config = json.loads(
        probe.checked({"path": str(args.config.resolve()), "sha256": args.sha256}).read_text()
    )
    run(config, args.sha256)


if __name__ == "__main__":
    main()
