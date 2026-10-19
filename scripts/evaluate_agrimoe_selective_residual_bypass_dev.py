#!/usr/bin/env python3
"""Evaluate a Train-selected hard residual bypass on fixed canonical Development."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from scripts import evaluate_agrimoe_canonical_contract_dev as canonical
from scripts import run_gpu2_shared_agrimoe_v2 as resources
from scripts import tune_agrimoe_residual_preservation_dev as gate_api
from scripts.native_streaming_frozen_guard import FrozenStreamingGuard
from scripts.prepare_w35_candidate_head_pilot import digest
from scripts.resume_native_dense_gpu4_confirmation import atomic_json

ROOT = canonical.ROOT
STATUS = "AGRIMOE_SELECTIVE_RESIDUAL_BYPASS_DEV_REGISTERED"
SELECTION_METRIC = "zero_minus_full_task_f1"
SELECTION_THRESHOLD = 0.05
EXPECTED_SELECTED_TASKS = ["cddm::task_3"]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def checked(spec: dict[str, str]) -> Path:
    path = Path(spec["path"])
    path = path if path.is_absolute() else ROOT / path
    require(path.is_file() and not path.is_symlink(), f"missing or symlinked artifact: {path}")
    require(digest(path) == spec["sha256"], f"SHA-256 mismatch: {path}")
    return path


def read_checked(spec: dict[str, str]) -> dict[str, Any]:
    return json.loads(checked(spec).read_text())


def select_task_bypasses(
    report: dict[str, Any], threshold: float = SELECTION_THRESHOLD
) -> list[str]:
    """Select public dataset-task keys at the inclusive preregistered threshold."""

    require(report.get("status") == "TRAIN_RESIDUAL_CAUSAL_PROBE_COMPLETE", "bad Train probe")
    require(
        report.get("optimizer_updates") == 0
        and report.get("calibration_forwards") == 0
        and report.get("test_forwards") == 0
        and report.get("promote") is False,
        "Train probe is not a frozen non-promoting diagnostic",
    )
    values = report.get(SELECTION_METRIC)
    require(isinstance(values, dict) and values, "Train probe task deltas missing")
    require(type(threshold) is float and threshold == SELECTION_THRESHOLD, "selection threshold drift")
    selected: list[str] = []
    for key, value in sorted(values.items()):
        require(
            isinstance(key, str)
            and "::task_" in key
            and isinstance(value, (int, float))
            and not isinstance(value, bool),
            "invalid Train probe task delta",
        )
        if float(value) >= threshold:
            selected.append(key)
    return selected


def task_key(sample: Any) -> str:
    dataset = sample.stage2.sample_id.split("::", 1)[0]
    return f"{dataset}::task_{int(sample.stage2.semantics.task_id)}"


def _validate_canonical_report(
    report: dict[str, Any], arm: str, ordered_ids: list[str]
) -> dict[str, Any]:
    require(report.get("status") == "AGRIMOE_CANONICAL_ARM_COMPLETE", f"bad {arm} comparator")
    require(report.get("arm") == arm, f"wrong {arm} comparator arm")
    require(report.get("optimizer_updates") == 0 and report.get("promote") is False, "bad comparator scope")
    records = report.get("records")
    require(
        isinstance(records, list)
        and len(records) == 256
        and [row.get("id_sha256") for row in records] == ordered_ids,
        f"{arm} comparator identity/order differs",
    )
    require(report.get("summary") == canonical.summarize(records), f"{arm} comparator summary differs")
    return report


def validate(config: dict[str, Any], *, verify_data: bool) -> tuple[Any, ...]:
    require(config.get("status") == STATUS, "fixed selective bypass registration required")
    require(
        config.get("selection_rule")
        == {
            "source": "frozen_train96_residual_bypass",
            "metric": SELECTION_METRIC,
            "operator": ">=",
            "threshold": SELECTION_THRESHOLD,
            "action": "hard_bypass_all_specialists_for_public_dataset_task",
        },
        "selection rule drift",
    )
    require(config.get("expected_selected_tasks") == EXPECTED_SELECTED_TASKS, "selected task pin drift")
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
    for spec in config.get("implementation", []):
        checked(spec)

    train_report = read_checked(config["train_bypass_report"])
    selected_tasks = select_task_bypasses(train_report)
    require(selected_tasks == config["expected_selected_tasks"], "Train-selected task set differs")

    science, paths, data = canonical.load_fixed_registration(
        checked(source), canonical.CONFIG_SHA256, verify_data=verify_data
    )
    ordered_ids = science["calibration_id_sha256"]
    token = _validate_canonical_report(
        read_checked(config["canonical_token_report"]), "token_moe", ordered_ids
    )
    dense = _validate_canonical_report(
        read_checked(config["canonical_dense_report"]), "dense", ordered_ids
    )
    resource = config.get("resource", {})
    require(
        isinstance(resource.get("gpu_uuid"), str)
        and resource.get("memory_fraction", 0) > 0
        and resource.get("memory_fraction", 1) <= 1
        and resource.get("load_min_free_mib", 0) > 0
        and resource.get("resident_min_free_mib", 0) > 0
        and isinstance(resource.get("approved_owner_uids"), list),
        "resource guard missing",
    )
    return science, paths, data, train_report, selected_tasks, token, dense


def _comparison(candidate: dict[str, Any], comparator: dict[str, Any]) -> dict[str, Any]:
    candidate_groups = candidate["groups"]
    comparator_groups = comparator["groups"]
    require(set(candidate_groups) == set(comparator_groups), "comparator task groups differ")
    require(
        {key: value["count"] for key, value in candidate_groups.items()}
        == {key: value["count"] for key, value in comparator_groups.items()},
        "comparator task counts differ",
    )
    taskwise = {
        key: candidate_groups[key]["answer_token_f1"]
        - comparator_groups[key]["answer_token_f1"]
        for key in sorted(candidate_groups)
    }
    return {
        "macro_dataset_task_answer_token_f1_delta": candidate[
            "macro_dataset_task_answer_token_f1"
        ]
        - comparator["macro_dataset_task_answer_token_f1"],
        "taskwise_answer_token_f1_delta": taskwise,
        "minimum_task_delta": min(taskwise.values()),
    }


def run(config: dict[str, Any], config_sha256: str) -> dict[str, Any]:
    science, paths, data, train_report, selected_tasks, token, dense = validate(
        config, verify_data=True
    )
    output = Path(config["output"])
    output = output if output.is_absolute() else ROOT / output
    require(output.parent == ROOT / "outputs", "output must be a direct outputs child")
    require(not output.exists(), "selective bypass output already exists; rerun forbidden")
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
        "loaded token-MoE fingerprint differs from canonical comparator",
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
    all_specialists = set(range(model.moe_controller.layers[0].config.num_specialists))
    bypassed_count = 0
    with torch.no_grad():
        for indices in TaskBatchSampler(samples, 4):
            resources.check_resources(config["resource"], resident=True)
            subset = [samples[index] for index in indices]
            keys = {task_key(sample) for sample in subset}
            require(len(keys) == 1, "task-batch sampler mixed dataset-task keys")
            bypass = next(iter(keys)) in selected_tasks
            for layer in model.moe_controller.layers:
                require(
                    layer.config.num_specialists == len(all_specialists),
                    "MoE specialist topology differs across layers",
                )
                layer.router.zero_specialist_routes(all_specialists if bypass else set())
            predictions = model.generate(
                collator(subset).to("cuda:0"), max_new_tokens=96, min_new_tokens=2
            )
            require(len(predictions) == len(subset), "Development generation count drift")
            bypassed_count += len(subset) if bypass else 0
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
        "status": "AGRIMOE_SELECTIVE_RESIDUAL_BYPASS_DEV_COMPLETE",
        "scope": "Train-selected diagnostic on fixed canonical Development; not confirmation",
        "config_sha256": config_sha256,
        "selection": {
            "source_metric": SELECTION_METRIC,
            "threshold": SELECTION_THRESHOLD,
            "selected_tasks": selected_tasks,
            "train_task_deltas": train_report[SELECTION_METRIC],
            "action": "hard_bypass_all_specialists",
            "bypassed_development_samples": bypassed_count,
        },
        "records": final_records,
        "summary": summary,
        "comparisons": {
            "canonical_token_moe": _comparison(summary, token["summary"]),
            "canonical_dense": _comparison(summary, dense["summary"]),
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config_path = args.config.resolve()
    config = json.loads(checked({"path": str(config_path), "sha256": args.sha256}).read_text())
    result = run(config, args.sha256)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
