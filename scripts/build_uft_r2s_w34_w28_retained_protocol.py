#!/usr/bin/env python3
"""Freeze the W34 retained formal evaluation contract for the W28 Runner.

The builder only materializes a new protocol.  It does not load a model or run a
retained forward.  All manifests are read from the Phase-0 retained registry and
the separately audited decodable AgMMU derivative.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ROOT = WORKSPACE_ROOT / "实验方案"
OUTPUT = PROTOCOL_ROOT / "AgriMoE_UFT-R2-S_W34_W28未消费Retained正式评测预注册协议_v5.json"

W28_PREFLIGHT_PROTOCOL = PROTOCOL_ROOT / "AgriMoE_UFT-R2-S_W28正式组合RunnerDevelopment预检预注册协议_v1.json"
W28_PREFLIGHT_RESULT = CODE_ROOT / "outputs/uft_r2s_w28_formal_preflight_v1/result.json"
RUNTIME_TEMPLATE = PROTOCOL_ROOT / "AgriMoE_UFT-R2-S_W24_v7_AgroMindAS一次性正式评测预注册协议_v2.json"
RETAINED_REGISTRY = CODE_ROOT / "outputs/formal_suite_v1/dataset_roles_retained.json"
SC_FAILURE_RECORD = CODE_ROOT / "outputs/uft_r2s_w34_w28_formal_v1/agromind_sc.failed_attempt_v1.json"

DATASET_MANIFESTS = {
    "agmmu_decodable_eval": CODE_ROOT / "outputs/formal_suite_v1/retained/agmmu_decodable_eval_retained.json",
    "agromind_ar": CODE_ROOT / "outputs/formal_suite_v1/retained/agromind_ar_retained.json",
    "agromind_bd": CODE_ROOT / "outputs/formal_suite_v1/retained/agromind_bd_retained.json",
    "agromind_ctr": CODE_ROOT / "outputs/formal_suite_v1/retained/agromind_ctr_retained.json",
    "agromind_sc_visual": CODE_ROOT / "outputs/formal_suite_v1/retained/agromind_sc_visual_retained.json",
    "agromind_sl": CODE_ROOT / "outputs/formal_suite_v1/retained/agromind_sl_retained.json",
    "agromind_sr": CODE_ROOT / "outputs/formal_suite_v1/retained/agromind_sr_retained.json",
}

DATASET_SEEDS = {
    "agmmu_decodable_eval": 20261001,
    "agromind_ar": 20261002,
    "agromind_bd": 20261003,
    "agromind_ctr": 20261004,
    "agromind_sc": 20261005,
    "agromind_sc_visual": 20261006,
    "agromind_sl": 20261007,
    "agromind_sr": 20261008,
}

CHECKPOINT_INTERVALS = {
    "agmmu_decodable_eval": 64,
    "agromind_ar": 64,
    "agromind_bd": 64,
    "agromind_ctr": 64,
    "agromind_sc": 64,
    "agromind_sc_visual": 64,
    "agromind_sl": 64,
    "agromind_sr": 64,
}


def spec(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    try:
        relative = resolved.relative_to(WORKSPACE_ROOT)
        path_value = str(relative)
    except ValueError:
        path_value = str(resolved)
    return {"path": path_value, "sha256": sha256_file(resolved)}


def verify_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label}: {path}")
    return json.loads(path.read_text())


def manifest_spec(path: Path) -> dict[str, Any]:
    payload = verify_json(path, "retained manifest")
    records = payload.get("records", ())
    if payload.get("role") != "independent_test_candidate":
        raise ValueError(f"manifest is not an independent retained candidate: {path}")
    if int(payload.get("retained_question_count", -1)) != len(records):
        raise ValueError(f"manifest count mismatch: {path}")
    return {
        **spec(path),
        "sample_count": len(records),
        "dataset": str(payload["dataset"]),
        "split": str(payload["split"]),
        "role": str(payload["role"]),
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite protocol: {OUTPUT}")
    w28_protocol = verify_json(W28_PREFLIGHT_PROTOCOL, "W28 protocol")
    w28_result = verify_json(W28_PREFLIGHT_RESULT, "W28 preflight result")
    if w28_result.get("status") != "W28_FORMAL_DEVELOPMENT_PREFLIGHT_COMPLETED":
        raise ValueError("W28 formal Development preflight is not complete")
    if w28_result.get("preflight_passed") is not True or not all(
        w28_result.get("checks", {}).values()
    ):
        raise ValueError("W28 formal Development preflight did not pass every check")
    runtime_template = verify_json(RUNTIME_TEMPLATE, "runtime template protocol")
    registry = verify_json(RETAINED_REGISTRY, "retained registry")

    manifests = {
        key: manifest_spec(path) for key, path in DATASET_MANIFESTS.items()
    }
    expected_pairs = {
        "agromind_ar": ("AgroMind", "AR"),
        "agromind_bd": ("AgroMind", "BD"),
        "agromind_ctr": ("AgroMind", "CTR"),
        "agromind_sc_visual": ("AgroMind", "SC"),
        "agromind_sl": ("AgroMind", "SL"),
        "agromind_sr": ("AgroMind", "SR"),
        "agmmu_decodable_eval": ("AgMMU", "filtered_eval"),
    }
    for key, (dataset, split) in expected_pairs.items():
        if (manifests[key]["dataset"], manifests[key]["split"]) != (dataset, split):
            raise ValueError(f"manifest dataset/split changed for {key}")
    if not registry.get("source_audits", {}).get("retained", {}).get("passed"):
        raise ValueError("retained registry audit is not passing")

    artifacts = {
        "w28_preflight_protocol": spec(W28_PREFLIGHT_PROTOCOL),
        "w28_preflight_result": spec(W28_PREFLIGHT_RESULT),
        "retained_registry": spec(RETAINED_REGISTRY),
        "runtime_template_protocol": spec(RUNTIME_TEMPLATE),
        "failed_agromind_sc_attempt": spec(SC_FAILURE_RECORD),
    }
    for name, value in w28_protocol["artifacts"].items():
        artifacts[name] = copy.deepcopy(value)
    runtime_inputs = copy.deepcopy(runtime_template["runtime_inputs"])

    outputs = {
        key: f"AgriMoE/outputs/uft_r2s_w34_w28_formal_v1/{key}.json"
        for key in manifests
    }
    progress = {
        key: f"AgriMoE/outputs/uft_r2s_w34_w28_formal_v1/{key}.progress.pt"
        for key in manifests
    }
    markers = {
        key: f"AgriMoE/outputs/uft_r2s_w34_w28_formal_v1/{key}.consumed.json"
        for key in manifests
    }
    implementation_paths = (
        "scripts/evaluate_uft_r2s_w34_w28_retained.py",
        "scripts/evaluate_uft_r2s_w28_formal.py",
        "scripts/evaluate_uft_r2s_w25_development_train_candidates_v7.py",
        "scripts/evaluate_uft_r2s_w24_development_train_candidates_v7.py",
        "scripts/evaluate_uft_r2s_w24_development_answer_modes.py",
        "scripts/evaluate_uft_r2s_w24_development_answer_modes_v3.py",
        "scripts/evaluate_uft_r2s_w24_development_answer_modes_v4.py",
        "scripts/evaluate_uft_r2s_w24_development_answer_modes_v5.py",
        "scripts/evaluate_uft_r2s_w24_development_choice_v6.py",
        "scripts/evaluate_uft_r2s_w28_cross_fitted_prior_calibration.py",
        "scripts/evaluate_uft_retained_rgb.py",
        "scripts/build_uft_r2s_factor_cache.py",
        "scripts/train_uft_r2s_w24_progressive_unfreeze.py",
        "agrimoe/models/language/qwen_bridge.py",
        "agrimoe/models/language/online_bridge.py",
        "agrimoe/models/language/expert_feature_visual_summary.py",
        "agrimoe/data/formal.py",
        "agrimoe/data/stage4_cache.py",
        "agrimoe/evaluation/formal_vlm.py",
    )
    implementation = {
        path: sha256_file(CODE_ROOT / path) for path in implementation_paths
    }
    implementation["scripts/build_uft_r2s_w34_w28_retained_protocol.py"] = sha256_file(
        Path(__file__)
    )

    protocol = {
        "format_version": 1,
        "scope": "W34 W28 frozen one-time formal evaluation on unconsumed retained candidates",
        "status": "W34_W28_RETAINED_FORMAL_PREREGISTERED",
        "registered_at": "2026-08-30",
        "purpose": {
            "primary": "Report independent retained/Test evidence after the passing W28 Development Runner preflight.",
            "formal_evaluation_authorized": True,
            "result_selection_authorized": False,
        },
        "data_boundary": {
            "allowed_partitions": ["retained"],
            "parameter_updates": 0,
            "formal_test_forwards": "one per retained sample per W28 teacher-forced/decode path",
            "formal_evaluation_authorized": True,
            "retained_result_use": "report_only",
            "post_result_selection": False,
            "formal_consumption_markers_required": True,
            "parameter_prompt_scorer_checkpoint_selection_from_result": False,
        },
        "runner": {
            "base": "W24 frozen W22R/W22G composition",
            "adapter": "W25 frozen decoder visual-summary expert adapter",
            "prior": "W28 frozen cross-fitted group prior selector",
            "choice_decoder": "constrained first-token likelihood over source-valid letters",
            "candidate_decoder": "W28 prior-adjusted mean answer-token likelihood including EOS over Train-only candidates",
            "fallback_decoder": "greedy generation with source answer-mode budget",
            "scorer": "frozen source-native answer-mode parser and scorer",
        },
        "artifacts": artifacts,
        "runtime_inputs": runtime_inputs,
        "manifests": manifests,
        "execution": {
            "batch_size": 4,
            "checkpoint_interval_batches": CHECKPOINT_INTERVALS,
            "seed": DATASET_SEEDS,
            "outputs": outputs,
            "progress": progress,
            "consumption_markers": markers,
            "output_overwrite": False,
            "resume_requires_identity_match": True,
        },
        "prohibited": {
            "already_consumed_dataset_keys": [
                "cddm_test_diagnosis",
                "plantexpertvqa_test",
                "earthvqa_val",
                "agmmu_filtered_eval",
                "agromind_as",
                "agromind_co",
                "agromind_gsr",
                "agromind_oc",
                "agromind_pdd",
                "agromind_pl",
                "agromind_vpr",
            ],
            "previously_rejected_dataset_keys": ["agromind_sc"],
            "change_after_first_consumption": [
                "checkpoint",
                "prompt",
                "scorer",
                "decoder",
                "manifest",
                "batch_size",
                "seed",
                "output_path",
            ],
            "cross_dataset_result_selection": True,
        },
        "implementation_sha256": implementation,
    }
    atomic_write_json(OUTPUT, protocol)
    print(
        json.dumps(
            {
                "protocol": str(OUTPUT.resolve()),
                "protocol_sha256": sha256_file(OUTPUT),
                "datasets": {
                    key: {
                        "sample_count": value["sample_count"],
                        "manifest_sha256": value["sha256"],
                        "output": outputs[key],
                    }
                    for key, value in manifests.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
