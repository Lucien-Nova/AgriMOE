#!/usr/bin/env python3
"""Preregister RGB-80k only after terminal Scale3072 Development failure."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE_PROTOCOL = (
    ROOT.parent / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_Scale3072预注册协议_v1.json"
)
SCALE_DEVELOPMENT_PROTOCOL = (
    ROOT.parent / "实验方案/AgriMoE_Qwen2.5-VL-7B_Scale3072完整Development预注册协议_v1.json"
)
SCALE_REPORT = (
    ROOT / "outputs/qwen25_vl7b_scale3072_development_comparison_20260920_v1/report.json"
)
MANIFEST = (
    ROOT / "outputs/qwen25_vl7b_rgb_plantexpert80k_manifest_20260920_v1/manifest.pt"
)
MANIFEST_REPORT = (
    ROOT / "outputs/qwen25_vl7b_rgb_plantexpert80k_manifest_20260920_v1/report.json"
)
OUTPUT_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_PlantExpert80K预注册协议_v1.json"
)

BASE_PROTOCOL_SHA256 = "dc5cc1b425c2693d866712f14900cba1244dee1d582edc0a15175974e8a5c890"
SCALE_DEVELOPMENT_PROTOCOL_SHA256 = (
    "f5a9a6ef3a415fc09059faf0a5affd0f9663de9973b5b0e6b7ec9087a467ddee"
)
MANIFEST_SHA256 = "3edcb55844cb83bb8f7ed283049e9c23a349847605ffb4b554c8c690fa1e5a46"
EXPECTED_SCALE_STATUS = "QWEN25_VL7B_SCALE3072_DEVELOPMENT_NO_DELIVERY_CANDIDATE"
REQUIRED_B2_CHECKS = (
    "runner_checks_pass",
    "route_load_noncollapsed",
    "task_route_specialized",
    "visual_dependence_positive",
    "visual_predictions_change",
    "deterministic_replay",
    "development_only",
    "gate_memory_overhead_acceptable",
    "gate_runtime_overhead_acceptable",
    "gate_no_severe_task_regression",
)


def validate_scale_report(report: dict[str, Any]) -> None:
    policy = report.get("policy_audit", {})
    arms = report.get("arms", {})
    if (
        report.get("status") != EXPECTED_SCALE_STATUS
        or report.get("selected_candidate") is not None
        or int(report.get("sample_count", -1)) != 4_867
        or report.get("protocol", {}).get("sha256")
        != SCALE_DEVELOPMENT_PROTOCOL_SHA256
        or set(arms) != {"b1_warm_moe", "b2_warm_moe_gate"}
        or any(int(arms[arm]["metrics"].get("sample_count", -1)) != 4_867 for arm in arms)
        or int(policy.get("parameter_updates", -1)) != 0
        or int(policy.get("test_forwards", -1)) != 0
        or policy.get("test_for_model_selection") is not False
    ):
        raise ValueError("Scale3072 report is not a terminal Development-only failure")


def fallback_arm(report: dict[str, Any]) -> str:
    """Retain the answer gate only when every registered relative safety check passes."""

    comparison = report["gate_comparison_b2_minus_b1"]
    checks = report["decision_checks"]["b2_warm_moe_gate"]
    lower = float(comparison["paired_bootstrap"]["ci95_lower"])
    minimum_task = float(comparison["minimum_dataset_task_difference"])
    thresholds = json.loads(SCALE_DEVELOPMENT_PROTOCOL.read_text())["selection_gates"]
    gate_is_safe = (
        all(checks.get(name) is True for name in REQUIRED_B2_CHECKS)
        and float(comparison["macro_dataset_task_difference"]) > 0.0
        and lower >= float(thresholds["minimum_bootstrap_ci95_lower"])
        and minimum_task >= float(thresholds["minimum_dataset_task_difference"])
    )
    return "b2_warm_moe_gate" if gate_is_safe else "b1_warm_moe"


def main() -> None:
    if sha256_file(BASE_PROTOCOL) != BASE_PROTOCOL_SHA256:
        raise ValueError("Scale3072 Train-only protocol identity differs")
    if (
        sha256_file(SCALE_DEVELOPMENT_PROTOCOL)
        != SCALE_DEVELOPMENT_PROTOCOL_SHA256
    ):
        raise ValueError("Scale3072 Development protocol identity differs")
    if sha256_file(MANIFEST) != MANIFEST_SHA256:
        raise ValueError("PlantExpertVQA-80k manifest identity differs")
    manifest_report = json.loads(MANIFEST_REPORT.read_text())
    if (
        manifest_report.get("manifest", {}).get("sha256") != MANIFEST_SHA256
        or int(manifest_report.get("manifest", {}).get("record_count", -1)) != 80_000
        or not all(manifest_report.get("checks", {}).values())
    ):
        raise ValueError("PlantExpertVQA-80k manifest audit is not passing")
    if not SCALE_REPORT.is_file():
        raise FileNotFoundError("terminal Scale3072 Development report is unavailable")
    report = json.loads(SCALE_REPORT.read_text())
    validate_scale_report(report)
    selected_arm = fallback_arm(report)
    output_name = (
        "qwen25_vl7b_rgb_plantexpert80k_gate_20260920_v1"
        if selected_arm == "b2_warm_moe_gate"
        else "qwen25_vl7b_rgb_plantexpert80k_20260920_v1"
    )

    protocol = copy.deepcopy(json.loads(BASE_PROTOCOL.read_text()))
    protocol["status"] = "QWEN25_VL7B_RGB_PLANTEXPERT80K_PREREGISTERED"
    protocol["experiment_id"] = "qwen25-vl7b-rgb-plantexpert80k-20260920-v1"
    protocol["scope"] = (
        "Train-only RGB coverage repair using 80,000 leakage-audited unique "
        "PlantExpertVQA visual groups; model, A1 initialization, optimizer, "
        "effective batch and losses remain fixed"
    )
    protocol["parents"]["scale3072_development_report"] = {
        "path": (
            "AgriMoE/outputs/"
            "qwen25_vl7b_scale3072_development_comparison_20260920_v1/report.json"
        ),
        "sha256": sha256_file(SCALE_REPORT),
        "status": report["status"],
        "sample_count": 4_867,
        "selected_candidate": None,
        "test_forwards": 0,
    }
    protocol["registered_findings"] = [
        "Scale3072 completed both 4,867-row Development arms with zero Test forwards.",
        "Neither Scale3072 arm passed all paper-delivery gates.",
        "The frozen PlantExpertVQA-80k cohort contains 80,000 unique Train image hashes.",
        f"The relative answer-gate policy selected {selected_arm} for the RGB-80k run.",
    ]
    protocol["hypothesis"] = (
        "If the low Qwen2.5-VL score is caused primarily by insufficient agricultural "
        "visual-language coverage, increasing unique Train images from 3,072 to 80,000 "
        "while preserving the architecture and optimization contract should improve "
        "generation fidelity and complete-Development performance."
    )
    protocol["execution"]["smoke"] = {
        "arms": [selected_arm],
        "train_exposures": 8,
        "gradient_accumulation": 8,
        "optimizer_updates": 1,
        "warmup_updates": 1,
        "save_every_updates": 1,
        "outputs": {
            selected_arm: f"AgriMoE/outputs/{output_name}_smoke"
        },
    }
    protocol["execution"]["screen"] = {
        "arms": [selected_arm],
        "train_exposures": 80_000,
        "gradient_accumulation": 8,
        "optimizer_updates": 10_000,
        "warmup_updates": 500,
        "save_every_updates": 250,
        "outputs": {selected_arm: f"AgriMoE/outputs/{output_name}"},
    }
    protocol["inputs"]["train_manifest"] = {
        "path": (
            "AgriMoE/outputs/"
            "qwen25_vl7b_rgb_plantexpert80k_manifest_20260920_v1/manifest.pt"
        ),
        "sha256": MANIFEST_SHA256,
        "ordered_identity_sha256": manifest_report["ordered_identity_sha256"],
        "record_count": 80_000,
        "unique_visual_group_count": 80_000,
        "answer_mode_counts": {"generation": 61_000, "short": 19_000},
    }
    protocol["runtime"]["entrypoint"] = (
        "AgriMoE/scripts/train_qwen25_vl7b_rgb_plantexpert80k.py"
    )
    protocol["acceptance"]["manifest"] = manifest_report["checks"]
    protocol["acceptance"]["training"] = {
        "arms": [selected_arm],
        "real_train_smoke_exposures": 8,
        "real_train_smoke_updates": 1,
        "same_A1_dense_parent": True,
        "train_exposures": 80_000,
        "optimizer_updates": 10_000,
        "effective_batch_size": 8,
        "required_gradient_groups_nonzero": True,
        "frozen_parameters_unchanged": True,
        "native_dense_ffn_replacements": 0,
        "development_forwards": 0,
        "test_forwards": 0,
    }
    protocol["acceptance"]["progression_policy"] = {
        "development": (
            "Only after all 80,000 Train exposures and invariants pass; then evaluate "
            "once on all 4,867 frozen Development rows."
        ),
        "multimodal_extension": (
            "MSI, HSI and paired inputs remain prohibited until a complete Development "
            "candidate passes every registered delivery gate."
        ),
        "test": "Prohibited until one unique paper-delivery candidate is frozen.",
    }
    protocol["implementation"].update(
        {
            "AgriMoE/scripts/prepare_qwen25_vl7b_rgb_plantexpert80k_manifest.py": sha256_file(
                ROOT / "scripts/prepare_qwen25_vl7b_rgb_plantexpert80k_manifest.py"
            ),
            "AgriMoE/scripts/train_qwen25_vl7b_rgb_plantexpert80k.py": sha256_file(
                ROOT / "scripts/train_qwen25_vl7b_rgb_plantexpert80k.py"
            ),
            "AgriMoE/scripts/prepare_qwen25_vl7b_rgb_plantexpert80k_protocol.py": sha256_file(
                Path(__file__).resolve()
            ),
            "AgriMoE/scripts/run_qwen25_vl7b_scale_to_plantexpert80k_gpu3_v1.sh": sha256_file(
                ROOT
                / "scripts/run_qwen25_vl7b_scale_to_plantexpert80k_gpu3_v1.sh"
            ),
            "AgriMoE/tests/test_qwen25_vl7b_rgb_plantexpert80k_manifest.py": sha256_file(
                ROOT / "tests/test_qwen25_vl7b_rgb_plantexpert80k_manifest.py"
            ),
            "AgriMoE/tests/test_qwen25_vl7b_rgb_plantexpert80k_runner.py": sha256_file(
                ROOT / "tests/test_qwen25_vl7b_rgb_plantexpert80k_runner.py"
            ),
            "AgriMoE/tests/test_qwen25_vl7b_rgb_plantexpert80k_protocol.py": sha256_file(
                ROOT / "tests/test_qwen25_vl7b_rgb_plantexpert80k_protocol.py"
            ),
        }
    )
    if OUTPUT_PROTOCOL.exists():
        raise FileExistsError(f"refusing to overwrite protocol: {OUTPUT_PROTOCOL}")
    atomic_write_json(OUTPUT_PROTOCOL, protocol)
    print(
        json.dumps(
            {
                "status": protocol["status"],
                "path": str(OUTPUT_PROTOCOL),
                "sha256": sha256_file(OUTPUT_PROTOCOL),
                "selected_arm": selected_arm,
                "train_exposures": 80_000,
                "optimizer_updates": 10_000,
                "development_forwards": 0,
                "test_forwards": 0,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
