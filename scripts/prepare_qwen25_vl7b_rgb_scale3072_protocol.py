#!/usr/bin/env python3
"""Preregister the 3,072-row RGB scale arm after complete C1 Development."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_AnswerModeRepair预注册协议_v2.json"
)
C1_DEVELOPMENT_PROTOCOL = (
    ROOT.parent / "实验方案/AgriMoE_Qwen2.5-VL-7B_C1完整Development预注册协议_v1.json"
)
C1_REPORT = (
    ROOT / "outputs/qwen25_vl7b_development_c1_comparison_20260920_v1/report.json"
)
SCALE_MANIFEST = (
    ROOT / "outputs/qwen25_vl7b_rgb_scale3072_manifest_20260920_v1/manifest.pt"
)
SCALE_MANIFEST_REPORT = (
    ROOT / "outputs/qwen25_vl7b_rgb_scale3072_manifest_20260920_v1/report.json"
)
OUTPUT_PROTOCOL = (
    ROOT.parent / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_Scale3072预注册协议_v1.json"
)
BASE_PROTOCOL_SHA256 = "3931077251370920e83cf657c490e1290f8c368323bfc2ccab11910c24f299c9"
C1_DEVELOPMENT_PROTOCOL_SHA256 = (
    "fb491f0ee09cd3440eae7f29620039faaba2e16cb3616821a27ac8ad18f07cb1"
)
SCALE_MANIFEST_SHA256 = "6e7c0c1e01e4389d94d4d0f583f256fc931b2665ceb886b1692078e272ef0940"
DELIVERY_MACRO_THRESHOLD = 0.4988301297
SCALE_ARMS = ("b1_warm_moe", "b2_warm_moe_gate")
TERMINAL_STATUSES = {
    "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_CANDIDATE_FROZEN",
    "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_NO_SPARSE_CANDIDATE",
}


def validate_c1_development_report(
    report: dict[str, Any], *, protocol_sha256: str
) -> float:
    policy = report.get("policy_audit", {})
    arm = report.get("arms", {}).get("b1_warm_moe", {})
    primary = arm.get("metrics", {}).get("primary", {})
    if (
        report.get("status") not in TERMINAL_STATUSES
        or int(report.get("sample_count", -1)) != 4_867
        or report.get("protocol", {}).get("sha256") != protocol_sha256
        or int(policy.get("parameter_updates", -1)) != 0
        or int(policy.get("test_forwards", -1)) != 0
        or policy.get("test_for_model_selection") is not False
        or int(arm.get("metrics", {}).get("sample_count", -1)) != 4_867
        or "macro_dataset_task" not in primary
    ):
        raise ValueError("C1 report is not a complete Development-only terminal result")
    return float(primary["macro_dataset_task"])


def main() -> None:
    if sha256_file(BASE_PROTOCOL) != BASE_PROTOCOL_SHA256:
        raise ValueError("C1 Train-only protocol identity differs")
    if (
        sha256_file(C1_DEVELOPMENT_PROTOCOL)
        != C1_DEVELOPMENT_PROTOCOL_SHA256
    ):
        raise ValueError("C1 Development protocol identity differs")
    if sha256_file(SCALE_MANIFEST) != SCALE_MANIFEST_SHA256:
        raise ValueError("RGB scale manifest identity differs")
    manifest_report = json.loads(SCALE_MANIFEST_REPORT.read_text())
    if not all(manifest_report.get("checks", {}).values()):
        raise ValueError("RGB scale manifest audit is not passing")
    if not C1_REPORT.is_file():
        raise FileNotFoundError("complete C1 Development report is not available")
    c1_report = json.loads(C1_REPORT.read_text())
    c1_macro = validate_c1_development_report(
        c1_report, protocol_sha256=C1_DEVELOPMENT_PROTOCOL_SHA256
    )
    if c1_macro >= DELIVERY_MACRO_THRESHOLD:
        raise ValueError(
            "C1 already meets the registered delivery macro threshold; "
            "the scale-only fallback is not authorized"
        )

    protocol = copy.deepcopy(json.loads(BASE_PROTOCOL.read_text()))
    protocol["experiment_id"] = "qwen25-vl7b-rgb-scale3072-c2-20260920-v1"
    protocol["scope"] = (
        "Train-only single-variable RGB data/exposure scale: corrected 12-bucket "
        "cohort increases from 64 to 256 rows per bucket; initialization, model, "
        "optimizer, effective batch and losses remain fixed"
    )
    protocol["parents"]["c1_development_report"] = {
        "path": (
            "AgriMoE/outputs/"
            "qwen25_vl7b_development_c1_comparison_20260920_v1/report.json"
        ),
        "sha256": sha256_file(C1_REPORT),
        "status": c1_report["status"],
        "sample_count": 4_867,
        "macro_dataset_task": c1_macro,
        "test_forwards": 0,
    }
    protocol["registered_findings"] = [
        "C1 completed all 4,867 frozen Development rows with zero Test forwards.",
        f"C1 macro dataset-task={c1_macro:.10f}, below the registered paper-delivery "
        f"threshold {DELIVERY_MACRO_THRESHOLD:.10f}.",
        "The corrected 768-row pilot is an exact sample-ID subset of the frozen "
        "3,072-row scale cohort.",
    ]
    protocol["hypothesis"] = (
        "Increasing only corrected Train rows and optimizer horizon by 4x will test "
        "whether the Qwen2.5-VL Bridge-MoE is exposure-limited; equal-exposure B1/B2 "
        "arms additionally isolate the identity-centered answer-mode gate."
    )
    protocol["execution"]["screen"] = {
        "arms": list(SCALE_ARMS),
        "train_exposures": 3_072,
        "gradient_accumulation": 8,
        "optimizer_updates": 384,
        "warmup_updates": 40,
        "save_every_updates": 32,
        "outputs": {
            "b1_warm_moe": (
                "AgriMoE/outputs/qwen25_vl7b_rgb_scale3072_c2_20260920_v1"
            ),
            "b2_warm_moe_gate": (
                "AgriMoE/outputs/"
                "qwen25_vl7b_rgb_scale3072_gate_c2_20260920_v1"
            ),
        },
    }
    protocol["inputs"]["train_manifest"] = {
        "path": (
            "AgriMoE/outputs/"
            "qwen25_vl7b_rgb_scale3072_manifest_20260920_v1/manifest.pt"
        ),
        "sha256": SCALE_MANIFEST_SHA256,
        "ordered_identity_sha256": manifest_report["ordered_identity_sha256"],
        "identity_without_answer_mode_sha256": manifest_report[
            "identity_without_answer_mode_sha256"
        ],
        "record_count": 3_072,
        "per_bucket": 256,
        "pilot_subset_count": 768,
    }
    protocol["runtime"]["entrypoint"] = (
        "AgriMoE/scripts/train_qwen25_vl7b_rgb_scale3072.py"
    )
    protocol["acceptance"]["manifest"] = {
        "record_count_3072": True,
        "twelve_balanced_buckets": True,
        "frozen_pilot_is_subset": True,
        "generation_count_2560": True,
        "short_count_512": True,
        "all_rows_train": True,
        "development_rows_zero": True,
        "test_rows_zero": True,
    }
    protocol["acceptance"]["training"] = {
        "arms": list(SCALE_ARMS),
        "single_variable_gate_comparison": True,
        "same_A1_dense_parent": True,
        "train_exposures": 3_072,
        "optimizer_updates": 384,
        "required_gradient_groups_nonzero": True,
        "frozen_parameters_unchanged": True,
        "native_dense_ffn_replacements": 0,
        "development_forwards": 0,
        "test_forwards": 0,
    }
    protocol["acceptance"]["progression_policy"] = {
        "development": (
            "Only after this Train-only run completes and every invariant passes; "
            "evaluate exactly once on all 4,867 frozen Development rows."
        ),
        "test": "Prohibited until one unique paper-delivery candidate is frozen.",
    }
    protocol["implementation"].update(
        {
            "AgriMoE/scripts/prepare_qwen25_vl7b_rgb_scale3072_manifest.py": sha256_file(
                ROOT / "scripts/prepare_qwen25_vl7b_rgb_scale3072_manifest.py"
            ),
            "AgriMoE/scripts/train_qwen25_vl7b_rgb_scale3072.py": sha256_file(
                ROOT / "scripts/train_qwen25_vl7b_rgb_scale3072.py"
            ),
            "AgriMoE/scripts/run_qwen25_vl7b_c1_to_scale3072_gpu3_v3.sh": sha256_file(
                ROOT / "scripts/run_qwen25_vl7b_c1_to_scale3072_gpu3_v3.sh"
            ),
            "AgriMoE/scripts/prepare_qwen25_vl7b_rgb_scale3072_protocol.py": sha256_file(
                Path(__file__).resolve()
            ),
            "AgriMoE/tests/test_qwen25_vl7b_rgb_scale3072_manifest.py": sha256_file(
                ROOT / "tests/test_qwen25_vl7b_rgb_scale3072_manifest.py"
            ),
            "AgriMoE/tests/test_qwen25_vl7b_rgb_scale3072_runner.py": sha256_file(
                ROOT / "tests/test_qwen25_vl7b_rgb_scale3072_runner.py"
            ),
            "AgriMoE/tests/test_qwen25_vl7b_rgb_scale3072_protocol.py": sha256_file(
                ROOT / "tests/test_qwen25_vl7b_rgb_scale3072_protocol.py"
            ),
        }
    )
    if OUTPUT_PROTOCOL.exists():
        raise FileExistsError(f"refusing to overwrite protocol: {OUTPUT_PROTOCOL}")
    atomic_write_json(OUTPUT_PROTOCOL, protocol)
    print(
        json.dumps(
            {
                "status": "QWEN25_VL7B_RGB_SCALE3072_PREREGISTERED",
                "path": str(OUTPUT_PROTOCOL),
                "sha256": sha256_file(OUTPUT_PROTOCOL),
                "c1_macro_dataset_task": c1_macro,
                "delivery_macro_threshold": DELIVERY_MACRO_THRESHOLD,
                "train_exposures": 3_072,
                "optimizer_updates": 384,
                "development_forwards": 0,
                "test_forwards": 0,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
