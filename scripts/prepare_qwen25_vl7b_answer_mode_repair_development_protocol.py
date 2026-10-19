#!/usr/bin/env python3
"""Preregister complete Development for C1 against the immutable B0 predictions."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_完整Development预注册协议_v1.json"
)
C1_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_AnswerModeRepair预注册协议_v2.json"
)
OUTPUT_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_C1完整Development预注册协议_v1.json"
)
BASE_PROTOCOL_SHA256 = "cafcc7fdd8b29fa836966ebc378327ce525d781d07bb664e0c124efbb41248cf"
C1_PROTOCOL_SHA256 = "3931077251370920e83cf657c490e1290f8c368323bfc2ccab11910c24f299c9"
B0_RESULT = ROOT / "outputs/qwen25_vl7b_development_b0_20260920_v1/result.json"
C1_DIR = ROOT / "outputs/qwen25_vl7b_rgb_answer_mode_repair_c1_20260920_v2"


def validate_reusable_baseline(result: dict[str, Any]) -> None:
    policy = result.get("policy_audit", {})
    if (
        result.get("status") != "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_ARM_COMPLETED"
        or result.get("arm") != "b0_dense_continue"
        or int(result.get("sample_count", -1)) != 4_867
        or not all(result.get("checks", {}).values())
        or int(policy.get("parameter_updates", -1)) != 0
        or int(policy.get("test_forwards", -1)) != 0
    ):
        raise ValueError("B0 is not a complete reusable Development-only baseline")


def checked_reusable_baseline(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text())
    validate_reusable_baseline(result)
    expected_rows = {"full": 4_867, "visual_ablation": 256, "replay": 64}
    for label, expected_count in expected_rows.items():
        artifact = result["prediction_artifacts"][label]
        artifact_path = Path(artifact["path"]).resolve()
        if sha256_file(artifact_path) != artifact["sha256"]:
            raise ValueError(f"B0 {label} prediction identity differs")
        observed_count = sum(1 for line in artifact_path.open() if line.strip())
        if observed_count != expected_count:
            raise ValueError(f"B0 {label} prediction count differs")
    return result


def validate_c1_training_result(
    result: dict[str, Any], *, protocol_sha256: str, checkpoint_sha256: str
) -> None:
    invariants = result.get("invariants", {})
    required_true = (
        "dense_parent_loaded",
        "expert_clones_exact_at_initialization",
        "frozen_parameters_unchanged",
        "required_gradients_present",
    )
    required_zero = (
        "native_dense_ffn_replacements",
        "development_forwards",
        "test_forwards",
    )
    boolean_checks_pass = all(invariants.get(key) is True for key in required_true)
    zero_checks_pass = all(
        isinstance(invariants.get(key), int)
        and not isinstance(invariants.get(key), bool)
        and invariants[key] == 0
        for key in required_zero
    )
    if (
        result.get("status")
        != "QWEN25_VL7B_RGB_DENSE_WARMSTART_SCREEN_COMPLETED"
        or result.get("protocol_sha256") != protocol_sha256
        or result.get("arm") != "b1_warm_moe"
        or not boolean_checks_pass
        or not zero_checks_pass
        or result.get("checkpoint", {}).get("sha256") != checkpoint_sha256
    ):
        raise ValueError("C1 Train-only result is not complete and passing")


def main() -> None:
    if sha256_file(BASE_PROTOCOL) != BASE_PROTOCOL_SHA256:
        raise ValueError("base Development protocol identity differs")
    if sha256_file(C1_PROTOCOL) != C1_PROTOCOL_SHA256:
        raise ValueError("C1 Train-only protocol identity differs")
    b0_result = checked_reusable_baseline(B0_RESULT)
    c1_result_path = C1_DIR / "result.json"
    c1_checkpoint_path = C1_DIR / "checkpoint_train_only.pt"
    c1_result = json.loads(c1_result_path.read_text())
    validate_c1_training_result(
        c1_result,
        protocol_sha256=C1_PROTOCOL_SHA256,
        checkpoint_sha256=sha256_file(c1_checkpoint_path),
    )

    protocol = copy.deepcopy(json.loads(BASE_PROTOCOL.read_text()))
    protocol["scope"] = (
        "Immutable B0 Dense baseline versus single-variable C1 answer-mode-repaired "
        "Top-2 Bridge-MoE on all 4,867 Development samples"
    )
    protocol["inputs"]["warmstart_protocol"] = {
        "path": (
            "实验方案/"
            "AgriMoE_Qwen2.5-VL-7B_RGB_AnswerModeRepair预注册协议_v2.json"
        ),
        "sha256": C1_PROTOCOL_SHA256,
    }
    protocol["candidates"]["b1_warm_moe"] = {
        "role": "single-variable answer-mode-repaired Top-2 sparse candidate",
        "checkpoint": {
            "path": (
                "AgriMoE/outputs/"
                "qwen25_vl7b_rgb_answer_mode_repair_c1_20260920_v2/"
                "checkpoint_train_only.pt"
            ),
            "sha256": sha256_file(c1_checkpoint_path),
        },
        "training_result": {
            "path": (
                "AgriMoE/outputs/"
                "qwen25_vl7b_rgb_answer_mode_repair_c1_20260920_v2/result.json"
            ),
            "sha256": sha256_file(c1_result_path),
        },
    }
    protocol["baseline_reuse"] = {
        "reason": (
            "C1 changes only B1 Train answer-mode routing supervision; B0 weights, "
            "manifest, decoding and all frozen Development predictions are immutable."
        ),
        "result": {"path": str(B0_RESULT), "sha256": sha256_file(B0_RESULT)},
        "prediction_artifacts": b0_result["prediction_artifacts"],
        "test_forwards": 0,
        "new_model_forwards": 0,
    }
    protocol["implementation_sha256"].update(
        {
            (
                "scripts/"
                "prepare_qwen25_vl7b_answer_mode_repair_development_protocol.py"
            ): sha256_file(Path(__file__).resolve()),
            (
                "tests/"
                "test_qwen25_vl7b_answer_mode_repair_development_protocol.py"
            ): sha256_file(
                ROOT
                / "tests/test_qwen25_vl7b_answer_mode_repair_development_protocol.py"
            ),
        }
    )
    protocol["execution"]["outputs"]["b1_warm_moe"] = (
        "AgriMoE/outputs/qwen25_vl7b_development_c1_20260920_v1"
    )
    protocol["execution"]["final_report"] = (
        "AgriMoE/outputs/"
        "qwen25_vl7b_development_c1_comparison_20260920_v1/report.json"
    )
    protocol["decision_rule"] = (
        "Freeze C1 only when the reused B0 and new C1 pass every arm gate and C1 "
        "passes every unchanged paired selection gate; otherwise return to Train-only tuning."
    )
    if OUTPUT_PROTOCOL.exists():
        raise FileExistsError(f"refusing to overwrite protocol: {OUTPUT_PROTOCOL}")
    atomic_write_json(OUTPUT_PROTOCOL, protocol)
    print(
        json.dumps(
            {
                "status": "QWEN25_VL7B_C1_DEVELOPMENT_PREREGISTERED",
                "path": str(OUTPUT_PROTOCOL),
                "sha256": sha256_file(OUTPUT_PROTOCOL),
                "b0_reused_rows": 4_867,
                "c1_rows_to_generate": 4_867,
                "test_forwards": 0,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
