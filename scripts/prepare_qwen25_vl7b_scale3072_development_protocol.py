#!/usr/bin/env python3
"""Preregister complete Development for the equal-exposure Scale3072 B1/B2 arms."""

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
SCALE_PROTOCOL = (
    ROOT.parent / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_Scale3072预注册协议_v1.json"
)
OUTPUT_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_Scale3072完整Development预注册协议_v1.json"
)
BASE_PROTOCOL_SHA256 = "cafcc7fdd8b29fa836966ebc378327ce525d781d07bb664e0c124efbb41248cf"
ARM_OUTPUTS = {
    "b1_warm_moe": ROOT / "outputs/qwen25_vl7b_rgb_scale3072_c2_20260920_v1",
    "b2_warm_moe_gate": (
        ROOT / "outputs/qwen25_vl7b_rgb_scale3072_gate_c2_20260920_v1"
    ),
}
DELIVERY_GATES = {
    "minimum_macro_dataset_task": 0.4988301297,
    "minimum_generation_token_f1": 0.5074497250,
    "minimum_short_task_correct": 0.4039473684,
}


def validate_scale_training_result(
    result: dict[str, Any], *, arm: str, protocol_sha256: str, checkpoint_sha256: str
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
    if (
        result.get("status")
        != "QWEN25_VL7B_RGB_DENSE_WARMSTART_SCREEN_COMPLETED"
        or result.get("protocol_sha256") != protocol_sha256
        or result.get("arm") != arm
        or int(result.get("training", {}).get("train_exposures", -1)) != 3_072
        or int(result.get("training", {}).get("optimizer_updates", -1)) != 384
        or any(invariants.get(key) is not True for key in required_true)
        or any(
            not isinstance(invariants.get(key), int)
            or isinstance(invariants.get(key), bool)
            or invariants[key] != 0
            for key in required_zero
        )
        or result.get("checkpoint", {}).get("sha256") != checkpoint_sha256
    ):
        raise ValueError(f"{arm} is not a complete passing Scale3072 Train-only result")


def main() -> None:
    if sha256_file(BASE_PROTOCOL) != BASE_PROTOCOL_SHA256:
        raise ValueError("base Development protocol identity differs")
    if not SCALE_PROTOCOL.is_file():
        raise FileNotFoundError("Scale3072 Train-only protocol is missing")
    scale_protocol_sha = sha256_file(SCALE_PROTOCOL)
    scale_protocol = json.loads(SCALE_PROTOCOL.read_text())
    execution = scale_protocol.get("execution", {}).get("screen", {})
    if (
        scale_protocol.get("status")
        != "QWEN25_VL7B_RGB_DENSE_WARMSTART_SCREEN_PREREGISTERED"
        or execution.get("arms") != list(ARM_OUTPUTS)
        or int(execution.get("train_exposures", -1)) != 3_072
        or int(execution.get("optimizer_updates", -1)) != 384
        or int(scale_protocol.get("data_boundary", {}).get("development_forwards", -1))
        != 0
        or int(scale_protocol.get("data_boundary", {}).get("test_forwards", -1)) != 0
    ):
        raise ValueError("Scale3072 Train-only protocol contract differs")

    candidates = {}
    for arm, output_dir in ARM_OUTPUTS.items():
        result_path = output_dir / "result.json"
        checkpoint_path = output_dir / "checkpoint_train_only.pt"
        if not result_path.is_file() or not checkpoint_path.is_file():
            raise FileNotFoundError(f"{arm} Scale3072 training artifacts are missing")
        result = json.loads(result_path.read_text())
        checkpoint_sha = sha256_file(checkpoint_path)
        validate_scale_training_result(
            result,
            arm=arm,
            protocol_sha256=scale_protocol_sha,
            checkpoint_sha256=checkpoint_sha,
        )
        candidates[arm] = {
            "role": (
                "Scale3072 Top-2 Bridge-MoE without answer-mode gate"
                if arm == "b1_warm_moe"
                else "Scale3072 Top-2 Bridge-MoE with identity-centered answer-mode gate"
            ),
            "checkpoint": {
                "path": str(checkpoint_path.relative_to(ROOT.parent)),
                "sha256": checkpoint_sha,
            },
            "training_result": {
                "path": str(result_path.relative_to(ROOT.parent)),
                "sha256": sha256_file(result_path),
            },
        }

    protocol = copy.deepcopy(json.loads(BASE_PROTOCOL.read_text()))
    protocol["scope"] = (
        "Equal-exposure Scale3072 B1 no-gate versus B2 identity-centered "
        "answer-mode gate on all 4,867 frozen Development samples"
    )
    protocol["inputs"]["warmstart_protocol"] = {
        "path": str(SCALE_PROTOCOL.relative_to(ROOT.parent)),
        "sha256": scale_protocol_sha,
    }
    protocol["candidates"] = candidates
    protocol["delivery_gates"] = DELIVERY_GATES
    protocol["implementation_sha256"].update(
        {
            "scripts/evaluate_qwen25_vl7b_scale3072_development.py": sha256_file(
                ROOT / "scripts/evaluate_qwen25_vl7b_scale3072_development.py"
            ),
            "scripts/prepare_qwen25_vl7b_scale3072_development_protocol.py": sha256_file(
                Path(__file__).resolve()
            ),
            "scripts/finalize_qwen25_vl7b_scale3072_development.py": sha256_file(
                ROOT / "scripts/finalize_qwen25_vl7b_scale3072_development.py"
            ),
            "tests/test_qwen25_vl7b_scale3072_development.py": sha256_file(
                ROOT / "tests/test_qwen25_vl7b_scale3072_development.py"
            ),
        }
    )
    protocol["execution"]["outputs"] = {
        "b1_warm_moe": (
            "AgriMoE/outputs/qwen25_vl7b_scale3072_development_b1_20260920_v1"
        ),
        "b2_warm_moe_gate": (
            "AgriMoE/outputs/qwen25_vl7b_scale3072_development_b2_20260920_v1"
        ),
    }
    protocol["execution"]["final_report"] = (
        "AgriMoE/outputs/"
        "qwen25_vl7b_scale3072_development_comparison_20260920_v1/report.json"
    )
    protocol["decision_rule"] = (
        "An arm is delivery-eligible only if every runner, absolute performance, "
        "visual-dependence, routing, stability and resource gate passes. Select the "
        "eligible arm with larger macro dataset-task score; exact ties prefer B1. "
        "If neither arm is eligible, return to Train-only tuning."
    )
    if OUTPUT_PROTOCOL.exists():
        raise FileExistsError(f"refusing to overwrite protocol: {OUTPUT_PROTOCOL}")
    atomic_write_json(OUTPUT_PROTOCOL, protocol)
    print(
        json.dumps(
            {
                "status": "QWEN25_VL7B_SCALE3072_DEVELOPMENT_PREREGISTERED",
                "path": str(OUTPUT_PROTOCOL),
                "sha256": sha256_file(OUTPUT_PROTOCOL),
                "arms": list(ARM_OUTPUTS),
                "development_rows_per_arm": 4_867,
                "test_forwards": 0,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
