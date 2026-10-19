#!/usr/bin/env python3
"""Preregister complete Development for the finished RGB-80k candidate."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE_PROTOCOL = (
    ROOT.parent / "实验方案/AgriMoE_Qwen2.5-VL-7B_完整Development预注册协议_v1.json"
)
TRAIN_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_PlantExpert80K预注册协议_v1.json"
)
OUTPUT_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_PlantExpert80K完整Development预注册协议_v1.json"
)
BASE_PROTOCOL_SHA256 = "cafcc7fdd8b29fa836966ebc378327ce525d781d07bb664e0c124efbb41248cf"
TRAIN_PROTOCOL_STATUS = "QWEN25_VL7B_RGB_PLANTEXPERT80K_PREREGISTERED"
TRAIN_RESULT_STATUS = "QWEN25_VL7B_RGB_DENSE_WARMSTART_SCREEN_COMPLETED"
DELIVERY_GATES = {
    "minimum_macro_dataset_task": 0.4988301297,
    "minimum_generation_token_f1": 0.5074497250,
    "minimum_short_task_correct": 0.4039473684,
}


def validate_training_result(
    result: dict[str, Any],
    *,
    arm: str,
    protocol_sha256: str,
    checkpoint_sha256: str,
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
        result.get("status") != TRAIN_RESULT_STATUS
        or result.get("protocol_sha256") != protocol_sha256
        or result.get("arm") != arm
        or int(result.get("training", {}).get("train_exposures", -1)) != 80_000
        or int(result.get("training", {}).get("optimizer_updates", -1)) != 10_000
        or any(invariants.get(key) is not True for key in required_true)
        or any(
            not isinstance(invariants.get(key), int)
            or isinstance(invariants.get(key), bool)
            or invariants[key] != 0
            for key in required_zero
        )
        or result.get("checkpoint", {}).get("sha256") != checkpoint_sha256
    ):
        raise ValueError("RGB-80k candidate is not a complete passing Train-only result")


def main() -> None:
    if sha256_file(BASE_PROTOCOL) != BASE_PROTOCOL_SHA256:
        raise ValueError("base Development protocol identity differs")
    if not TRAIN_PROTOCOL.is_file():
        raise FileNotFoundError("RGB-80k Train-only protocol is missing")
    train_protocol_sha = sha256_file(TRAIN_PROTOCOL)
    train_protocol = json.loads(TRAIN_PROTOCOL.read_text())
    execution = train_protocol.get("execution", {}).get("screen", {})
    arms = execution.get("arms")
    if (
        train_protocol.get("status") != TRAIN_PROTOCOL_STATUS
        or not isinstance(arms, list)
        or len(arms) != 1
        or arms[0] not in {"b1_warm_moe", "b2_warm_moe_gate"}
        or int(execution.get("train_exposures", -1)) != 80_000
        or int(execution.get("optimizer_updates", -1)) != 10_000
        or int(train_protocol.get("data_boundary", {}).get("development_forwards", -1))
        != 0
        or int(train_protocol.get("data_boundary", {}).get("test_forwards", -1)) != 0
    ):
        raise ValueError("RGB-80k Train-only protocol contract differs")
    arm = arms[0]
    output_dir = (ROOT.parent / execution["outputs"][arm]).resolve()
    result_path = output_dir / "result.json"
    checkpoint_path = output_dir / "checkpoint_train_only.pt"
    if not result_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("RGB-80k training artifacts are incomplete")
    result = json.loads(result_path.read_text())
    checkpoint_sha = sha256_file(checkpoint_path)
    validate_training_result(
        result,
        arm=arm,
        protocol_sha256=train_protocol_sha,
        checkpoint_sha256=checkpoint_sha,
    )

    protocol = copy.deepcopy(json.loads(BASE_PROTOCOL.read_text()))
    protocol["scope"] = (
        "Frozen PlantExpertVQA-80k RGB AgriMoE candidate on all 4,867 Development "
        "samples; zero parameter updates and zero Test forwards"
    )
    protocol["inputs"]["warmstart_protocol"] = {
        "path": str(TRAIN_PROTOCOL.relative_to(ROOT.parent)),
        "sha256": train_protocol_sha,
    }
    protocol["candidates"] = {
        arm: {
            "role": "PlantExpertVQA-80k Top-2 Agricultural Bridge-MoE candidate",
            "checkpoint": {
                "path": str(checkpoint_path.relative_to(ROOT.parent)),
                "sha256": checkpoint_sha,
            },
            "training_result": {
                "path": str(result_path.relative_to(ROOT.parent)),
                "sha256": sha256_file(result_path),
            },
        }
    }
    protocol["delivery_gates"] = DELIVERY_GATES
    protocol["implementation_sha256"].update(
        {
            "scripts/evaluate_qwen25_vl7b_plantexpert80k_development.py": sha256_file(
                ROOT / "scripts/evaluate_qwen25_vl7b_plantexpert80k_development.py"
            ),
            "scripts/prepare_qwen25_vl7b_plantexpert80k_development_protocol.py": sha256_file(
                Path(__file__).resolve()
            ),
            "scripts/finalize_qwen25_vl7b_plantexpert80k_development.py": sha256_file(
                ROOT / "scripts/finalize_qwen25_vl7b_plantexpert80k_development.py"
            ),
            "tests/test_qwen25_vl7b_plantexpert80k_development.py": sha256_file(
                ROOT / "tests/test_qwen25_vl7b_plantexpert80k_development.py"
            ),
        }
    )
    protocol["execution"]["outputs"] = {
        arm: (
            "AgriMoE/outputs/"
            "qwen25_vl7b_plantexpert80k_development_20260920_v1"
        )
    }
    protocol["execution"]["final_report"] = (
        "AgriMoE/outputs/"
        "qwen25_vl7b_plantexpert80k_development_report_20260920_v1/report.json"
    )
    protocol["decision_rule"] = (
        "Freeze the unique RGB-80k candidate only if every runner, absolute "
        "performance, visual-dependence, routing-specialization, replay-stability "
        "and Development-only gate passes; otherwise return to Train-only tuning."
    )
    if OUTPUT_PROTOCOL.exists():
        raise FileExistsError(f"refusing to overwrite protocol: {OUTPUT_PROTOCOL}")
    atomic_write_json(OUTPUT_PROTOCOL, protocol)
    print(
        json.dumps(
            {
                "status": "QWEN25_VL7B_PLANTEXPERT80K_DEVELOPMENT_PREREGISTERED",
                "path": str(OUTPUT_PROTOCOL),
                "sha256": sha256_file(OUTPUT_PROTOCOL),
                "arm": arm,
                "development_rows": 4_867,
                "test_forwards": 0,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
