#!/usr/bin/env python3
"""Preregister the v2 C1 runner after preserving its loader-only failure."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
V1_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_AnswerModeRepair预注册协议_v1.json"
)
OUTPUT_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_AnswerModeRepair预注册协议_v2.json"
)
V1_PROTOCOL_SHA256 = "2e2eae756daefd879bd70720fa6e8d413adaf416fd3f1b22524add1be8c4e568"
FAILURE_LOG = ROOT / "logs/qwen25_vl7b_rgb_answer_mode_repair_c1_20260920_v1.log"


def main() -> None:
    if sha256_file(V1_PROTOCOL) != V1_PROTOCOL_SHA256:
        raise ValueError("v1 answer-mode repair protocol identity differs")
    if not FAILURE_LOG.is_file() or "RGB pilot manifest is not" not in FAILURE_LOG.read_text():
        raise ValueError("v1 loader-only failure was not preserved")
    protocol = copy.deepcopy(json.loads(V1_PROTOCOL.read_text()))
    protocol["experiment_id"] = "qwen25-vl7b-rgb-answer-mode-repair-c1-20260920-v2"
    protocol["scope"] = (
        "Train-only single-variable B1 answer-mode repair; v2 changes only the "
        "manifest loader entrypoint after a pre-forward v1 status rejection"
    )
    protocol["parents"].update(
        {
            "v1_repair_protocol": {
                "path": (
                    "实验方案/"
                    "AgriMoE_Qwen2.5-VL-7B_RGB_AnswerModeRepair预注册协议_v1.json"
                ),
                "sha256": V1_PROTOCOL_SHA256,
            },
            "v1_loader_failure_log": {
                "path": (
                    "AgriMoE/logs/"
                    "qwen25_vl7b_rgb_answer_mode_repair_c1_20260920_v1.log"
                ),
                "sha256": sha256_file(FAILURE_LOG),
                "model_forwards": 0,
                "parameter_updates": 0,
            },
        }
    )
    protocol["execution"]["screen"]["outputs"]["b1_warm_moe"] = (
        "AgriMoE/outputs/qwen25_vl7b_rgb_answer_mode_repair_c1_20260920_v2"
    )
    protocol["runtime"]["entrypoint"] = (
        "AgriMoE/scripts/train_qwen25_vl7b_rgb_answer_mode_repair.py"
    )
    protocol["implementation"].update(
        {
            "AgriMoE/scripts/train_qwen25_vl7b_rgb_answer_mode_repair.py": sha256_file(
                ROOT / "scripts/train_qwen25_vl7b_rgb_answer_mode_repair.py"
            ),
            (
                "AgriMoE/scripts/"
                "prepare_qwen25_vl7b_rgb_answer_mode_repair_protocol_v2.py"
            ): sha256_file(Path(__file__).resolve()),
            "AgriMoE/tests/test_qwen25_vl7b_rgb_answer_mode_repair_runner.py": sha256_file(
                ROOT / "tests/test_qwen25_vl7b_rgb_answer_mode_repair_runner.py"
            ),
        }
    )
    protocol["acceptance"]["v1_failure_preserved"] = {
        "status": "loader_status_rejected_before_model_forward",
        "model_forwards": 0,
        "parameter_updates": 0,
    }
    if OUTPUT_PROTOCOL.exists():
        raise FileExistsError(f"refusing to overwrite protocol: {OUTPUT_PROTOCOL}")
    atomic_write_json(OUTPUT_PROTOCOL, protocol)
    print(
        json.dumps(
            {
                "status": "QWEN25_VL7B_RGB_ANSWER_MODE_REPAIR_V2_PREREGISTERED",
                "path": str(OUTPUT_PROTOCOL),
                "sha256": sha256_file(OUTPUT_PROTOCOL),
                "manifest_sha256": protocol["inputs"]["train_manifest"]["sha256"],
                "development_forwards": 0,
                "test_forwards": 0,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
