#!/usr/bin/env python3
"""Preregister the single-variable B1 answer-mode repair Train-only run."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_DenseWarmStart预注册协议_v1.json"
)
OUTPUT_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_AnswerModeRepair预注册协议_v1.json"
)
MANIFEST_DIR = ROOT / "outputs/qwen25_vl7b_rgb_answer_mode_repair_manifest_20260920_v1"
BASE_PROTOCOL_SHA256 = "e3e05c2137ccac24c066deab389ec9a8739ed6734b462fb76c0f5d2c748880d0"
FAILURE_REPORT = ROOT / "outputs/qwen25_vl7b_development_comparison_20260920_v1/report.json"


def main() -> None:
    if sha256_file(BASE_PROTOCOL) != BASE_PROTOCOL_SHA256:
        raise ValueError("base warm-start protocol identity differs")
    manifest_path = MANIFEST_DIR / "manifest.pt"
    report_path = MANIFEST_DIR / "report.json"
    if not manifest_path.is_file() or not report_path.is_file():
        raise FileNotFoundError("answer-mode repair manifest has not been materialized")
    report = json.loads(report_path.read_text())
    if (
        report.get("status")
        != "QWEN25_VL7B_RGB_ANSWER_MODE_REPAIR_MANIFEST_FROZEN"
        or not all(report.get("checks", {}).values())
        or report.get("manifest", {}).get("sha256") != sha256_file(manifest_path)
    ):
        raise ValueError("answer-mode repair manifest audit is not passing")
    if not FAILURE_REPORT.is_file():
        raise FileNotFoundError("complete Development failure report is missing")

    protocol = copy.deepcopy(json.loads(BASE_PROTOCOL.read_text()))
    protocol.update(
        {
            "scope": (
                "Train-only single-variable repair of the B1 router answer-mode "
                "condition; no Development/Test forwards"
            ),
            "experiment_id": "qwen25-vl7b-rgb-answer-mode-repair-c1-20260920-v1",
            "registered_findings": [
                "The first complete 4,867-row Development run did not select B1.",
                (
                    "Exactly 256/768 Train rows used answer modes inconsistent with "
                    "the frozen Development contract."
                ),
                (
                    "The mismatch changes B1 answer-mode-conditioned routing but does "
                    "not change images, questions, answers, tasks or sample order."
                ),
            ],
            "hypothesis": (
                "Correcting only answer_mode and answer_mode_id will remove erroneous "
                "routing supervision without changing language labels or optimization exposure."
            ),
        }
    )
    protocol["parents"] = {
        "base_warmstart_protocol": {
            "path": "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_DenseWarmStart预注册协议_v1.json",
            "sha256": BASE_PROTOCOL_SHA256,
        },
        "failed_complete_development_report": {
            "path": "AgriMoE/outputs/qwen25_vl7b_development_comparison_20260920_v1/report.json",
            "sha256": sha256_file(FAILURE_REPORT),
        },
    }
    protocol["execution"]["smoke"] = {
        "arms": [],
        "train_exposures": 0,
        "gradient_accumulation": 1,
        "optimizer_updates": 0,
        "warmup_updates": 0,
        "save_every_updates": 1,
        "outputs": {},
    }
    protocol["execution"]["screen"] = {
        "arms": ["b1_warm_moe"],
        "train_exposures": 768,
        "gradient_accumulation": 8,
        "optimizer_updates": 96,
        "warmup_updates": 10,
        "save_every_updates": 8,
        "outputs": {
            "b1_warm_moe": (
                "AgriMoE/outputs/"
                "qwen25_vl7b_rgb_answer_mode_repair_c1_20260920_v1"
            )
        },
    }
    protocol["inputs"]["train_manifest"] = {
        "path": (
            "AgriMoE/outputs/"
            "qwen25_vl7b_rgb_answer_mode_repair_manifest_20260920_v1/manifest.pt"
        ),
        "sha256": sha256_file(manifest_path),
        "ordered_identity_sha256": report["ordered_identity_sha256"],
        "identity_without_answer_mode_sha256": report[
            "identity_without_answer_mode_sha256"
        ],
        "record_count": 768,
        "changed_record_count": 256,
    }
    protocol["implementation"].update(
        {
            "AgriMoE/scripts/prepare_qwen25_vl7b_rgb_answer_mode_repair_manifest.py": sha256_file(
                ROOT / "scripts/prepare_qwen25_vl7b_rgb_answer_mode_repair_manifest.py"
            ),
            "AgriMoE/scripts/prepare_qwen25_vl7b_rgb_answer_mode_repair_protocol.py": sha256_file(
                Path(__file__).resolve()
            ),
            "AgriMoE/tests/test_qwen25_vl7b_rgb_answer_mode_repair.py": sha256_file(
                ROOT / "tests/test_qwen25_vl7b_rgb_answer_mode_repair.py"
            ),
        }
    )
    protocol["acceptance"] = {
        "manifest": report["checks"],
        "training": {
            "arm": "b1_warm_moe",
            "same_A1_dense_parent": True,
            "train_exposures": 768,
            "optimizer_updates": 96,
            "required_gradient_groups_nonzero": True,
            "frozen_parameters_unchanged": True,
            "native_dense_ffn_replacements": 0,
            "development_forwards": 0,
            "test_forwards": 0,
        },
        "progression_policy": {
            "development": (
                "Only after the Train-only run completes and all registered "
                "invariants pass; compare once on all 4,867 frozen Development rows."
            ),
            "test": "Prohibited until one unique sparse candidate is frozen.",
        },
    }
    if OUTPUT_PROTOCOL.exists():
        raise FileExistsError(f"refusing to overwrite protocol: {OUTPUT_PROTOCOL}")
    atomic_write_json(OUTPUT_PROTOCOL, protocol)
    print(
        json.dumps(
            {
                "status": "QWEN25_VL7B_RGB_ANSWER_MODE_REPAIR_PREREGISTERED",
                "path": str(OUTPUT_PROTOCOL),
                "sha256": sha256_file(OUTPUT_PROTOCOL),
                "manifest_sha256": sha256_file(manifest_path),
                "development_forwards": 0,
                "test_forwards": 0,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
