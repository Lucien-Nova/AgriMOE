#!/usr/bin/env python3
"""Freeze a GPU2 continuation only after the independent resident replay has passed."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts import resume_native_dense_gpu2_confirmation as target
from scripts import resume_native_dense_gpu3_confirmation as source
from scripts.prepare_w35_candidate_head_pilot import digest

ROOT = target.ROOT
REPLAY_CONFIG = (
    "configs/formal_comparisons/stage3/native_resident_gpu2_isolated_replay_20261010_v1.json"
)
REPLAY_CONFIG_SHA = "eb529bec5f45567811793fb8a3a468f4f681ac0980b676ac5efbf3a44b3b7911"
REPLAY_REPORT = "outputs/native_resident_gpu2_isolated_replay_20261010_v1/replay_report.json"
NEW_CONFIG = (
    "configs/formal_comparisons/stage3/native_dense_gpu2_resident_continuation_20261010_v1.json"
)


def replay_pass(report):
    if (
        report.get("status") != "NATIVE_RESIDENT_GPU2_ISOLATED_ENGINEERING_REPLAY_COMPLETE"
        or report.get("config_sha256") != REPLAY_CONFIG_SHA
        or report.get("gpu_uuid") != target.GPU2
        or report.get("passed") is not True
        or report.get("reference_answers_read") is not False
        or report.get("new_confirmation_cohort_consumed") is not False
        or set(report.get("results", {})) != {"native", "native_lora"}
        or any(
            r.get("n") != 5
            or r.get("exact_matches") != 5
            or r.get("frozen_weights_unchanged") is not True
            for r in report["results"].values()
        )
    ):
        raise PermissionError("Cannot register continuation without reference-free frozen5+5 PASS")


def register():
    report = target.core.read_json(ROOT / REPLAY_REPORT)
    replay_pass(report)
    replay_cfg = target.core.read_json(target.core.checked(ROOT / REPLAY_CONFIG, REPLAY_CONFIG_SHA))
    for entry in replay_cfg["implementation"]:
        target.artifact(entry)
    parent = target.core.read_json(
        target.core.checked(ROOT / target.SOURCE_CONFIG, target.SOURCE_SHA)
    )
    _, cohort, rows = source.frozen_inputs(parent)
    with source.configured_core(parent, ROOT / target.SOURCE_CONFIG, target.SOURCE_SHA):
        source_output, _, _ = target.core.validate_state(parent, rows)
        records = target.core.load_checkpoint(
            source_output / "adapted_checkpoint.json", "adapted", rows
        )
    if len(records) != 169:
        raise ValueError("Migration source changed since planned169 prefix")
    if (source_output / "prediction_seal.json").exists():
        raise PermissionError("Source already sealed; no new continuation")
    expected = {
        *target.core.INITIAL,
        "progress.json",
        "streaming_resume.json",
        "adapted_checkpoint.json",
    }
    if {p.name for p in source_output.iterdir()} != expected:
        raise ValueError("Source snapshot contains unexpected artifacts")
    config = dict(parent)
    config.update(
        {
            "status": "NATIVE_DENSE_GPU2_RESIDENT_CONTINUATION_REGISTERED",
            "gpu_uuid": target.GPU2,
            "output": "outputs/native_dense_gpu2_resident_continuation_20261010_v1",
            "source_registration": {"path": target.SOURCE_CONFIG, "sha256": target.SOURCE_SHA},
            "source_output": parent["output"],
            "source_adapted_count": 169,
            "source_files": {p.name: digest(p) for p in source_output.iterdir()},
            "engineering_replay": {"path": REPLAY_REPORT, "sha256": digest(ROOT / REPLAY_REPORT)},
            "engineering_replay_registration": {"path": REPLAY_CONFIG, "sha256": REPLAY_CONFIG_SHA},
            "loader_policy": "Same frozen BF16 weights; archived-pilot CPU-initialized resident loader validated by isolated5+5 replay; no quantization or weight offload",
            "hardware_amendment": {
                "arm_execution_segments": {
                    "native": {"gpu_uuid": target.core.original.GPU4, "range": [0, 400]},
                    "adapted": [
                        {"gpu_uuid": source.GPU3, "range": [0, 169]},
                        {"gpu_uuid": target.GPU2, "range": [169, 400]},
                    ],
                    "adapted_no_image": {"gpu_uuid": target.GPU2, "range": [0, 400]},
                    "adapted_wrong_image": {"gpu_uuid": target.GPU2, "range": [0, 400]},
                },
                "same_gpu4_only_confirmation": False,
                "same_gpu3_only_confirmation": False,
                "native_predictions_reused_without_generation": True,
                "adapted_source_prefix_reused_without_generation": 169,
                "reference_answers_opened_at_registration": False,
                "reason": "GPU3 occupied after source169 checkpoint; GPU2 chosen when exclusive; same precision/weights/prompt/decoder/scorer/gates",
            },
            "implementation": list(parent["implementation"])
            + [
                {"path": p, "sha256": digest(ROOT / p)}
                for p in [
                    "scripts/resume_native_dense_gpu2_confirmation.py",
                    "scripts/register_native_gpu2_continuation.py",
                    "scripts/replay_native_resident_gpu2_isolated.py",
                    "scripts/native_bf16_resident.py",
                    "agrimoe/models/formal_vlm/qwen.py",
                    "scripts/native_streaming_frozen_guard.py",
                    "scripts/seal_native_gpu2_isolated_replay.py",
                    "tests/test_seal_native_gpu2_isolated_replay.py",
                    "scripts/assemble_agrimoe_paper_evidence.py",
                    "tests/test_assemble_agrimoe_paper_evidence.py",
                    "tests/test_resume_native_dense_gpu2_confirmation.py",
                    "tests/test_register_native_gpu2_continuation.py",
                ]
            ],
        }
    )
    target.validate_config(config)
    path = ROOT / NEW_CONFIG
    if path.exists():
        if target.core.read_json(path) != config:
            raise ValueError("Registered continuation changed; no overwrite")
    else:
        target.core.atomic_json(path, config)
    print("GPU2_CONTINUATION_REGISTERED", path, digest(path), flush=True)
    return path, digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    path, sha = register()
    if not args.register_only:
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.resume_native_dense_gpu2_confirmation",
                "--config",
                str(path),
                "--sha256",
                sha,
            ],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.assemble_agrimoe_paper_evidence",
                "--config",
                str(path),
                "--config-sha256",
                sha,
                "--output",
                "outputs/agrimoe_paper_evidence_20261010_v1",
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
