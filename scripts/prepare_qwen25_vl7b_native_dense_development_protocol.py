#!/usr/bin/env python3
"""Freeze the equal-exposure native-VLM versus Dense-Bridge Development protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

CODE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = CODE_ROOT.parent
DEFAULT_MANIFEST_DIR = CODE_ROOT / "outputs/qwen25_vl7b_development_manifest_20260920_v1"
DEFAULT_PILOT_PROTOCOL = (
    WORKSPACE_ROOT / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB最小训练预注册协议_v1_1.json"
)
DEFAULT_REFERENCE_PROTOCOL = (
    WORKSPACE_ROOT / "实验方案/AgriMoE_Qwen2.5-VL-7B_完整Development预注册协议_v1.json"
)
DEFAULT_OUTPUT = (
    WORKSPACE_ROOT
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_原生VLM与DenseBridge完整Development预注册协议_v1.json"
)
EXPECTED_PILOT_STATUS = "QWEN25_VL7B_RGB_MINIMUM_TRAINING_PREREGISTERED"
EXPECTED_REFERENCE_STATUS = "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_PREREGISTERED"
STATUS = "QWEN25_VL7B_NATIVE_DENSE_DEVELOPMENT_PREREGISTERED"
ARMS = ("a0_native", "a1_dense_bridge")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--pilot-protocol", type=Path, default=DEFAULT_PILOT_PROTOCOL)
    parser.add_argument("--reference-protocol", type=Path, default=DEFAULT_REFERENCE_PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def workspace_relative(path: Path) -> str:
    return str(path.expanduser().resolve().relative_to(WORKSPACE_ROOT.resolve()))


def artifact(path: Path) -> dict[str, str]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {"path": workspace_relative(resolved), "sha256": sha256_file(resolved)}


def validate_training_result(
    result: dict[str, Any],
    *,
    arm: str,
    pilot_protocol_sha256: str,
    checkpoint_sha256: str,
) -> None:
    invariants = result.get("invariants", {})
    training = result.get("training", {})
    if (
        result.get("status") != "QWEN25_VL7B_RGB_PILOT_COMPLETED"
        or result.get("scope")
        != "Train-only architecture screen; no Development/Test model selection"
        or result.get("protocol_sha256") != pilot_protocol_sha256
        or result.get("mode") != "pilot"
        or result.get("arm") != arm
        or int(training.get("train_exposures", -1)) != 768
        or int(training.get("optimizer_updates", -1)) != 96
        or result.get("checkpoint", {}).get("sha256") != checkpoint_sha256
        or invariants.get("frozen_parameters_unchanged") is not True
        or invariants.get("required_gradients_present") is not True
        or int(invariants.get("native_dense_ffn_replacements", -1)) != 0
        or int(invariants.get("development_forwards", -1)) != 0
        or int(invariants.get("test_forwards", -1)) != 0
    ):
        raise ValueError(f"{arm} is not a complete equal-exposure Train-only result")


def main() -> None:
    args = parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite Development protocol: {output}")

    manifest_dir = args.manifest_dir.expanduser().resolve()
    manifest_path = manifest_dir / "manifest.jsonl"
    audit_path = manifest_dir / "audit.json"
    audit = json.loads(audit_path.read_text())
    if (
        audit.get("status") != "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_MANIFEST_FROZEN"
        or not all(audit.get("checks", {}).values())
        or audit.get("policy_audit", {}).get("model_forwards") != 0
        or audit.get("policy_audit", {}).get("test_forwards") != 0
        or sha256_file(manifest_path) != audit.get("manifest", {}).get("sha256")
        or int(audit.get("manifest", {}).get("record_count", -1)) != 4_867
    ):
        raise ValueError("Development manifest is not frozen and passing")

    pilot_protocol_path = args.pilot_protocol.expanduser().resolve()
    pilot_protocol_sha256 = sha256_file(pilot_protocol_path)
    pilot_protocol = json.loads(pilot_protocol_path.read_text())
    if pilot_protocol.get("status") != EXPECTED_PILOT_STATUS:
        raise ValueError("wrong RGB pilot protocol")
    pilot_execution = pilot_protocol.get("execution", {}).get("pilot", {})
    if (
        int(pilot_execution.get("train_exposures", -1)) != 768
        or int(pilot_execution.get("optimizer_updates", -1)) != 96
        or set(pilot_execution.get("arms", ())) < set(ARMS)
    ):
        raise ValueError("RGB pilot does not contain the registered equal-exposure arms")

    reference_path = args.reference_protocol.expanduser().resolve()
    reference = json.loads(reference_path.read_text())
    if (
        reference.get("status") != EXPECTED_REFERENCE_STATUS
        or reference.get("inputs", {}).get("manifest", {}).get("sha256")
        != audit["manifest"]["sha256"]
        or int(reference.get("data_boundary", {}).get("test_forwards", -1)) != 0
    ):
        raise ValueError("reference Development protocol is incompatible")

    candidates: dict[str, Any] = {}
    for arm in ARMS:
        output_dir = (WORKSPACE_ROOT / pilot_execution["outputs"][arm]).resolve()
        checkpoint = artifact(output_dir / "checkpoint_train_only.pt")
        training_result = artifact(output_dir / "result.json")
        result = json.loads((output_dir / "result.json").read_text())
        validate_training_result(
            result,
            arm=arm,
            pilot_protocol_sha256=pilot_protocol_sha256,
            checkpoint_sha256=checkpoint["sha256"],
        )
        candidates[arm] = {
            "role": (
                "native Qwen2.5-VL-7B plus LoRA"
                if arm == "a0_native"
                else "same-budget Dense Agricultural Bridge plus LoRA"
            ),
            "checkpoint": checkpoint,
            "training_result": training_result,
        }

    implementation_paths = (
        "agrimoe/models/backbones/dofa_adapter.py",
        "agrimoe/models/fusion/stage1_tokenizer.py",
        "agrimoe/models/language/qwen25_vl_agrimoe.py",
        "agrimoe/models/moe/qwen25_vl_bridge.py",
        "agrimoe/evaluation/formal_vlm.py",
        "scripts/smoke_qwen25_vl7b_agrimoe_train.py",
        "scripts/train_qwen25_vl7b_rgb_pilot.py",
        "scripts/evaluate_qwen25_vl7b_development.py",
        "scripts/prepare_qwen25_vl7b_native_dense_development_protocol.py",
        "scripts/evaluate_qwen25_vl7b_native_dense_development.py",
        "scripts/finalize_qwen25_vl7b_native_dense_development.py",
    )
    implementation = {
        relative: sha256_file(CODE_ROOT / relative) for relative in implementation_paths
    }

    protocol = {
        "format_version": 1,
        "status": STATUS,
        "scope": (
            "equal-exposure A0 native VLM versus A1 Dense Agricultural Bridge on all "
            "4,867 Development samples"
        ),
        "seed": int(reference["seed"]),
        "data_boundary": {
            "allowed_partitions": ["development"],
            "development_record_count": 4_867,
            "parameter_updates": 0,
            "test_forwards": 0,
            "test_for_model_selection": False,
        },
        "inputs": {
            "manifest": {
                "path": workspace_relative(manifest_path),
                "sha256": audit["manifest"]["sha256"],
                "ordered_identity_sha256": audit["manifest"][
                    "ordered_identity_sha256"
                ],
                "record_count": 4_867,
            },
            "manifest_audit": artifact(audit_path),
            "pilot_protocol": artifact(pilot_protocol_path),
            "reference_development_protocol": artifact(reference_path),
        },
        "candidates": candidates,
        "implementation_sha256": implementation,
        "generation": reference["generation"],
        "visual_dependence": {
            **reference["visual_dependence"],
            "a0_intervention": "black native-Qwen image",
            "a1_intervention": "zero agricultural tensor and black native-Qwen image",
        },
        "stability": reference["stability"],
        "arm_gates": {
            "maximum_empty_prediction_fraction": 0.02,
            "minimum_visual_ablation_drop": 0.002,
            "minimum_visual_prediction_change_fraction": 0.05,
        },
        "comparison_gates": {
            "minimum_dense_minus_native_macro_difference": 0.0,
            "minimum_bootstrap_ci95_lower": -0.01,
            "minimum_dataset_task_difference": -0.05,
            "bootstrap_repeats": 10_000,
            "bootstrap_seed": int(reference["seed"]) + 1_337,
        },
        "execution": {
            "seed": int(reference["execution"]["seed"]),
            "rgb_batch_size": 1,
            "spectral_batch_size": 1,
            "outputs": {
                "a0_native": (
                    "AgriMoE/outputs/"
                    "qwen25_vl7b_native_dense_development_a0_20260920_v1"
                ),
                "a1_dense_bridge": (
                    "AgriMoE/outputs/"
                    "qwen25_vl7b_native_dense_development_a1_20260920_v1"
                ),
            },
            "final_report": (
                "AgriMoE/outputs/"
                "qwen25_vl7b_native_dense_development_comparison_20260920_v1/report.json"
            ),
            "resume_policy": "append-only identity-checked JSONL",
        },
        "decision_rule": (
            "This is a causal diagnostic, not a final checkpoint selection. A1 supports the "
            "agricultural branch only if both arms pass their gates and A1 passes every paired "
            "comparison gate. Test remains sealed."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, protocol)
    print(
        json.dumps(
            {
                "status": STATUS,
                "path": str(output),
                "sha256": sha256_file(output),
                "sample_count": 4_867,
                "arms": list(ARMS),
                "parameter_updates": 0,
                "test_forwards": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
