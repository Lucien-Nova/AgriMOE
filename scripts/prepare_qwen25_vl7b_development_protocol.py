#!/usr/bin/env python3
"""Freeze the Qwen2.5-VL AgriMoE B0/B1 Development comparison protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

CODE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = CODE_ROOT.parent
DEFAULT_MANIFEST_DIR = CODE_ROOT / "outputs/qwen25_vl7b_development_manifest_20260920_v1"
DEFAULT_WARM_PROTOCOL = (
    WORKSPACE_ROOT / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_DenseWarmStart预注册协议_v1.json"
)
DEFAULT_GATE_REPORT = (
    CODE_ROOT / "outputs/qwen25_vl7b_rgb_warmstart_analysis_20260920_v1/gate_report.json"
)
DEFAULT_OUTPUT = (
    WORKSPACE_ROOT / "实验方案/AgriMoE_Qwen2.5-VL-7B_完整Development预注册协议_v1.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--warmstart-protocol", type=Path, default=DEFAULT_WARM_PROTOCOL)
    parser.add_argument("--gate-report", type=Path, default=DEFAULT_GATE_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def workspace_relative(path: Path) -> str:
    return str(path.resolve().relative_to(WORKSPACE_ROOT.resolve()))


def artifact(path: Path) -> dict[str, str]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": workspace_relative(path), "sha256": sha256_file(path)}


def stable_rank(seed: int, sample_id: str) -> str:
    return hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()


def stratified_sample_ids(
    records: list[dict[str, Any]],
    count: int,
    *,
    seed: int,
    keys: tuple[str, ...],
) -> list[str]:
    if count <= 0 or count > len(records):
        raise ValueError("stratified sample count is outside the manifest")
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        values = []
        for key in keys:
            if key == "modality":
                values.append(str(record["agricultural_asset"].get("modality", "rgb")))
            else:
                values.append(str(record[key]))
        groups[tuple(values)].append(record)
    if len(groups) > count:
        raise ValueError("sample count cannot cover every registered stratum")
    selected = []
    for group in sorted(groups):
        winner = min(
            groups[group], key=lambda row: stable_rank(seed, str(row["sample_id"]))
        )
        selected.append(str(winner["sample_id"]))
    selected_set = set(selected)
    remaining = sorted(
        (record for record in records if str(record["sample_id"]) not in selected_set),
        key=lambda row: stable_rank(seed + 1, str(row["sample_id"])),
    )
    selected.extend(str(record["sample_id"]) for record in remaining[: count - len(selected)])
    if len(selected) != count or len(selected) != len(set(selected)):
        raise RuntimeError("stratified sampler lost or duplicated identities")
    return selected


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
        or sha256_file(manifest_path) != audit["manifest"]["sha256"]
    ):
        raise ValueError("Development manifest is not frozen and passing")
    records = [json.loads(line) for line in manifest_path.read_text().splitlines() if line]
    if len(records) != 4_867:
        raise ValueError("Development protocol requires 4,867 manifest records")

    warm_protocol_path = args.warmstart_protocol.expanduser().resolve()
    warm_protocol = json.loads(warm_protocol_path.read_text())
    if warm_protocol.get("status") != "QWEN25_VL7B_RGB_DENSE_WARMSTART_SCREEN_PREREGISTERED":
        raise ValueError("wrong warm-start parent protocol")
    gate_path = args.gate_report.expanduser().resolve()
    gate = json.loads(gate_path.read_text())
    if (
        gate.get("status") != "QWEN25_VL7B_RGB_DENSE_WARMSTART_GATE_EVALUATED"
        or gate.get("gate_decisions", {}).get("b1_sparse", {}).get("development_eligible")
        is not True
        or gate.get("gate_decisions", {}).get("b2_answer_gate", {}).get(
            "development_eligible"
        )
        is not False
        or int(gate.get("development_forwards", -1)) != 0
        or int(gate.get("test_forwards", -1)) != 0
    ):
        raise ValueError("Train-only gate does not authorize B0/B1 Development")

    implementation_paths = (
        "agrimoe/models/backbones/dofa_adapter.py",
        "agrimoe/models/fusion/stage1_tokenizer.py",
        "agrimoe/models/language/qwen25_vl_agrimoe.py",
        "agrimoe/models/moe/qwen25_vl_bridge.py",
        "agrimoe/models/moe/qwen25_vl_bridge_v2.py",
        "agrimoe/evaluation/formal_vlm.py",
        "scripts/smoke_qwen25_vl7b_agrimoe_train.py",
        "scripts/train_qwen25_vl7b_rgb_pilot.py",
        "scripts/train_qwen25_vl7b_rgb_warmstart_screen.py",
        "scripts/evaluate_qwen25_vl7b_development.py",
        "scripts/finalize_qwen25_vl7b_development.py",
    )
    implementation = {
        relative: sha256_file(CODE_ROOT / relative) for relative in implementation_paths
    }
    candidate_specs = {
        "b0_dense_continue": {
            "role": "equal-exposure dense comparator",
            "checkpoint": artifact(
                CODE_ROOT
                / "outputs/qwen25_vl7b_rgb_warmstart_b0_20260920_v1/checkpoint_train_only.pt"
            ),
            "training_result": artifact(
                CODE_ROOT
                / "outputs/qwen25_vl7b_rgb_warmstart_b0_20260920_v1/result.json"
            ),
        },
        "b1_warm_moe": {
            "role": "warm-started Top-2 sparse Development candidate",
            "checkpoint": artifact(
                CODE_ROOT
                / "outputs/qwen25_vl7b_rgb_warmstart_b1_20260920_v1/checkpoint_train_only.pt"
            ),
            "training_result": artifact(
                CODE_ROOT
                / "outputs/qwen25_vl7b_rgb_warmstart_b1_20260920_v1/result.json"
            ),
        },
    }
    seed = 20260920
    visual_ids = stratified_sample_ids(
        records,
        256,
        seed=seed + 211,
        keys=("dataset", "task_category", "answer_mode", "modality"),
    )
    replay_ids = stratified_sample_ids(
        records,
        64,
        seed=seed + 419,
        keys=("dataset", "answer_mode", "modality"),
    )
    protocol = {
        "format_version": 1,
        "status": "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_PREREGISTERED",
        "scope": "B0 Dense versus B1 warm Top-2 Bridge-MoE on all 4,867 Development samples",
        "seed": seed,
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
            "warmstart_protocol": artifact(warm_protocol_path),
            "warmstart_gate_report": artifact(gate_path),
        },
        "candidates": candidate_specs,
        "implementation_sha256": implementation,
        "generation": {
            "native_chat_template": True,
            "temperature": None,
            "do_sample": False,
            "num_beams": 1,
            "use_cache": True,
            "repetition_penalty": 1.0,
            "padding_side": "left",
            "choice_decoding": "valid single-token uppercase letter, then EOS",
            "max_new_tokens_by_answer_mode": {
                "choice": 4,
                "multi_choice": 16,
                "short": 32,
                "numeric": 16,
                "numeric_range": 16,
                "bbox": 32,
                "generation": 96,
            },
        },
        "visual_dependence": {
            "intervention": "zero agricultural tensor and black native-Qwen image",
            "sample_count": len(visual_ids),
            "sample_ids": visual_ids,
        },
        "stability": {
            "intervention": "exact deterministic replay",
            "sample_count": len(replay_ids),
            "sample_ids": replay_ids,
        },
        "arm_gates": {
            "maximum_empty_prediction_fraction": 0.02,
            "minimum_visual_ablation_drop": 0.002,
            "minimum_visual_prediction_change_fraction": 0.05,
            "maximum_replay_routing_difference": 1e-6,
        },
        "selection_gates": {
            "minimum_macro_dataset_task_difference": 0.0,
            "minimum_bootstrap_ci95_lower": -0.01,
            "minimum_dataset_task_difference": -0.05,
            "minimum_top_expert_fraction": 0.08,
            "minimum_task_expert_mutual_information": 0.001,
            "maximum_peak_memory_ratio": 1.10,
            "maximum_elapsed_time_ratio": 1.25,
            "bootstrap_repeats": 10_000,
            "bootstrap_seed": seed + 997,
        },
        "execution": {
            "seed": seed,
            "rgb_batch_size": 1,
            "spectral_batch_size": 1,
            "outputs": {
                "b0_dense_continue": "AgriMoE/outputs/qwen25_vl7b_development_b0_20260920_v1",
                "b1_warm_moe": "AgriMoE/outputs/qwen25_vl7b_development_b1_20260920_v1",
            },
            "final_report": (
                "AgriMoE/outputs/"
                "qwen25_vl7b_development_comparison_20260920_v1/report.json"
            ),
            "resume_policy": "append-only identity-checked JSONL",
        },
        "decision_rule": (
            "Freeze B1 only when both arms pass every arm gate and B1 passes every paired "
            "selection gate; otherwise freeze no sparse candidate and return to Train-only tuning."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, protocol)
    print(
        json.dumps(
            {
                "status": protocol["status"],
                "path": str(output),
                "sha256": sha256_file(output),
                "manifest_sha256": audit["manifest"]["sha256"],
                "visual_dependence_samples": len(visual_ids),
                "stability_samples": len(replay_ids),
                "test_forwards": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
