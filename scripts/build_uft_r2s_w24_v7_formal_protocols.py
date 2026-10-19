#!/usr/bin/env python3
"""Materialize the five remaining v7 formal protocols from frozen registries."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ROOT = WORKSPACE_ROOT / "实验方案"
TEMPLATE = {
    "path": PROTOCOL_ROOT / "AgriMoE_UFT-R2-S_W24_v7_AgroMindPDD一次性正式评测预注册协议_v2.json",
    "sha256": "a0351a86ebfaaaca748a8dcce00aa909dd6f600ef71b968bb226b4c41a5f63a9",
}
REGISTRY = {
    "path": PROTOCOL_ROOT / "AgriMoE_UFT-R2-S_W24_v7剩余未消费正式集合冻结注册表_v1.json",
    "sha256": "5beb29de4a796c4e9ca2972500439d7ffdeb56359eda27700bda188eef520fe7",
}
OUTPUT_NAMES = {
    "plantexpertvqa": "AgriMoE_UFT-R2-S_W24_v7_PlantExpertVQA一次性正式评测预注册协议_v2.json",
    "earthvqa_val": "AgriMoE_UFT-R2-S_W24_v7_EarthVQAOfficialVal一次性正式评测预注册协议_v2.json",
    "agromind_as": "AgriMoE_UFT-R2-S_W24_v7_AgroMindAS一次性正式评测预注册协议_v2.json",
    "agromind_co": "AgriMoE_UFT-R2-S_W24_v7_AgroMindCO一次性正式评测预注册协议_v2.json",
    "agromind_oc": "AgriMoE_UFT-R2-S_W24_v7_AgroMindOC一次性正式评测预注册协议_v2.json",
}


def verified_json(specification: dict[str, Any], label: str) -> dict[str, Any]:
    path = Path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return json.loads(path.read_text())


def build_protocol(
    template: dict[str, Any],
    dataset_key: str,
    registration: dict[str, Any],
    *,
    builder_sha256: str,
) -> dict[str, Any]:
    if dataset_key not in OUTPUT_NAMES:
        raise ValueError(f"dataset is not authorized by the protocol builder: {dataset_key}")
    protocol = copy.deepcopy(template)
    protocol["scope"] = (
        "W24 v7 frozen one-time formal evaluation for unconsumed "
        f"{dataset_key} after mixed-budget preflight"
    )
    protocol["dataset_key"] = dataset_key
    protocol["dataset_role"] = copy.deepcopy(registration["role"])
    protocol["manifest"] = copy.deepcopy(registration["manifest"])
    protocol["execution"].update(
        {
            "seed": int(registration["seed"]),
            "batch_size": 4,
            "checkpoint_interval_batches": int(
                registration["checkpoint_interval_batches"]
            ),
            "output": str(registration["output"]),
            "progress": str(registration["progress"]),
            "consumption_marker": str(registration["consumption_marker"]),
            "output_overwrite": False,
        }
    )
    protocol["artifacts"]["source_template_protocol"] = {
        "path": "实验方案/AgriMoE_UFT-R2-S_W24_v7_AgroMindPDD一次性正式评测预注册协议_v2.json",
        "sha256": TEMPLATE["sha256"],
    }
    protocol["artifacts"]["protocol_builder"] = {
        "path": "AgriMoE/scripts/build_uft_r2s_w24_v7_formal_protocols.py",
        "sha256": builder_sha256,
    }
    return protocol


def main() -> None:
    template = verified_json(TEMPLATE, "PDD protocol template")
    registry = verified_json(REGISTRY, "remaining formal registry")
    if set(OUTPUT_NAMES) - set(registry["datasets"]):
        raise ValueError("remaining registry lacks an authorized dataset")
    output_paths = {
        key: PROTOCOL_ROOT / name for key, name in OUTPUT_NAMES.items()
    }
    existing = [path for path in output_paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite formal protocol: {existing[0]}")
    builder_sha = sha256_file(Path(__file__))
    reports = []
    for dataset_key, output in output_paths.items():
        protocol = build_protocol(
            template,
            dataset_key,
            registry["datasets"][dataset_key],
            builder_sha256=builder_sha,
        )
        atomic_write_json(output, protocol)
        reports.append(
            {
                "dataset_key": dataset_key,
                "path": str(output.resolve()),
                "sha256": sha256_file(output),
                "manifest_sha256": protocol["manifest"]["sha256"],
                "sample_count": protocol["manifest"]["sample_count"],
                "output": protocol["execution"]["output"],
            }
        )
    print(json.dumps({"protocol_builder_sha256": builder_sha, "protocols": reports}, indent=2))


if __name__ == "__main__":
    main()
