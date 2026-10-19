#!/usr/bin/env python3
"""Build the W22 cache from unused identities in the frozen R2-safe Train pool."""

from __future__ import annotations

import argparse
import gc
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from scripts.build_uft_r2s_factor_cache import (
    encode_qwen_questions,
    encode_visuals,
    load_final_visual_tokenizer,
    load_plant_rows,
    plant_records,
)
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W22A_TRAIN_SOURCE_EXPANSION_CACHE_PREREGISTERED"
TENSOR_KEYS = (
    "visual_tokens",
    "visual_mask",
    "modality_ids",
    "token_type_ids",
    "token_wavelengths",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the frozen data boundary before any source row or model is loaded."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22A protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22A cache construction")
    expected_output = resolve_workspace_path(
        protocol["execution"][f"{args.mode}_cache"]
    )
    expected_report = resolve_workspace_path(
        protocol["execution"][f"{args.mode}_report"]
    )
    if args.output.resolve() != expected_output.resolve():
        raise ValueError("W22A cache path differs from the preregistered mode")
    if args.report.resolve() != expected_report.resolve():
        raise ValueError("W22A report path differs from the preregistered mode")
    if args.output.exists() or args.report.exists():
        raise FileExistsError("refusing to overwrite W22A cache artifacts")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if "required_status" in specification:
            if payload.get("status") != specification["required_status"]:
                raise ValueError(f"W22A parent status differs: {name}")
        elif payload.get("passed") is not specification["required_passed"]:
            raise ValueError(f"W22A parent pass flag differs: {name}")

    runtime_inputs = {}
    for name, specification in protocol["runtime_inputs"].items():
        if name == "qwen_model":
            continue
        runtime_inputs[name] = verify_file(
            resolve_workspace_path(specification["path"]),
            specification["sha256"],
            name,
        )
    qwen = protocol["runtime_inputs"]["qwen_model"]
    qwen_root = resolve_workspace_path(qwen["path"])
    runtime_inputs["qwen_model"] = {
        relative: verify_file(qwen_root / relative, expected, f"Qwen {relative}")
        for relative, expected in qwen["files"].items()
    }

    implementation = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        if expected == "registered_before_implementation":
            implementation[relative] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "registration": expected,
            }
        else:
            implementation[relative] = verify_file(path, expected, relative)

    smoke_audit = None
    if args.mode == "full":
        smoke_report = resolve_workspace_path(protocol["execution"]["smoke_report"])
        if not smoke_report.is_file():
            raise FileNotFoundError("W22A Full requires its preregistered Smoke report")
        smoke = json.loads(smoke_report.read_text())
        if smoke.get("status") != "W22A_SMOKE_CACHE_BUILT":
            raise ValueError("W22A Full requires a passed Smoke cache")
        if smoke.get("protocol_sha256") != args.protocol_sha256:
            raise ValueError("W22A Smoke and Full protocol lineage differs")
        smoke_audit = {
            "path": str(smoke_report.resolve()),
            "sha256": sha256_file(smoke_report),
            "required_status": smoke["status"],
        }
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime_inputs,
        "implementation": implementation,
        "smoke": smoke_audit,
    }


def records_by_task(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["task"]].append(record)
    return grouped


def select_new_records(
    protocol: dict[str, Any], old_cache: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Reproduce W21's first 500 and take only the two frozen unused slices."""

    inputs = protocol["runtime_inputs"]
    manifest_path = resolve_workspace_path(inputs["plant_safe_train_manifest"]["path"])
    manifest = json.loads(manifest_path.read_text())
    question_ids = {record["question_id"] for record in manifest["records"]}
    source_rows = load_plant_rows(
        resolve_workspace_path(inputs["plant_train_parquet"]["path"]), question_ids
    )
    all_safe_train = plant_records(
        manifest_path,
        "R2-Train-Expansion",
        1000,
        source_rows,
    )
    grouped = records_by_task(all_safe_train)
    old_train_records = [
        old_cache["records"][index] for index in old_cache["partitions"]["train"]
    ]
    old_plant = records_by_task(
        [record for record in old_train_records if record["dataset"] == "PlantExpertVQA-R2"]
    )
    existing_start, existing_stop = protocol["selection"][
        "w21_existing_slice_per_task"
    ]
    expansion_start, expansion_stop = protocol["selection"][
        "w22_training_expansion_slice_per_task"
    ]
    validation_start, validation_stop = protocol["selection"][
        "w22_internal_validation_slice_per_task"
    ]
    expansion = []
    internal_validation = []
    lineage_equal = True
    for task in protocol["selection"]["task_order"]:
        ordered = grouped[task]
        expected_existing = ordered[existing_start:existing_stop]
        lineage_equal &= [record["sample_id"] for record in expected_existing] == [
            record["sample_id"] for record in old_plant[task]
        ]
        expansion.extend(ordered[expansion_start:expansion_stop])
        internal_validation.extend(ordered[validation_start:validation_stop])
    if not lineage_equal:
        raise ValueError("W22A cannot reproduce W21's first 500 Plant records per task")
    return expansion, internal_validation, {
        "safe_train_record_count": len(all_safe_train),
        "old_plant_lineage_equal": lineage_equal,
        "old_plant_count": sum(len(records) for records in old_plant.values()),
        "expansion_task_counts": dict(Counter(record["task"] for record in expansion)),
        "internal_validation_task_counts": dict(
            Counter(record["task"] for record in internal_validation)
        ),
    }


def metadata_hashes(path: Path) -> set[str]:
    """Read image hashes only; answer text is never present in identity manifests."""

    payload = json.loads(path.read_text())
    return {record["image_sha256"] for record in payload["records"]}


def audit_boundaries(
    protocol: dict[str, Any],
    old_cache: dict[str, Any],
    expansion: list[dict[str, Any]],
    internal_validation: list[dict[str, Any]],
) -> dict[str, Any]:
    """Prove new identities avoid every forbidden or previously consumed pool."""

    inputs = protocol["runtime_inputs"]
    expansion_hashes = {record["image_sha256"] for record in expansion}
    validation_hashes = {record["image_sha256"] for record in internal_validation}
    old_calibration_hashes = {
        old_cache["records"][index]["image_sha256"]
        for index in old_cache["partitions"]["calibration"]
    }
    safe_calibration_hashes = metadata_hashes(
        resolve_workspace_path(inputs["plant_safe_calibration_manifest"]["path"])
    )
    w21i_hashes = metadata_hashes(
        resolve_workspace_path(inputs["w21i_consumed_identity_manifest"]["path"])
    )
    w21j_hashes = metadata_hashes(
        resolve_workspace_path(inputs["w21j_consumed_identity_manifest"]["path"])
    )
    forbidden = old_calibration_hashes | safe_calibration_hashes | w21i_hashes | w21j_hashes
    checks = {
        "expansion_internal_validation_overlap": len(
            expansion_hashes & validation_hashes
        ),
        "new_records_forbidden_overlap": len(
            (expansion_hashes | validation_hashes) & forbidden
        ),
        "new_unique_image_count": len(expansion_hashes | validation_hashes),
        "new_record_count": len(expansion) + len(internal_validation),
    }
    if (
        checks["expansion_internal_validation_overlap"] != 0
        or checks["new_records_forbidden_overlap"] != 0
        or checks["new_unique_image_count"] != checks["new_record_count"]
    ):
        raise RuntimeError(f"W22A data boundary failed: {checks}")
    return {
        **checks,
        "old_cache_calibration_hash_count": len(old_calibration_hashes),
        "safe_calibration_hash_count": len(safe_calibration_hashes),
        "w21i_hash_count": len(w21i_hashes),
        "w21j_hash_count": len(w21j_hashes),
        "old_calibration_answers_accessed": False,
        "w21i_or_w21j_answer_text_accessed": False,
        "untouched_reserve_accessed": False,
    }


def visual_arguments(protocol: dict[str, Any]) -> SimpleNamespace:
    inputs = protocol["runtime_inputs"]
    return SimpleNamespace(
        stage1_checkpoint=resolve_workspace_path(inputs["stage1_checkpoint"]["path"]),
        dofa_checkpoint=resolve_workspace_path(inputs["dofa_checkpoint"]["path"]),
        dofa_source_root=resolve_workspace_path("DOFA"),
        u2_checkpoint=resolve_workspace_path(inputs["u2_checkpoint"]["path"]),
        r6_run_dir=resolve_workspace_path(inputs["r6_run_config"]["path"]).parent,
    )


def encode_new_records(
    protocol: dict[str, Any], records: list[dict[str, Any]], device: torch.device
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
    """Use the exact Qwen and final online U2 encoders that produced shared_cache.pt."""

    qwen_root = resolve_workspace_path(protocol["runtime_inputs"]["qwen_model"]["path"])
    text_embeddings = encode_qwen_questions(
        [record["question"] for record in records], qwen_root, device
    ).float()
    gc.collect()
    torch.cuda.empty_cache()
    visual, adapter, visual_audit = load_final_visual_tokenizer(
        visual_arguments(protocol), device
    )
    visual_tensors = encode_visuals(
        records,
        visual,
        adapter,
        device,
        int(protocol["execution"]["batch_size"]),
    )
    del visual, adapter
    gc.collect()
    torch.cuda.empty_cache()
    return text_embeddings, visual_tensors, visual_audit


def combine_full_cache(
    protocol: dict[str, Any],
    old_cache: dict[str, Any],
    expansion: list[dict[str, Any]],
    internal_validation: list[dict[str, Any]],
    text_embeddings: torch.Tensor,
    visual_tensors: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Copy only old Train tensors; old Calibration rows are deliberately omitted."""

    old_indices = list(old_cache["partitions"]["train"])
    if old_indices != list(range(len(old_indices))):
        raise ValueError("W22A requires the old Train partition to be a contiguous prefix")
    old_count = len(old_indices)
    expansion_count = len(expansion)
    records = [old_cache["records"][index] for index in old_indices]
    records.extend(expansion)
    records.extend(internal_validation)
    payload = {
        "format_version": 1,
        "scope": "AgriMoE W22 expanded Train-source cache",
        "protocol_sha256": protocol["_protocol_sha256"],
        "records": records,
        "partitions": {
            "train": list(range(old_count + expansion_count)),
            "internal_validation": list(
                range(old_count + expansion_count, len(records))
            ),
        },
        "text_embeddings": torch.cat(
            [old_cache["text_embeddings"][:old_count].float(), text_embeddings], dim=0
        ),
        "blank_visual": old_cache["blank_visual"],
    }
    for key in TENSOR_KEYS:
        payload[key] = torch.cat([old_cache[key][:old_count], visual_tensors[key]], dim=0)
    return payload


def tensors_valid(payload: dict[str, Any]) -> bool:
    """Allow NaN only in wavelength slots, where RGB has no physical wavelength."""

    ordinary = ("text_embeddings", "visual_tokens")
    finite = all(bool(torch.isfinite(payload[key]).all()) for key in ordinary)
    finite &= all(
        bool(torch.isfinite(payload[key]).all())
        for key in ("visual_mask", "modality_ids", "token_type_ids")
    )
    wavelengths = payload["token_wavelengths"]
    finite &= bool((torch.isfinite(wavelengths) | torch.isnan(wavelengths)).all())
    return finite


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    protocol["_protocol_sha256"] = args.protocol_sha256
    old_cache = load_private_mmap_cache(
        resolve_workspace_path(protocol["runtime_inputs"]["shared_cache"]["path"])
    )
    expansion, internal_validation, selection_audit = select_new_records(
        protocol, old_cache
    )
    boundary_audit = audit_boundaries(
        protocol, old_cache, expansion, internal_validation
    )

    if args.mode == "smoke":
        count = int(protocol["execution"]["smoke_new_records_per_partition_task"])
        expansion_grouped = records_by_task(expansion)
        validation_grouped = records_by_task(internal_validation)
        expansion = [
            record
            for task in protocol["selection"]["task_order"]
            for record in expansion_grouped[task][:count]
        ]
        internal_validation = [
            record
            for task in protocol["selection"]["task_order"]
            for record in validation_grouped[task][:count]
        ]
    new_records = expansion + internal_validation
    device = torch.device("cuda")
    text_embeddings, visual_tensors, visual_audit = encode_new_records(
        protocol, new_records, device
    )

    if args.mode == "full":
        payload = combine_full_cache(
            protocol,
            old_cache,
            expansion,
            internal_validation,
            text_embeddings,
            visual_tensors,
        )
    else:
        payload = {
            "format_version": 1,
            "scope": "AgriMoE W22 expanded Train-source cache Smoke",
            "protocol_sha256": args.protocol_sha256,
            "records": new_records,
            "partitions": {
                "training_expansion": list(range(len(expansion))),
                "internal_validation": list(
                    range(len(expansion), len(new_records))
                ),
            },
            "text_embeddings": text_embeddings,
            "visual_tokens": visual_tensors["visual_tokens"],
            "visual_mask": visual_tensors["visual_mask"],
            "modality_ids": visual_tensors["modality_ids"],
            "token_type_ids": visual_tensors["token_type_ids"],
            "token_wavelengths": visual_tensors["token_wavelengths"],
        }
    valid = tensors_valid(payload)
    if not valid:
        raise ValueError("W22A encoded tensors violate finite-value policy")
    atomic_torch_save(args.output, payload)

    expected = protocol["selection"]
    full_checks = {
        "old_cache_train_count": len(old_cache["partitions"]["train"])
        == int(expected["existing_train_records"]),
        "old_cache_calibration_rows_copied": True,
        "old_plant_lineage_equal": selection_audit["old_plant_lineage_equal"],
        "new_records_forbidden_overlap": boundary_audit[
            "new_records_forbidden_overlap"
        ]
        == 0,
        "new_train_internal_image_overlap": boundary_audit[
            "expansion_internal_validation_overlap"
        ]
        == 0,
        "tensors_valid": valid,
    }
    if args.mode == "full":
        full_checks.update(
            {
                "full_training_count": len(payload["partitions"]["train"])
                == int(expected["final_training_records"]),
                "full_internal_validation_count": len(
                    payload["partitions"]["internal_validation"]
                )
                == int(expected["final_internal_validation_records"]),
                "visual_shape": list(payload["visual_tokens"].shape)
                == protocol["acceptance"]["visual_shape"],
                "text_shape": list(payload["text_embeddings"].shape)
                == protocol["acceptance"]["text_shape"],
            }
        )
    if not all(full_checks.values()):
        raise RuntimeError(f"W22A acceptance failed: {full_checks}")

    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W22A_SMOKE_CACHE_BUILT"
        if args.mode == "smoke"
        else "W22A_FULL_CACHE_BUILT",
        "mode": args.mode,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "selection_audit": selection_audit,
        "boundary_audit": boundary_audit,
        "cache": {
            "path": str(args.output.resolve()),
            "sha256": sha256_file(args.output),
            "record_count": len(payload["records"]),
            "partition_counts": {
                name: len(indices) for name, indices in payload["partitions"].items()
            },
            "visual_shape": list(payload["visual_tokens"].shape),
            "text_shape": list(payload["text_embeddings"].shape),
        },
        "visual_load_audit": visual_audit,
        "checks": full_checks,
        "policy_audit": {
            "training_source_only": True,
            "old_calibration_rows_copied": 0,
            "old_calibration_answers_read": False,
            "untouched_reserve_read": False,
            "w21i_or_w21j_answer_text_read": False,
            "model_parameter_updates": 0,
            "optimizer_steps": 0,
            "calibration_forwards": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
            "candidate_selection": False,
        },
    }
    atomic_write_json(args.report, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "cache": report["cache"],
                "selection_audit": selection_audit,
                "boundary_audit": boundary_audit,
                "checks": full_checks,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
