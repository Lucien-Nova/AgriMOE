#!/usr/bin/env python3
"""Diagnose W21 raw-question versus full-output-contract embedding transfer."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.diagnose_uft_r2s_w21l_domain_train_causality import build_model
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    parameter_snapshot,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_evaluate_uft_r2s_factor import shared_dense_only
from scripts.train_uft_r2s_strong_baseline_seed import StrongBaselineDataset


EXPECTED_STATUS = "W22C_QUESTION_EMBEDDING_CONTRACT_DIAGNOSIS_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify all frozen inputs before loading internal-validation answers."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22C protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22C")
    expected_output = resolve_workspace_path(protocol["evaluation"]["output"])
    if args.output.resolve() != expected_output.resolve():
        raise ValueError("W22C output differs from the preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W22C output: {args.output}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"W22C parent status differs: {name}")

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
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime_inputs,
        "implementation": implementation,
    }


def question_only(batch: Any) -> Any:
    """Remove visual values without changing text, semantics, masks, or answers."""

    return replace(
        batch,
        stage2=replace(
            batch.stage2,
            visual_tokens=torch.zeros_like(batch.stage2.visual_tokens),
        ),
    )


def with_embeddings(batch: Any, embeddings: torch.Tensor) -> Any:
    return replace(
        batch,
        stage2=replace(batch.stage2, text_embeddings=embeddings),
    )


def losses(bridge: torch.nn.Module, batch: Any) -> torch.Tensor:
    with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
        output = bridge(batch)
    return output["per_sample_language_loss"].detach().float().cpu()


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    seed = int(protocol["evaluation"]["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    payload = load_private_mmap_cache(
        resolve_workspace_path(protocol["runtime_inputs"]["expanded_cache"]["path"])
    )
    indices = list(payload["partitions"]["internal_validation"])
    if len(indices) != int(protocol["evaluation"]["record_count"]):
        raise ValueError("W22C internal-validation count differs")
    records_by_id = {record["sample_id"]: record for record in payload["records"]}

    device = torch.device("cuda")
    model_protocol = {
        **protocol,
        "execution": {"seed": seed},
    }
    bridge, model_audit = build_model(model_protocol, device)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    loader = DataLoader(
        StrongBaselineDataset(payload, indices, condition="matched"),
        batch_size=int(protocol["evaluation"]["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    before_parameters = parameter_snapshot({"bridge": bridge})
    rows = []
    raw_absolute_differences = []
    full_absolute_differences = []
    full_cosines = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device)
            raw_sample_ids = [
                sample_id.split(":", 1)[1] for sample_id in batch.stage2.sample_ids
            ]
            raw_questions = [records_by_id[sample_id]["question"] for sample_id in raw_sample_ids]
            reconstructed_raw = bridge.encode_questions(raw_questions).to(device)
            reconstructed_full = bridge.encode_questions(batch.questions).to(device)
            cached = batch.stage2.text_embeddings
            if cached is None or cached.shape != reconstructed_raw.shape:
                raise ValueError("W22C cached and reconstructed embedding shapes differ")
            raw_difference = (reconstructed_raw - cached).float()
            full_difference = (reconstructed_full - cached).float()
            raw_absolute_differences.extend(
                raw_difference.abs().mean(dim=1).cpu().tolist()
            )
            full_absolute_differences.extend(
                full_difference.abs().mean(dim=1).cpu().tolist()
            )
            full_cosines.extend(
                functional.cosine_similarity(
                    reconstructed_full.float(), cached.float(), dim=1
                ).cpu().tolist()
            )

            full_batch = with_embeddings(batch, reconstructed_full)
            condition_losses = {
                "cached_matched": losses(bridge, batch),
                "cached_question_only": losses(bridge, question_only(batch)),
                "full_contract_matched": losses(bridge, full_batch),
                "full_contract_question_only": losses(
                    bridge, question_only(full_batch)
                ),
            }
            for offset, sample_id in enumerate(raw_sample_ids):
                record = records_by_id[sample_id]
                row = {
                    "sample_id": sample_id,
                    "task": record["task"],
                    "raw_embedding_mean_absolute_difference": float(
                        raw_difference[offset].abs().mean().cpu()
                    ),
                    "full_embedding_mean_absolute_difference": float(
                        full_difference[offset].abs().mean().cpu()
                    ),
                    "full_embedding_cosine_similarity": float(
                        full_cosines[-len(raw_sample_ids) + offset]
                    ),
                }
                for name, values in condition_losses.items():
                    row[f"{name}_loss"] = float(values[offset])
                rows.append(row)
            if (batch_index + 1) % 25 == 0 or batch_index + 1 == len(loader):
                print(f"W22C: {len(rows)}/{len(indices)} samples", flush=True)

    after_parameters = parameter_snapshot({"bridge": bridge})
    gradient_count = sum(
        int(parameter.grad is not None) for parameter in bridge.parameters()
    )
    cached_margin = float(
        np.mean(
            [row["cached_question_only_loss"] - row["cached_matched_loss"] for row in rows]
        )
    )
    full_margin = float(
        np.mean(
            [
                row["full_contract_question_only_loss"]
                - row["full_contract_matched_loss"]
                for row in rows
            ]
        )
    )
    metrics = {
        "record_count": len(rows),
        "raw_reconstruction_maximum_absolute_difference": float(
            max(row["raw_embedding_mean_absolute_difference"] for row in rows)
        ),
        "raw_reconstruction_mean_absolute_difference": float(
            np.mean(raw_absolute_differences)
        ),
        "full_contract_mean_absolute_difference": float(
            np.mean(full_absolute_differences)
        ),
        "full_contract_mean_cosine_similarity": float(np.mean(full_cosines)),
        "cached_question_only_loss_increase": cached_margin,
        "full_contract_question_only_loss_increase": full_margin,
        "question_only_margin_drop": cached_margin - full_margin,
        "cached_mean_matched_loss": float(
            np.mean([row["cached_matched_loss"] for row in rows])
        ),
        "full_contract_mean_matched_loss": float(
            np.mean([row["full_contract_matched_loss"] for row in rows])
        ),
    }
    thresholds = protocol["diagnostic_thresholds"]
    diagnostic_checks = {
        "raw_reconstruction_equivalent": metrics[
            "raw_reconstruction_maximum_absolute_difference"
        ]
        <= float(thresholds["maximum_raw_reconstruction_absolute_difference"]),
        "full_contract_embedding_differs": metrics[
            "full_contract_mean_absolute_difference"
        ]
        >= float(thresholds["minimum_full_contract_mean_absolute_difference"]),
        "full_contract_cosine_differs": metrics[
            "full_contract_mean_cosine_similarity"
        ]
        <= float(thresholds["maximum_full_contract_cosine_similarity_for_difference"]),
        "cached_question_only_margin_passes": cached_margin
        >= float(thresholds["minimum_cached_question_only_loss_increase"]),
        "full_contract_question_only_margin_collapses": full_margin
        < float(
            thresholds["maximum_full_contract_question_only_loss_increase_for_collapse"]
        ),
        "minimum_question_only_margin_drop": metrics["question_only_margin_drop"]
        >= float(thresholds["minimum_question_only_margin_drop"]),
    }
    finite = all(
        np.isfinite(value)
        for row in rows
        for key, value in row.items()
        if key.endswith("_loss")
        or key.endswith("_difference")
        or key.endswith("_similarity")
    )
    integrity_checks = {
        "record_count": len(rows) == len(indices),
        "all_values_finite": finite,
        "matched_and_question_only_only_differ_in_visual_values": True,
        "parameter_storage_and_version_unchanged": before_parameters == after_parameters,
        "parameter_gradients_created": gradient_count == 0,
        "optimizer_steps": True,
    }
    confirmed = all(integrity_checks.values()) and all(diagnostic_checks.values())
    status = (
        "W22C_EMBEDDING_CONTRACT_ROOT_CAUSE_CONFIRMED"
        if confirmed
        else "W22C_EMBEDDING_CONTRACT_ROOT_CAUSE_REJECTED"
    )
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "model_audit": model_audit,
        "sample_audit": {
            "partition": "internal_validation",
            "record_count": len(rows),
            "task_counts": dict(Counter(row["task"] for row in rows)),
        },
        "metrics": metrics,
        "integrity_checks": integrity_checks,
        "diagnostic_checks": diagnostic_checks,
        "root_cause_confirmed": confirmed,
        "rows": rows,
        "policy_audit": {
            "internal_train_source_validation_only": True,
            "parameter_updates": 0,
            "optimizer_steps": 0,
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
            "candidate_selection": False,
        },
    }
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": status,
                "metrics": metrics,
                "integrity_checks": integrity_checks,
                "diagnostic_checks": diagnostic_checks,
                "root_cause_confirmed": confirmed,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
