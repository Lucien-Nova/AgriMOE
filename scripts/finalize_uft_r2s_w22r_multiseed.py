#!/usr/bin/env python3
"""Apply the frozen W22R transform to one authorized W22O replication seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from scripts import evaluate_uft_r2s_w22r_task_selective_gain as w22r
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts import train_uft_r2s_w22m_decoder_visual_residual as w22m
from scripts import train_uft_r2s_w22o_multiplicative_visual_residual as w22o
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_uft_r2s_strong_baseline_seed import potential_state


EXPECTED_STATUS = "W22R_MULTISEED_FINALIZATION_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the frozen master, seed training artifacts, and implementation hashes."""

    protocol_audit = verify_file(args.protocol.resolve(), args.protocol_sha256, "protocol")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22R multi-seed finalization")
    expected_output = resolve_workspace_path(protocol["execution"]["output_dir"])
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W22R multi-seed output differs from preregistration")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W22R multi-seed output: {args.output_dir}")

    parents = {}
    payloads = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        if path.suffix == ".json":
            payload = json.loads(path.read_text())
            payloads[name] = payload
            allowed = specification.get("allowed_statuses")
            required = specification.get("required_status")
            if required is not None and payload.get("status") != required:
                raise ValueError(f"W22R finalization parent status differs: {name}")
            if allowed is not None and payload.get("status") not in allowed:
                raise ValueError(f"W22R finalization parent status is not allowed: {name}")
    implementation = {
        relative: verify_file(CODE_ROOT / relative, expected, relative)
        for relative, expected in protocol["implementation_sha256"].items()
    }
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "implementation": implementation,
        "payloads": payloads,
    }


def main() -> None:
    args = parse_args()
    protocol, audit = load_protocol(args)
    training_protocol = audit.pop("payloads")["training_protocol"]
    seed = int(protocol["execution"]["residual_seed"])
    model_seed = int(protocol["execution"]["model_seed"])
    if int(training_protocol["training"]["seed"]) != seed:
        raise ValueError("W22R residual seed differs from its frozen training protocol")
    if int(training_protocol["training"]["model_seed"]) != model_seed:
        raise ValueError("W22R model seed differs from its frozen training protocol")

    # Rebuild the exact seed-91 parent while retaining the seed-specific adapter state.
    parent_protocol = {
        **training_protocol,
        "training": {**training_protocol["training"], "seed": model_seed},
    }
    device = torch.device("cuda")
    bridge, model_audit = w22m.initialize_parent(parent_protocol, device)
    wrappers = w22o.install_decoder_residuals(bridge, training_protocol, device)
    checkpoint_path = resolve_workspace_path(protocol["parents"]["training_checkpoint"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if int(checkpoint["seed"]) != seed:
        raise ValueError("W22R source checkpoint seed differs")
    w22m.load_adapter_state(wrappers, checkpoint["adapter_state"])
    bridge.requires_grad_(False).eval()
    # In-place transform/restore increments PyTorch version counters by design.
    # Compare tensor values and storage identities instead of those counters.
    storage_before = {
        name: parameter.data_ptr() for name, parameter in bridge.named_parameters()
    }
    parent_before = {
        name: tensor.clone() for name, tensor in potential_state(bridge).items()
    }
    adapter_before = {
        name: tensor.clone() for name, tensor in w22m.adapter_state(wrappers).items()
    }

    cache_path = resolve_workspace_path(training_protocol["runtime_inputs"]["expanded_cache"]["path"])
    payload = load_private_mmap_cache(cache_path)
    categories, category_audit = source.source_categories(
        payload,
        resolve_workspace_path(training_protocol["runtime_inputs"]["plant_train_parquet"]["path"]),
    )
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(training_protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    evaluation_protocol = {
        **training_protocol,
        "task_selective_transform": protocol["task_selective_transform"],
        "internal_selection": protocol["internal_selection"],
    }
    with w22r.task_selective_gain(wrappers, evaluation_protocol):
        validation = w22m.evaluate(
            evaluation_protocol,
            payload,
            categories,
            bridge,
            wrappers,
            vocabulary,
            device,
            "formal",
        )
    storage_after = {
        name: parameter.data_ptr() for name, parameter in bridge.named_parameters()
    }
    parent_after = potential_state(bridge)
    adapter_after = w22m.adapter_state(wrappers)
    storage_unchanged = storage_before == storage_after
    parent_values_exact = set(parent_before) == set(parent_after) and all(
        torch.equal(parent_before[name], parent_after[name]) for name in parent_before
    )
    adapter_values_exact = set(adapter_before) == set(adapter_after) and all(
        torch.equal(adapter_before[name], adapter_after[name]) for name in adapter_before
    )
    if not (storage_unchanged and parent_values_exact and adapter_values_exact):
        raise RuntimeError("W22R finalization did not restore the source model exactly")

    transformed, tensor_counts = w22r.transform_checkpoint(checkpoint, evaluation_protocol)
    args.output_dir.mkdir(parents=True)
    selected_path = args.output_dir / "checkpoint_frozen_recipe.pt"
    atomic_torch_save(selected_path, transformed)
    status = (
        "W22R_MULTISEED_REPLICATION_INTERNAL_PASSED"
        if validation["passed"]
        else "W22R_MULTISEED_REPLICATION_INTERNAL_FAILED"
    )
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "seed": seed,
        "model_seed": model_seed,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": audit,
        "model_audit": model_audit,
        "category_audit": category_audit,
        "validation": validation,
        "checkpoint": {
            "path": str(selected_path.resolve()),
            "sha256": sha256_file(selected_path),
            "source_checkpoint_sha256": sha256_file(checkpoint_path),
            **tensor_counts,
        },
        "engineering_checks": {
            "parameter_storage_unchanged": storage_unchanged,
            "parent_potential_values_restored_exactly": parent_values_exact,
            "adapter_values_restored_exactly": adapter_values_exact,
            "fixed_transform_applied_without_selection": True,
            "all_values_finite": bool(validation["checks"]["all_values_finite"]),
        },
        "policy_audit": {
            "optimizer_steps": 0,
            "gradient_updates": 0,
            "sixth_identity_forwards": 0,
            "old_confirmation_forwards": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
            "candidate_or_threshold_reselection": False,
            "end_to_end_seed_claim": False,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": status, "seed": seed, "gates": validation["gate_values"]}, indent=2))


if __name__ == "__main__":
    main()
