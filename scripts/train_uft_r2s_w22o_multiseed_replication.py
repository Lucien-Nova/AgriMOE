#!/usr/bin/env python3
"""Replicate only the frozen W22O residual recipe on authorized new seeds."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts import train_uft_r2s_w22m_decoder_visual_residual as w22m
from scripts import train_uft_r2s_w22o_multiplicative_visual_residual as w22o
from scripts.smoke_uft_r2s_w18d_unified_migration import resolve_workspace_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def initialize_frozen_parent(
    protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build the frozen seed-91 parent without reusing that seed for the new adapter."""

    model_seed = int(protocol["training"]["model_seed"])
    replication_seed = int(protocol["training"]["seed"])
    if model_seed == replication_seed:
        raise ValueError("W22O replication requires distinct model and adapter seeds")
    parent_protocol = {
        **protocol,
        "training": {**protocol["training"], "seed": model_seed},
    }
    bridge, audit = w22m.initialize_parent(parent_protocol, device)

    # Reset every RNG after parent construction so only the new adapter is reseeded.
    random.seed(replication_seed)
    np.random.seed(replication_seed)
    torch.manual_seed(replication_seed)
    torch.cuda.manual_seed_all(replication_seed)
    return bridge, {
        **audit,
        "seed_contract": {
            "frozen_parent_model_seed": model_seed,
            "residual_replication_seed": replication_seed,
            "end_to_end_seed_claim": False,
        },
    }


def main() -> None:
    args = parse_args()
    compatibility_args = argparse.Namespace(
        protocol=args.protocol,
        protocol_sha256=args.protocol_sha256,
        mode="formal",
        output_dir=args.output_dir,
        resume=args.resume,
    )
    protocol, artifact_audit = w22o.load_protocol(compatibility_args)
    if protocol.get("replication_scope", {}).get("end_to_end_seed_claim") is not False:
        raise ValueError("W22O replication protocol must forbid an end-to-end seed claim")
    if args.output_dir.exists() and args.resume is None:
        raise FileExistsError(f"refusing to overwrite W22O replication: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)

    cache_path = resolve_workspace_path(protocol["runtime_inputs"]["expanded_cache"]["path"])
    payload = load_private_mmap_cache(cache_path)
    categories, category_audit = source.source_categories(
        payload,
        resolve_workspace_path(protocol["runtime_inputs"]["plant_train_parquet"]["path"]),
    )
    device = torch.device("cuda")
    bridge, model_audit = initialize_frozen_parent(protocol, device)
    wrappers = w22o.install_decoder_residuals(bridge, protocol, device)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    train_report, checkpoint_path = w22m.train(
        protocol,
        payload,
        categories,
        bridge,
        wrappers,
        vocabulary,
        device,
        args.output_dir,
        "formal",
        args.resume,
    )
    validation = w22m.evaluate(
        protocol,
        payload,
        categories,
        bridge,
        wrappers,
        vocabulary,
        device,
        "formal",
    )

    checkpoint_audit = {
        "path": str(checkpoint_path.resolve()),
        "sha256": sha256_file(checkpoint_path),
    }
    selected = None
    if validation["passed"]:
        selected_path = args.output_dir / "checkpoint_selected_train_only.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        atomic_torch_save(selected_path, checkpoint)
        selected = {
            "path": str(selected_path.resolve()),
            "sha256": sha256_file(selected_path),
            "source_checkpoint": checkpoint_audit,
        }
    status = (
        "W22O_MULTISEED_REPLICATION_INTERNAL_PASSED"
        if validation["passed"]
        else "W22O_MULTISEED_REPLICATION_INTERNAL_FAILED"
    )
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "category_audit": category_audit,
        "model_audit": model_audit,
        "architecture_audit": {
            "wrapped_decoder_indices": list(bridge.moe_controller.layer_indices),
            "wrapped_layer_count": len(wrappers),
            "trainable_module": "MultiplicativeDecoderVisualResidual",
            "initialized_from": "frozen W22G seed-20260891 checkpoint",
        },
        "train_report": train_report,
        "checkpoint": checkpoint_audit,
        "validation": validation,
        "selected_checkpoint": selected,
        "policy_audit": {
            "safe_train_source_only": True,
            "sixth_identity_forwards": 0,
            "old_confirmation_forwards": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
            "candidate_or_threshold_reselection": False,
            "end_to_end_seed_claim": False,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": status, "gates": validation["gate_values"]}, indent=2))


if __name__ == "__main__":
    main()
