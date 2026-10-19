#!/usr/bin/env python3
"""Train a strictly visual-gated decoder residual from the frozen W22G parent."""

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
from agrimoe.models.language.decoder_multiplicative_visual_residual import (
    MultiplicativeDecoderVisualResidual,
)
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts import train_uft_r2s_w22m_decoder_visual_residual as w22m
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W22O_MULTIPLICATIVE_DECODER_VISUAL_RESIDUAL_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reject protocol, parent, runtime, or implementation drift before model load."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22O protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22O")

    output_key = "smoke_output_dir" if args.mode == "smoke" else "formal_output_dir"
    expected_output = resolve_workspace_path(protocol["execution"][output_key])
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W22O output differs from the preregistration")
    if args.output_dir.exists() and args.resume is None:
        raise FileExistsError(f"refusing to overwrite W22O output: {args.output_dir}")
    if args.resume is not None and not args.resume.is_file():
        raise FileNotFoundError(f"W22O resume checkpoint is missing: {args.resume}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        required_status = specification.get("required_status")
        if required_status is not None:
            payload = json.loads(path.read_text())
            if payload.get("status") != required_status:
                raise ValueError(f"W22O parent status differs: {name}")

    runtime_inputs = {}
    for name, specification in protocol["runtime_inputs"].items():
        if name == "qwen_model":
            continue
        runtime_inputs[name] = verify_file(
            resolve_workspace_path(specification["path"]), specification["sha256"], name
        )
    qwen = protocol["runtime_inputs"]["qwen_model"]
    qwen_root = resolve_workspace_path(qwen["path"])
    runtime_inputs["qwen_model"] = {
        relative: verify_file(qwen_root / relative, expected, f"Qwen {relative}")
        for relative, expected in qwen["files"].items()
    }

    implementation = {
        relative: verify_file(CODE_ROOT / relative, expected, relative)
        for relative, expected in protocol["implementation_sha256"].items()
    }
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime_inputs,
        "implementation": implementation,
    }


def install_decoder_residuals(
    bridge: torch.nn.Module, protocol: dict[str, Any], device: torch.device
) -> list[MultiplicativeDecoderVisualResidual]:
    """Wrap the final decoder third without changing inherited FFN or MoE tensors."""

    architecture = protocol["architecture"]
    controller = bridge.moe_controller
    decoder_layers = w22m.language_decoder_layers(bridge)
    wrappers = []
    for decoder_index, base_ffn in zip(controller.layer_indices, controller.layers):
        if decoder_layers[decoder_index].mlp is not base_ffn:
            raise RuntimeError("W22O decoder/MoE layer identity mismatch")
        wrapper = MultiplicativeDecoderVisualResidual(
            base_ffn,
            hidden_size=int(bridge.language_model.config.hidden_size),
            visual_size=int(architecture["visual_feature_dim"]),
            rank=int(architecture["adapter_rank"]),
            num_tasks=int(architecture["task_classes"]),
        ).to(device)
        decoder_layers[decoder_index].mlp = wrapper
        wrappers.append(wrapper)

    expected = max(1, round(len(decoder_layers) / 3))
    if len(wrappers) != expected:
        raise RuntimeError("W22O did not wrap exactly the final decoder third")
    return wrappers


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    seed = int(protocol["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)

    # W22O reuses the frozen W22M data and optimization contract, but never its weights.
    cache_path = resolve_workspace_path(protocol["runtime_inputs"]["expanded_cache"]["path"])
    payload = load_private_mmap_cache(cache_path)
    categories, category_audit = source.source_categories(
        payload,
        resolve_workspace_path(protocol["runtime_inputs"]["plant_train_parquet"]["path"]),
    )
    device = torch.device("cuda")
    bridge, model_audit = w22m.initialize_parent(protocol, device)
    wrappers = install_decoder_residuals(bridge, protocol, device)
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
        args.mode,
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
        args.mode,
    )

    checkpoint_audit = {
        "path": str(checkpoint_path.resolve()),
        "sha256": sha256_file(checkpoint_path),
    }
    selected = None
    if args.mode == "formal" and validation["passed"]:
        selected_path = args.output_dir / "checkpoint_selected_train_only.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        atomic_torch_save(selected_path, checkpoint)
        selected = {
            "path": str(selected_path.resolve()),
            "sha256": sha256_file(selected_path),
            "source_checkpoint": checkpoint_audit,
        }

    status = (
        "W22O_SMOKE_PASS"
        if args.mode == "smoke" and validation["passed"]
        else "W22O_SMOKE_ENGINEERING_PASS"
        if args.mode == "smoke"
        else "W22O_INTERNAL_SELECTION_PASSED"
        if validation["passed"]
        else "W22O_INTERNAL_SELECTION_FAILED"
    )
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "mode": args.mode,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256_file(args.protocol),
        "artifact_audit": artifact_audit,
        "category_audit": category_audit,
        "model_audit": model_audit,
        "architecture_audit": {
            "wrapped_decoder_indices": list(bridge.moe_controller.layer_indices),
            "wrapped_layer_count": len(wrappers),
            "trainable_module": "MultiplicativeDecoderVisualResidual",
            "zero_without_visual_summary": True,
            "initialized_from": "W22G checkpoint; W22M adapter weights excluded",
        },
        "train_report": train_report,
        "checkpoint": checkpoint_audit,
        "validation": validation,
        "selected_checkpoint": selected,
        "policy_audit": {
            "safe_train_source_only": True,
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "new_confirmation_identity_access": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
            "single_seed_tuning_only": True,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": status, "gates": validation["gate_values"]}, indent=2))


if __name__ == "__main__":
    main()
