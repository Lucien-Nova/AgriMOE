#!/usr/bin/env python3
"""Scan frozen W22O residual gains on safe internal validation only."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts import train_uft_r2s_w22m_decoder_visual_residual as w22m
from scripts import train_uft_r2s_w22o_multiplicative_visual_residual as w22o
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W22P_MULTIPLICATIVE_RESIDUAL_GAIN_SCAN_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify W22P and every frozen parent before any model forward."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22P protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22P")
    expected_output = resolve_workspace_path(protocol["execution"]["output_dir"])
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W22P output differs from preregistration")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W22P output: {args.output_dir}")

    parents = {}
    parent_payloads = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        if path.suffix == ".json":
            payload = json.loads(path.read_text())
            parent_payloads[name] = payload
            required_status = specification.get("required_status")
            if required_status is not None and payload.get("status") != required_status:
                raise ValueError(f"W22P parent status differs: {name}")

    implementation = {
        relative: verify_file(CODE_ROOT / relative, expected, relative)
        for relative, expected in protocol["implementation_sha256"].items()
    }
    return protocol, parent_payloads, {
        "protocol": protocol_audit,
        "parents": parents,
        "implementation": implementation,
    }


def verify_inherited_runtime(w22o_protocol: dict[str, Any]) -> dict[str, Any]:
    """Recheck the complete W22O data and model contract against current files."""

    audit = {}
    for name, specification in w22o_protocol["runtime_inputs"].items():
        if name == "qwen_model":
            root = resolve_workspace_path(specification["path"])
            audit[name] = {
                relative: verify_file(root / relative, expected, f"Qwen {relative}")
                for relative, expected in specification["files"].items()
            }
        else:
            audit[name] = verify_file(
                resolve_workspace_path(specification["path"]),
                specification["sha256"],
                name,
            )
    return audit


@contextmanager
def residual_gain(
    wrappers: list[torch.nn.Module], factor: float
) -> Iterator[None]:
    """Apply a reversible inference-only gain to every residual output projection."""

    if factor < 0 or not np.isfinite(factor):
        raise ValueError("W22P residual gain must be finite and non-negative")
    original = [wrapper.output_projection.weight.detach().clone() for wrapper in wrappers]
    with torch.no_grad():
        for wrapper, weight in zip(wrappers, original):
            wrapper.output_projection.weight.copy_(weight * factor)
    try:
        yield
    finally:
        with torch.no_grad():
            for wrapper, weight in zip(wrappers, original):
                wrapper.output_projection.weight.copy_(weight)


def maximum_factor_one_difference(
    validation: dict[str, Any], parent_result: dict[str, Any]
) -> float:
    """Prove that gain 1 reproduces the frozen W22O scientific metrics."""

    current = {
        "matched_loss": validation["overall"]["mean_matched_loss"],
        **validation["gate_values"],
    }
    parent_validation = parent_result["validation"]
    expected = {
        "matched_loss": parent_validation["overall"]["mean_matched_loss"],
        **parent_validation["gate_values"],
    }
    if set(current) != set(expected):
        raise ValueError("W22P factor-one metric keys differ from W22O")
    return max(abs(float(current[key]) - float(expected[key])) for key in current)


def scaled_checkpoint(
    source_checkpoint: dict[str, Any], factor: float
) -> tuple[dict[str, Any], int]:
    """Create a deterministic selected state with the chosen gain baked into weights."""

    checkpoint = dict(source_checkpoint)
    checkpoint["adapter_state"] = {
        name: tensor.detach().clone()
        for name, tensor in source_checkpoint["adapter_state"].items()
    }
    scaled = 0
    for name, tensor in checkpoint["adapter_state"].items():
        if name.endswith("output_projection.weight"):
            checkpoint["adapter_state"][name] = tensor * factor
            scaled += 1
    if scaled == 0:
        raise RuntimeError("W22P found no residual output projections to scale")
    checkpoint["scope"] = "AgriMoE UFT-R2-S W22P selected residual-gain candidate"
    checkpoint["residual_gain_transform"] = {
        "factor": factor,
        "scaled_tensor_count": scaled,
        "gradient_updates": 0,
    }
    return checkpoint, scaled


def main() -> None:
    args = parse_args()
    protocol, parents, artifact_audit = load_protocol(args)
    w22o_protocol = parents["w22o_protocol"]
    inherited_runtime_audit = verify_inherited_runtime(w22o_protocol)

    device = torch.device("cuda")
    bridge, model_audit = w22m.initialize_parent(w22o_protocol, device)
    wrappers = w22o.install_decoder_residuals(bridge, w22o_protocol, device)
    checkpoint_path = resolve_workspace_path(protocol["parents"]["w22o_checkpoint"]["path"])
    source_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    w22m.load_adapter_state(wrappers, source_checkpoint["adapter_state"])
    bridge.requires_grad_(False).eval()
    original_adapter = w22m.adapter_state(wrappers)

    cache_path = resolve_workspace_path(w22o_protocol["runtime_inputs"]["expanded_cache"]["path"])
    payload = load_private_mmap_cache(cache_path)
    indices = list(payload["partitions"]["internal_validation"])
    if len(indices) != int(protocol["evaluation"]["records"]):
        raise ValueError("W22P internal-validation count differs")
    categories, category_audit = source.source_categories(
        payload,
        resolve_workspace_path(w22o_protocol["runtime_inputs"]["plant_train_parquet"]["path"]),
    )
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(w22o_protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )

    validations = {}
    for factor in protocol["gain_scan"]["factors"]:
        key = f"gain_{float(factor):g}"
        with residual_gain(wrappers, float(factor)):
            validations[key] = w22m.evaluate(
                protocol,
                payload,
                categories,
                bridge,
                wrappers,
                vocabulary,
                device,
                "formal",
            )
        print(
            f"W22P {key} detailed_wrong="
            f"{validations[key]['gate_values']['detailed_verification_wrong_image']:.6f} "
            f"matched={validations[key]['overall']['mean_matched_loss']:.6f}",
            flush=True,
        )

    restored = w22m.adapter_state(wrappers)
    adapter_restored_exactly = all(
        torch.equal(original_adapter[name], restored[name]) for name in original_adapter
    )
    if not adapter_restored_exactly:
        raise RuntimeError("W22P failed to restore the frozen W22O adapter")

    factor_one = validations["gain_1"]
    factor_one_difference = maximum_factor_one_difference(
        factor_one, parents["w22o_result"]
    )
    if factor_one_difference > float(protocol["gain_scan"]["reproduction_tolerance"]):
        raise RuntimeError("W22P failed to reproduce W22O at gain 1")

    selectable = [float(value) for value in protocol["gain_scan"]["selectable_factors"]]
    passing = [
        factor for factor in selectable if validations[f"gain_{factor:g}"]["passed"]
    ]
    selected_factor = min(passing) if passing else None
    selected_checkpoint = None
    args.output_dir.mkdir(parents=True)
    if selected_factor is not None:
        transformed, scaled_count = scaled_checkpoint(source_checkpoint, selected_factor)
        selected_path = args.output_dir / "checkpoint_selected_train_only.pt"
        atomic_torch_save(selected_path, transformed)
        selected_checkpoint = {
            "path": str(selected_path.resolve()),
            "sha256": sha256_file(selected_path),
            "residual_gain": selected_factor,
            "scaled_tensor_count": scaled_count,
            "source_checkpoint_sha256": sha256_file(checkpoint_path),
        }

    detailed_sequence = [
        validations[f"gain_{factor:g}"]["gate_values"][
            "detailed_verification_wrong_image"
        ]
        for factor in selectable
    ]
    monotonic_detailed = all(
        later >= earlier
        for earlier, later in zip(detailed_sequence, detailed_sequence[1:])
    )
    status = (
        "W22P_INTERNAL_GAIN_SELECTION_PASSED"
        if selected_factor is not None
        else "W22P_INTERNAL_GAIN_SELECTION_FAILED"
    )
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256_file(args.protocol),
        "artifact_audit": artifact_audit,
        "inherited_runtime_audit": inherited_runtime_audit,
        "model_audit": model_audit,
        "category_audit": category_audit,
        "gain_validations": validations,
        "reproduction_audit": {
            "factor_one_maximum_metric_difference": factor_one_difference,
            "adapter_restored_exactly": adapter_restored_exactly,
            "source_checkpoint_sha256_after_scan": sha256_file(checkpoint_path),
        },
        "decision": {
            "selected_factor": selected_factor,
            "passing_factors": passing,
            "detailed_margin_monotonic_over_selectable_factors": monotonic_detailed,
            "next_action": (
                "Freeze the transformed checkpoint and authorize one new independent identity."
                if selected_factor is not None
                else "Do not access a new identity; audit task-centered identity-specific visual features."
            ),
        },
        "selected_checkpoint": selected_checkpoint,
        "policy_audit": {
            "safe_internal_validation_only": True,
            "optimizer_steps": 0,
            "gradient_updates": 0,
            "temporary_reversible_gain_interventions": len(validations),
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "new_confirmation_identity_access": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": status, "decision": result["decision"]}, indent=2))


if __name__ == "__main__":
    main()
