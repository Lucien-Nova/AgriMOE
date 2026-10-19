#!/usr/bin/env python3
"""Evaluate the single W22Q-authorized task-selective residual-gain transform."""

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
from scripts import audit_uft_r2s_w22p_multiplicative_residual_gain as w22p
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts import train_uft_r2s_w22m_decoder_visual_residual as w22m
from scripts import train_uft_r2s_w22o_multiplicative_visual_residual as w22o
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W22R_TASK_SELECTIVE_RESIDUAL_GAIN_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify the single candidate and immutable W22O/Q parents before evaluation."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22R protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22R")
    expected_output = resolve_workspace_path(protocol["execution"]["output_dir"])
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W22R output differs from preregistration")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W22R output: {args.output_dir}")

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
                raise ValueError(f"W22R parent status differs: {name}")

    implementation = {
        relative: verify_file(CODE_ROOT / relative, expected, relative)
        for relative, expected in protocol["implementation_sha256"].items()
    }
    return protocol, parent_payloads, {
        "protocol": protocol_audit,
        "parents": parents,
        "implementation": implementation,
    }


def transformed_task_gate(
    weight: torch.Tensor,
    *,
    global_gain: float,
    task_gains: torch.Tensor,
) -> torch.Tensor:
    """Compensate each task gate so the requested effective gain is exact."""

    if weight.ndim != 2 or task_gains.shape != (weight.shape[0],):
        raise ValueError("W22R task-gain vector does not align with task embeddings")
    if global_gain <= 0 or (task_gains <= 0).any():
        raise ValueError("W22R gains must be strictly positive")
    probabilities = torch.sigmoid(weight.float())
    target = probabilities * task_gains[:, None].float() / float(global_gain)
    if (target <= 0).any() or (target >= 1).any():
        raise ValueError("W22R compensated task-gate probability leaves (0, 1)")
    return torch.logit(target).to(weight.dtype)


def task_gain_vector(protocol: dict[str, Any], num_tasks: int) -> torch.Tensor:
    """Build the one preregistered gain vector without inferring extra task choices."""

    transform = protocol["task_selective_transform"]
    gains = torch.full((num_tasks,), float(transform["default_task_gain"]))
    for task_id, gain in transform["task_gain_overrides"].items():
        index = int(task_id)
        if not 0 <= index < num_tasks:
            raise ValueError("W22R task-gain override is out of range")
        gains[index] = float(gain)
    return gains


@contextmanager
def task_selective_gain(
    wrappers: list[torch.nn.Module], protocol: dict[str, Any]
) -> Iterator[None]:
    """Apply and then exactly restore the deterministic task-selective transform."""

    global_gain = float(protocol["task_selective_transform"]["global_output_gain"])
    originals = [
        (
            wrapper.output_projection.weight.detach().clone(),
            wrapper.task_gate.weight.detach().clone(),
        )
        for wrapper in wrappers
    ]
    with torch.no_grad():
        for wrapper, (output_weight, task_weight) in zip(wrappers, originals):
            gains = task_gain_vector(protocol, wrapper.task_gate.num_embeddings).to(
                task_weight.device
            )
            wrapper.output_projection.weight.copy_(output_weight * global_gain)
            wrapper.task_gate.weight.copy_(
                transformed_task_gate(
                    task_weight,
                    global_gain=global_gain,
                    task_gains=gains,
                )
            )
    try:
        yield
    finally:
        with torch.no_grad():
            for wrapper, (output_weight, task_weight) in zip(wrappers, originals):
                wrapper.output_projection.weight.copy_(output_weight)
                wrapper.task_gate.weight.copy_(task_weight)


def transform_checkpoint(
    source_checkpoint: dict[str, Any], protocol: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, int]]:
    """Bake the selected transform into a standard W22O-compatible adapter state."""

    transformed = dict(source_checkpoint)
    transformed["adapter_state"] = {
        name: tensor.detach().clone()
        for name, tensor in source_checkpoint["adapter_state"].items()
    }
    global_gain = float(protocol["task_selective_transform"]["global_output_gain"])
    output_count = 0
    task_count = 0
    for name, tensor in list(transformed["adapter_state"].items()):
        if name.endswith("output_projection.weight"):
            transformed["adapter_state"][name] = tensor * global_gain
            output_count += 1
        elif name.endswith("task_gate.weight"):
            gains = task_gain_vector(protocol, tensor.shape[0])
            transformed["adapter_state"][name] = transformed_task_gate(
                tensor,
                global_gain=global_gain,
                task_gains=gains,
            )
            task_count += 1
    if output_count == 0 or output_count != task_count:
        raise RuntimeError("W22R transformed tensor families are incomplete")
    transformed["scope"] = "AgriMoE UFT-R2-S W22R selected task-gain candidate"
    transformed["task_selective_gain_transform"] = {
        **protocol["task_selective_transform"],
        "output_projection_tensor_count": output_count,
        "task_gate_tensor_count": task_count,
        "gradient_updates": 0,
    }
    return transformed, {
        "output_projection_tensor_count": output_count,
        "task_gate_tensor_count": task_count,
    }


def report_numeric_difference(left: dict[str, Any], right: dict[str, Any]) -> float:
    """Compare numeric leaves shared by two metric reports."""

    differences = []
    for key in (
        "mean_matched_loss",
        "mean_question_only_loss",
        "mean_same_task_shuffled_loss",
        "question_only_loss_increase",
        "same_task_shuffled_loss_increase",
    ):
        differences.append(abs(float(left[key]) - float(right[key])))
    return max(differences)


def main() -> None:
    args = parse_args()
    protocol, parents, artifact_audit = load_protocol(args)
    w22o_protocol = parents["w22o_protocol"]
    inherited_runtime_audit = w22p.verify_inherited_runtime(w22o_protocol)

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
    categories, category_audit = source.source_categories(
        payload,
        resolve_workspace_path(w22o_protocol["runtime_inputs"]["plant_train_parquet"]["path"]),
    )
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(w22o_protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    with task_selective_gain(wrappers, protocol):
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

    restored = w22m.adapter_state(wrappers)
    adapter_restored_exactly = all(
        torch.equal(original_adapter[name], restored[name]) for name in original_adapter
    )
    if not adapter_restored_exactly:
        raise RuntimeError("W22R failed to restore W22O after evaluation")

    gain_reports = parents["w22p_result"]["gain_validations"]
    comparisons = {}
    visual_task = protocol["task_selective_transform"]["override_task_name"]
    for task, report in validation["by_task"].items():
        expected_gain = "gain_4" if task == visual_task else "gain_1"
        difference = report_numeric_difference(
            report, gain_reports[expected_gain]["by_task"][task]
        )
        comparisons[task] = {
            "expected_parent_gain": expected_gain,
            "maximum_metric_difference": difference,
        }
    maximum_composition_difference = max(
        value["maximum_metric_difference"] for value in comparisons.values()
    )
    composition_exact = maximum_composition_difference <= float(
        protocol["task_selective_transform"]["composition_tolerance"]
    )
    if not composition_exact:
        raise RuntimeError("W22R task-wise composition differs from W22P anchors")

    args.output_dir.mkdir(parents=True)
    selected_checkpoint = None
    if validation["passed"]:
        transformed, tensor_counts = transform_checkpoint(source_checkpoint, protocol)
        selected_path = args.output_dir / "checkpoint_selected_train_only.pt"
        atomic_torch_save(selected_path, transformed)
        selected_checkpoint = {
            "path": str(selected_path.resolve()),
            "sha256": sha256_file(selected_path),
            "source_checkpoint_sha256": sha256_file(checkpoint_path),
            **tensor_counts,
        }
    status = (
        "W22R_INTERNAL_SELECTION_PASSED"
        if validation["passed"]
        else "W22R_INTERNAL_SELECTION_FAILED"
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
        "validation": validation,
        "composition_audit": {
            "by_task": comparisons,
            "maximum_metric_difference": maximum_composition_difference,
            "within_tolerance": composition_exact,
            "adapter_restored_exactly": adapter_restored_exactly,
        },
        "selected_checkpoint": selected_checkpoint,
        "decision": {
            "authorize_new_independent_identity": bool(validation["passed"]),
            "next_action": (
                "Freeze W22R and build exactly one new model-blind content-disjoint identity."
                if validation["passed"]
                else "Return to Train-only task-centered projection training without new identity access."
            ),
        },
        "policy_audit": {
            "safe_internal_validation_only": True,
            "optimizer_steps": 0,
            "gradient_updates": 0,
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "new_confirmation_identity_access": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(
        json.dumps(
            {"status": status, "gates": validation["gate_values"], "decision": result["decision"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
