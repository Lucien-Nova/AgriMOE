#!/usr/bin/env python3
"""Audit preregistered visual-anchor gates without optimizer updates."""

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
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_uft_r2s_strong_baseline_seed import (
    load_potential_state,
    potential_state,
)


EXPECTED_STATUS = "W22H_VISUAL_ANCHOR_GATE_SWEEP_PREREGISTERED"
GATE_PARAMETER = "stage2_model.query_model.r2s_visual_anchor.gate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify every locked parent and runtime input before model construction."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22H protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22H")
    expected_output = resolve_workspace_path(protocol["execution"]["output_dir"])
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W22H output differs from preregistration")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W22H output: {args.output_dir}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        required_status = specification.get("required_status")
        if required_status is not None:
            payload = json.loads(path.read_text())
            if payload.get("status") != required_status:
                raise ValueError(f"W22H parent status differs: {name}")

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


def build_candidate(
    protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Rebuild C2, then load the exact failed-but-safe W22G Train-only state."""

    # W22H inherits the complete C2 topology from its locked W22G parent. The audit
    # protocol names only the changed scalar, so supply the inherited query count to
    # the common constructor instead of treating it as a new sweep hyperparameter.
    model_protocol = {
        **protocol,
        "execution": {"seed": int(protocol["training"]["seed"])},
        "architecture": {
            **protocol["architecture"],
            "dedicated_question_queries": 4,
        },
    }
    bridge, model_audit = source.build_model(model_protocol, device)
    checkpoint_path = resolve_workspace_path(protocol["parents"]["w22g_checkpoint"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    load_potential_state(bridge, checkpoint["model_state"])
    bridge.requires_grad_(False).eval()
    return bridge, {
        **model_audit,
        "w22g_checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
            "tensor_count": len(checkpoint["model_state"]),
        },
    }


def only_gate_changed(
    base_state: dict[str, torch.Tensor], candidate_state: dict[str, torch.Tensor]
) -> dict[str, Any]:
    """Prove that a sweep candidate differs from W22G in exactly one scalar."""

    if base_state.keys() != candidate_state.keys():
        raise ValueError("W22H candidate state keys differ from W22G")
    changed = [
        name
        for name in base_state
        if not torch.equal(base_state[name], candidate_state[name])
    ]
    checks = {
        "only_gate_changed": changed == [GATE_PARAMETER],
        "gate_is_scalar": candidate_state[GATE_PARAMETER].numel() == 1,
    }
    if not all(checks.values()):
        raise RuntimeError(f"W22H scalar-isolation audit failed: {checks}, {changed}")
    return {"checks": checks, "changed_tensors": changed}


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    seed = int(protocol["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    payload = load_private_mmap_cache(
        resolve_workspace_path(protocol["runtime_inputs"]["expanded_cache"]["path"])
    )
    cache_audit = source.validate_cache(payload, protocol)
    categories, category_audit = source.source_categories(
        payload,
        resolve_workspace_path(
            protocol["runtime_inputs"]["plant_train_parquet"]["path"]
        ),
    )
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    device = torch.device("cuda")
    bridge, model_audit = build_candidate(protocol, device)
    parameter = dict(bridge.named_parameters())[GATE_PARAMETER]
    base_state = potential_state(bridge)
    base_gate = float(base_state[GATE_PARAMETER])

    candidate_reports = []
    selected = None
    for raw_gate in protocol["sweep"]["raw_gate_values_ascending"]:
        with torch.no_grad():
            parameter.fill_(float(raw_gate))
        candidate_state = potential_state(bridge)
        scalar_audit = only_gate_changed(base_state, candidate_state)
        validation = source.evaluate(
            protocol,
            payload,
            categories,
            bridge,
            vocabulary,
            device,
            "formal",
        )
        report = {
            "raw_gate": float(raw_gate),
            "effective_gate": float(torch.tanh(parameter.detach()).cpu()),
            "scalar_audit": scalar_audit,
            "validation": validation,
        }
        candidate_reports.append(report)
        print(
            json.dumps(
                {
                    "raw_gate": report["raw_gate"],
                    "effective_gate": report["effective_gate"],
                    "passed": validation["passed"],
                    "gate_values": validation["gate_values"],
                    "checks": validation["checks"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        # The protocol selects the smallest passing gate and forbids score maximization.
        if selected is None and validation["passed"]:
            selected = {
                "raw_gate": float(raw_gate),
                "effective_gate": report["effective_gate"],
                "selection_score": validation["selection_score"],
                "candidate_index": len(candidate_reports) - 1,
            }

    selected_checkpoint = None
    if selected is not None:
        with torch.no_grad():
            parameter.fill_(selected["raw_gate"])
        selected_state = potential_state(bridge)
        scalar_audit = only_gate_changed(base_state, selected_state)
        selected_path = args.output_dir / "checkpoint_selected_train_only.pt"
        atomic_torch_save(
            selected_path,
            {
                "format_version": 1,
                "scope": protocol["scope"],
                "seed": seed,
                "selection": selected,
                "scalar_audit": scalar_audit,
                "source_checkpoint": model_audit["w22g_checkpoint"],
                "model_state": selected_state,
            },
        )
        selected_checkpoint = {
            "path": str(selected_path.resolve()),
            "sha256": sha256_file(selected_path),
        }

    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": (
            "W22H_INTERNAL_SELECTION_PASSED"
            if selected is not None
            else "W22H_INTERNAL_SELECTION_FAILED"
        ),
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "cache_audit": cache_audit,
        "category_audit": category_audit,
        "model_audit": model_audit,
        "base_gate": base_gate,
        "candidate_reports": candidate_reports,
        "selected": selected,
        "selected_checkpoint": selected_checkpoint,
        "policy_audit": {
            "safe_train_source_only": True,
            "optimizer_steps": 0,
            "gradient_tensors_created": 0,
            "candidate_scalar_assignments": len(candidate_reports),
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "new_confirmation_identity_access": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
