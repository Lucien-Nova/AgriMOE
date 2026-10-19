#!/usr/bin/env python3
"""Engineering retry for full semantics on the actual Revision-4 controller lineage.

The first v4 smoke reached phase configuration before any model forward and
exposed a stale inherited controller lock method that expects the pre-Revision-2
``router.projection`` field.  Revision-4 layers instead provide the authoritative
``set_semantic_enabled`` API.  This wrapper changes only that phase/evaluation
activation mechanism and delegates all training, resume, audit, and gates to v4.
"""

from __future__ import annotations

from typing import Any

import torch

from scripts import train_uft_r2s_w24_semantic_progress_v4 as v4

EXPECTED_STATUS = "W24_V4_FULL_SEMANTIC_SPLIT_ROUTER_ENGINEERING_RETRY_PREREGISTERED"


def _enable_full_semantics(controller: Any) -> list[float]:
    values = []
    for layer in controller.layers:
        if not hasattr(layer, "set_semantic_enabled"):
            raise TypeError("W24 v4 retry requires Revision-3+ semantic layers")
        layer.set_semantic_enabled(True)
        layer.router.active_noise = 0.0
        values.append(float(layer.router.semantic_progress))
    if not values or min(values) != 1.0 or max(values) != 1.0:
        raise ValueError("W24 v4 retry failed to enable full semantic routing")
    return values


def apply_revision4_semantic_phase_contract(
    model: torch.nn.Module, phase: dict[str, Any]
) -> dict[str, Any]:
    """Activate R4 semantics while preserving v1's explicit role freezing."""

    v4.validate_semantic_phase(phase)
    controller = getattr(model, "moe_controller", None)
    if controller is None:
        raise TypeError("W24 v4 retry requires a semantic MoE controller")
    roles = {str(role) for role in phase["train_roles"]}
    semantic_values = _enable_full_semantics(controller)
    controller.router_locked = "router" not in roles

    router_parameters = v4._router_parameters(controller)
    active_router_parameters = sum(
        parameter.numel() for parameter in router_parameters if parameter.requires_grad
    )
    if "router" in roles and active_router_parameters <= 0:
        raise ValueError("W24 v4 retry Router phase has no trainable semantic parameters")
    if "router" not in roles and active_router_parameters != 0:
        raise ValueError("W24 v4 retry leaked Router parameters outside the Router phase")

    model._w24_v4_phase_name = str(phase["name"])  # type: ignore[attr-defined]
    model._w24_v4_phase_roles = sorted(roles)  # type: ignore[attr-defined]
    return {
        "requested_semantic_training_progress": float(
            phase["semantic_training_progress"]
        ),
        "semantic_activation_api": "Revision4 layer.set_semantic_enabled(True)",
        "semantic_progress_min": min(semantic_values),
        "semantic_progress_max": max(semantic_values),
        "router_locked": bool(controller.router_locked),
        "active_router_parameter_count": active_router_parameters,
        "task_mi_capable_micro_batch_size": int(phase["micro_batch_size"]),
    }


def evaluate_revision4_full_semantic(
    model: torch.nn.Module, *args: Any, **kwargs: Any
) -> dict[str, Any]:
    controller = getattr(model, "moe_controller", None)
    if controller is None:
        raise TypeError("W24 v4 retry evaluation requires a semantic MoE controller")
    values = _enable_full_semantics(controller)
    controller.router_locked = True
    for parameter in v4._router_parameters(controller):
        parameter.requires_grad_(False)
    model._w24_v4_evaluation_semantic_progress = values  # type: ignore[attr-defined]
    return v4.V1_EVALUATE_MODEL(model, *args, **kwargs)


def main() -> None:
    original_status = v4.EXPECTED_STATUS
    original_apply = v4.apply_semantic_phase_contract
    original_evaluate = v4.evaluate_full_semantic
    v4.EXPECTED_STATUS = EXPECTED_STATUS
    v4.apply_semantic_phase_contract = apply_revision4_semantic_phase_contract
    v4.evaluate_full_semantic = evaluate_revision4_full_semantic
    try:
        v4.main()
    finally:
        v4.EXPECTED_STATUS = original_status
        v4.apply_semantic_phase_contract = original_apply
        v4.evaluate_full_semantic = original_evaluate


if __name__ == "__main__":
    main()
