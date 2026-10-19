#!/usr/bin/env python3
"""Run W24 with explicit semantic routing and task-MI-capable Router batches.

Version 4 leaves every frozen v1/v2/v3 runner untouched.  It wraps the exact
v2 schedule/resume implementation and the v3 context-safe forward with three
additional contracts:

* every phase declares the Revision-2 controller progress used for its forwards;
* Router optimization and top-decoder optimization are disjoint phases;
* task-MI eligibility and windowed losses survive exact progress checkpoints.

Only the inherited Train/Development data surface remains available.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch

from scripts import train_uft_r2s_w24_progressive_unfreeze_v2 as v2
from scripts import train_uft_r2s_w24_progressive_unfreeze_v3 as v3

EXPECTED_STATUS = "W24_V4_FULL_SEMANTIC_SPLIT_ROUTER_PREREGISTERED"
WINDOW_MICROBATCHES = 100

V1_CONFIGURE_PHASE = v2.v1.configure_phase
V1_EVALUATE_MODEL = v2.v1.evaluate_model
V2_BUILD_COMPOSITE_MODEL = v2.build_composite_model
V2_PROGRESS_PAYLOAD = v2.progress_payload
V2_VALIDATE_RESUME_LINEAGE = v2.validate_resume_lineage

_LAST_MODEL: torch.nn.Module | None = None


def validate_semantic_phase(phase: dict[str, Any]) -> None:
    """Reject schedules that silently disable semantic or task-MI training."""

    roles = {str(role) for role in phase.get("train_roles", ())}
    if "semantic_training_progress" not in phase:
        raise ValueError("W24 v4 phase must register semantic_training_progress")
    progress = float(phase["semantic_training_progress"])
    if not 0 <= progress <= 1:
        raise ValueError("W24 v4 semantic_training_progress must be in [0, 1]")
    if "router" in roles:
        if "top_decoder" in roles:
            raise ValueError("W24 v4 Router and top decoder must use disjoint phases")
        if int(phase["micro_batch_size"]) < 2:
            raise ValueError("W24 v4 Router phase requires task-MI-capable micro-batches")
    if "top_decoder" in roles and "router" in roles:
        raise ValueError("W24 v4 top-decoder phase must keep the Router frozen")


def _router_parameters(controller: Any) -> list[torch.nn.Parameter]:
    parameters: list[torch.nn.Parameter] = []
    for layer in controller.layers:
        parameters.extend(layer.router.parameters())
        parameters.extend(layer.condition_encoder.parameters())
    return parameters


def apply_semantic_phase_contract(
    model: torch.nn.Module, phase: dict[str, Any]
) -> dict[str, Any]:
    """Apply one phase's semantic progress without violating its freeze policy."""

    validate_semantic_phase(phase)
    controller = getattr(model, "moe_controller", None)
    if controller is None or not hasattr(controller, "set_training_progress"):
        raise TypeError("W24 v4 requires a schedulable semantic MoE controller")
    roles = {str(role) for role in phase["train_roles"]}
    progress = float(phase["semantic_training_progress"])
    if "router" in roles:
        controller.set_router_locked(False)
        controller.set_training_progress(progress)
    else:
        controller.set_training_progress(progress)
        controller.set_router_locked(True)
    for layer in controller.layers:
        layer.router.active_noise = 0.0

    semantic_values = [float(layer.router.semantic_progress) for layer in controller.layers]
    if not semantic_values or min(semantic_values) <= 0:
        raise ValueError("W24 v4 requires active semantic routing in every phase")
    router_parameters = _router_parameters(controller)
    active_router_parameters = sum(
        parameter.numel() for parameter in router_parameters if parameter.requires_grad
    )
    if "router" in roles and active_router_parameters <= 0:
        raise ValueError("W24 v4 Router phase exposes no semantic Router parameters")
    if "router" not in roles and active_router_parameters != 0:
        raise ValueError("W24 v4 non-Router phase leaked trainable Router parameters")

    model._w24_v4_phase_name = str(phase["name"])  # type: ignore[attr-defined]
    model._w24_v4_phase_roles = sorted(roles)  # type: ignore[attr-defined]
    return {
        "controller_training_progress": progress,
        "semantic_progress_min": min(semantic_values),
        "semantic_progress_max": max(semantic_values),
        "router_locked": bool(controller.router_locked),
        "active_router_parameter_count": active_router_parameters,
        "task_mi_capable_micro_batch_size": int(phase["micro_batch_size"]),
    }


def configure_semantic_phase(
    model: torch.nn.Module,
    phase: dict[str, Any],
    *,
    decoder_layer_count: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reuse v1 parameter grouping, then impose the v4 semantic contract."""

    optimizer_groups, phase_audit = V1_CONFIGURE_PHASE(
        model, phase, decoder_layer_count=decoder_layer_count
    )
    semantic = apply_semantic_phase_contract(model, phase)
    return optimizer_groups, {**phase_audit, "semantic_contract": semantic}


def _new_audit_state() -> dict[str, Any]:
    return {"format_version": 1, "window_microbatches": WINDOW_MICROBATCHES, "phases": {}}


def _phase_state(state: dict[str, Any], phase: str) -> dict[str, Any]:
    return state["phases"].setdefault(
        phase,
        {
            "microbatch_count": 0,
            "task_mi_eligible_microbatches": 0,
            "active_task_count_sum": 0,
            "active_task_count_min": None,
            "active_task_count_max": None,
            "finite_moe_microbatches": 0,
            "nonzero_moe_microbatches": 0,
            "semantic_progress_min": None,
            "semantic_progress_max": None,
            "completed_loss_windows": [],
            "current_window_count": 0,
            "current_window_sums": {
                name: 0.0
                for name in ("loss", "language_loss", "stage2_loss", "moe_loss")
            },
        },
    )


def record_training_forward(
    model: torch.nn.Module, batch: Any, output: dict[str, Any]
) -> None:
    """Record bounded, serializable evidence for convergence and task-MI activity."""

    state = getattr(model, "_w24_v4_training_audit", None)
    if state is None:
        state = _new_audit_state()
        model._w24_v4_training_audit = state  # type: ignore[attr-defined]
    phase_name = str(getattr(model, "_w24_v4_phase_name", "unconfigured"))
    phase = _phase_state(state, phase_name)
    valid = batch.stage2.task_mask & (batch.stage2.task_ids >= 0)
    active_tasks = int(batch.stage2.task_ids[valid].unique().numel())
    controller = model.moe_controller  # type: ignore[attr-defined]
    semantic_values = [float(layer.router.semantic_progress) for layer in controller.layers]
    semantic_active = bool(semantic_values) and min(semantic_values) > 0

    phase["microbatch_count"] += 1
    phase["task_mi_eligible_microbatches"] += int(active_tasks >= 2 and semantic_active)
    phase["active_task_count_sum"] += active_tasks
    previous_min = phase["active_task_count_min"]
    previous_max = phase["active_task_count_max"]
    phase["active_task_count_min"] = (
        active_tasks if previous_min is None else min(previous_min, active_tasks)
    )
    phase["active_task_count_max"] = (
        active_tasks if previous_max is None else max(previous_max, active_tasks)
    )
    observed_min = min(semantic_values)
    observed_max = max(semantic_values)
    phase["semantic_progress_min"] = (
        observed_min
        if phase["semantic_progress_min"] is None
        else min(phase["semantic_progress_min"], observed_min)
    )
    phase["semantic_progress_max"] = (
        observed_max
        if phase["semantic_progress_max"] is None
        else max(phase["semantic_progress_max"], observed_max)
    )

    moe_loss = float(output["moe_loss"].detach().float().cpu())
    phase["finite_moe_microbatches"] += int(math.isfinite(moe_loss))
    phase["nonzero_moe_microbatches"] += int(math.isfinite(moe_loss) and abs(moe_loss) > 1e-12)
    for name in phase["current_window_sums"]:
        phase["current_window_sums"][name] += float(
            output[name].detach().float().cpu()
        )
    phase["current_window_count"] += 1
    if phase["current_window_count"] == WINDOW_MICROBATCHES:
        phase["completed_loss_windows"].append(
            {
                name: value / phase["current_window_count"]
                for name, value in phase["current_window_sums"].items()
            }
        )
        phase["current_window_count"] = 0
        phase["current_window_sums"] = {
            name: 0.0 for name in phase["current_window_sums"]
        }


def _bind_audited_context_safe_forward(model: torch.nn.Module) -> None:
    def forward(self: torch.nn.Module, batch: Any) -> dict[str, Any]:
        output = self.forward_with_answer_logits(batch)  # type: ignore[attr-defined]
        if self.training:
            record_training_forward(self, batch, output)
        return output

    model.forward = MethodType(forward, model)


def build_semantic_composite_model(
    w22o_protocol: dict[str, Any], adapter_path: Path, device: torch.device
) -> tuple[torch.nn.Module, list[torch.nn.Module], dict[str, Any]]:
    global _LAST_MODEL
    model, wrappers, audit = v3.build_context_safe_composite_model(
        w22o_protocol, adapter_path, device
    )
    model._w24_v4_training_audit = _new_audit_state()  # type: ignore[attr-defined]
    _bind_audited_context_safe_forward(model)
    _LAST_MODEL = model
    return model, wrappers, {
        **audit,
        "semantic_progress_contract": "phase-explicit; full semantic inference",
        "router_top_decoder_split": True,
    }


def semantic_progress_payload(*args: Any, **kwargs: Any) -> dict[str, Any]:
    payload = V2_PROGRESS_PAYLOAD(*args, **kwargs)
    if _LAST_MODEL is None:
        raise RuntimeError("W24 v4 has no model for semantic progress audit")
    payload["semantic_training_audit"] = copy.deepcopy(
        _LAST_MODEL._w24_v4_training_audit  # type: ignore[attr-defined]
    )
    return payload


def validate_semantic_resume(
    state: dict[str, Any], audit: dict[str, Any], mode: str, schedule_size: int
) -> None:
    V2_VALIDATE_RESUME_LINEAGE(state, audit, mode, schedule_size)
    semantic_audit = state.get("semantic_training_audit")
    if not isinstance(semantic_audit, dict) or semantic_audit.get("format_version") != 1:
        raise ValueError("W24 v4 resume lacks semantic training audit state")
    if _LAST_MODEL is None:
        raise RuntimeError("W24 v4 resume has no constructed model")
    _LAST_MODEL._w24_v4_training_audit = copy.deepcopy(semantic_audit)  # type: ignore[attr-defined]


def evaluate_full_semantic(model: torch.nn.Module, *args: Any, **kwargs: Any) -> dict[str, Any]:
    controller = getattr(model, "moe_controller", None)
    if controller is None:
        raise TypeError("W24 v4 evaluation requires a semantic MoE controller")
    controller.set_training_progress(1.0)
    controller.set_router_locked(True)
    values = [float(layer.router.semantic_progress) for layer in controller.layers]
    if not values or min(values) != 1.0 or max(values) != 1.0:
        raise ValueError("W24 v4 evaluation failed to enable full semantic routing")
    model._w24_v4_evaluation_semantic_progress = values  # type: ignore[attr-defined]
    return V1_EVALUATE_MODEL(model, *args, **kwargs)


def summarize_training_audit(state: dict[str, Any]) -> dict[str, Any]:
    """Finalize partial windows and expose phase-level convergence evidence."""

    report = copy.deepcopy(state)
    for phase in report["phases"].values():
        windows = list(phase.pop("completed_loss_windows"))
        count = int(phase.pop("current_window_count"))
        sums = phase.pop("current_window_sums")
        if count:
            windows.append({name: value / count for name, value in sums.items()})
        microbatches = int(phase["microbatch_count"])
        phase["task_mi_eligible_rate"] = (
            phase["task_mi_eligible_microbatches"] / microbatches if microbatches else 0.0
        )
        phase["finite_moe_rate"] = (
            phase["finite_moe_microbatches"] / microbatches if microbatches else 0.0
        )
        phase["nonzero_moe_rate"] = (
            phase["nonzero_moe_microbatches"] / microbatches if microbatches else 0.0
        )
        phase["active_task_count_mean"] = (
            phase["active_task_count_sum"] / microbatches if microbatches else 0.0
        )
        phase["loss_windows"] = windows
        if windows:
            phase["first_loss_window"] = windows[0]
            phase["last_loss_window"] = windows[-1]
        if len(windows) >= 2:
            x = np.arange(len(windows), dtype=np.float64)
            phase["language_loss_window_slope"] = float(
                np.polyfit(x, [row["language_loss"] for row in windows], 1)[0]
            )
    return report


def semantic_checks(
    result: dict[str, Any], protocol: dict[str, Any], audit: dict[str, Any]
) -> dict[str, bool]:
    phase_specs = {phase["name"]: phase for phase in protocol["training"]["phases"]}
    router_names = [
        name for name, phase in phase_specs.items() if "router" in phase["train_roles"]
    ]
    top_names = [
        name for name, phase in phase_specs.items() if "top_decoder" in phase["train_roles"]
    ]
    minimum_eligible = float(
        protocol["training"]["semantic_audit_gates"][
            "minimum_router_task_mi_eligible_rate"
        ]
    )
    minimum_nonzero_moe = float(
        protocol["training"]["semantic_audit_gates"][
            "minimum_router_nonzero_moe_rate"
        ]
    )
    minimum_development_task_mi = float(
        protocol["evaluation"]["routing_gates"][
            "minimum_development_task_expert_mutual_information"
        ]
    )
    reports = {report["phase"]: report for report in result.get("reports", [])}
    phases = audit.get("phases", {})
    evaluation_progress = getattr(
        _LAST_MODEL, "_w24_v4_evaluation_semantic_progress", []
    )
    return {
        "semantic_progress_active_all_phases": bool(phases)
        and all(
            phase["semantic_progress_min"] == 1.0
            and phase["semantic_progress_max"] == 1.0
            for phase in phases.values()
        ),
        "router_phase_task_mi_eligible": bool(router_names)
        and all(
            phases.get(name, {}).get("task_mi_eligible_rate", 0.0) >= minimum_eligible
            for name in router_names
        ),
        "router_phase_moe_auxiliary_finite": bool(router_names)
        and all(phases.get(name, {}).get("finite_moe_rate") == 1.0 for name in router_names),
        "router_phase_moe_auxiliary_nonzero": bool(router_names)
        and all(
            phases.get(name, {}).get("nonzero_moe_rate", 0.0) >= minimum_nonzero_moe
            for name in router_names
        ),
        "router_phase_has_trainable_semantic_parameters": bool(router_names)
        and all(
            reports.get(name, {})
            .get("phase_audit", {})
            .get("semantic_contract", {})
            .get("active_router_parameter_count", 0)
            > 0
            for name in router_names
        ),
        "top_decoder_phase_router_frozen": bool(top_names)
        and all(
            reports.get(name, {})
            .get("phase_audit", {})
            .get("semantic_contract", {})
            .get("router_locked")
            is True
            for name in top_names
        ),
        "evaluation_full_semantic_progress": bool(evaluation_progress)
        and min(evaluation_progress) == 1.0
        and max(evaluation_progress) == 1.0,
        "development_task_mi_not_below_legacy": result.get("mode") != "development"
        or float(
            result.get("evaluation", {})
            .get("routing", {})
            .get("task_expert_mutual_information", float("-inf"))
        )
        >= minimum_development_task_mi,
    }


def finalize_result(
    output_dir: Path,
    mode: str,
    *,
    audit_state: dict[str, Any] | None = None,
    protocol: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    result_path = output_dir / "result.json"
    if not result_path.is_file():
        return None
    result = json.loads(result_path.read_text())
    if protocol is None:
        protocol_path = Path(result["artifact_audit"]["protocol"]["path"])
        protocol = json.loads(protocol_path.read_text())
    if audit_state is None:
        if _LAST_MODEL is None:
            raise RuntimeError("W24 v4 finalization has no model audit")
        audit_state = _LAST_MODEL._w24_v4_training_audit  # type: ignore[attr-defined]
    training_audit = summarize_training_audit(audit_state)
    checks = dict(result.get("checks", {}))
    checks.update(semantic_checks(result, protocol, training_audit))
    passed = bool(checks) and all(checks.values())
    if mode == "smoke" and passed:
        status = "W24_V4_SMOKE_PASSED"
    elif mode == "development" and passed:
        status = "W24_V4_DEVELOPMENT_COMPLETED"
    else:
        status = "W24_V4_GATES_FAILED"
    result.update(
        {
            "format_version": 4,
            "status": status,
            "checks": checks,
            "semantic_training_audit": training_audit,
            "runner_revision": 4,
        }
    )
    v2.atomic_write_json(result_path, result)
    return result


def main() -> None:
    args = v2.parse_args()
    originals = {
        "status": v2.EXPECTED_STATUS,
        "builder": v2.build_composite_model,
        "configure": v2.v1.configure_phase,
        "evaluate": v2.v1.evaluate_model,
        "progress": v2.progress_payload,
        "resume": v2.validate_resume_lineage,
    }
    v2.EXPECTED_STATUS = EXPECTED_STATUS
    v2.build_composite_model = build_semantic_composite_model
    v2.v1.configure_phase = configure_semantic_phase
    v2.v1.evaluate_model = evaluate_full_semantic
    v2.progress_payload = semantic_progress_payload
    v2.validate_resume_lineage = validate_semantic_resume
    try:
        v2.main()
    finally:
        v2.EXPECTED_STATUS = originals["status"]
        v2.build_composite_model = originals["builder"]
        v2.v1.configure_phase = originals["configure"]
        v2.v1.evaluate_model = originals["evaluate"]
        v2.progress_payload = originals["progress"]
        v2.validate_resume_lineage = originals["resume"]

    result = finalize_result(args.output_dir, args.mode)
    if result is not None:
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "checks": result["checks"],
                    "semantic_training_audit": result["semantic_training_audit"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
