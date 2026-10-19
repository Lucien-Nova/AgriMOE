#!/usr/bin/env python3
"""Calibrate thirteen task scales over the complete frozen W25 summary parent."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_write_json
from agrimoe.models.language.expert_feature_visual_summary import (
    ExpertFeatureVisualSummary,
)
from agrimoe.models.language.task_scaled_expert_summary import (
    TaskScaledExpertFeatureVisualSummary,
)
from scripts import train_uft_r2s_w25_expert_summary_adapter as w25

EXPECTED_STATUS = "W27_TASK_SCALED_W25_SUMMARY_NON_TEST_PREREGISTERED"
RESULT_STATUS = {
    "smoke": "W27_TASK_SCALED_W25_SUMMARY_SMOKE_PASSED",
    "development": "W27_TASK_SCALED_W25_SUMMARY_DEVELOPMENT_COMPLETED",
}

W25_BUILD_PARENT = w25.build_parent
W25_LOAD_ADAPTER_STATE = w25.load_adapter_state
W25_DEVELOPMENT_STATUS = w25.RESULT_STATUS["development"]


class TaskScaleHandle:
    """Expose the thirteen W27 scalars without the frozen W25 adapter tensors."""

    def __init__(self, adapter: TaskScaledExpertFeatureVisualSummary) -> None:
        self.adapter = adapter

    def named_parameters(self) -> Iterator[tuple[str, torch.nn.Parameter]]:
        yield "log_scales", self.adapter.log_scales

    def parameters(self) -> Iterator[torch.nn.Parameter]:
        yield self.adapter.log_scales


def adapter_state(handle: TaskScaleHandle) -> dict[str, torch.Tensor]:
    return {"log_scales": handle.adapter.log_scales.detach().cpu().clone()}


def load_adapter_state(
    handle: TaskScaleHandle, state: dict[str, torch.Tensor]
) -> None:
    expected = handle.adapter.log_scales
    if set(state) != {"log_scales"} or state["log_scales"].shape != expected.shape:
        raise ValueError("W27 task-scale checkpoint keys or shape differ")
    with torch.no_grad():
        expected.copy_(
            state["log_scales"].to(device=expected.device, dtype=expected.dtype)
        )


def parent_parameter_versions(model: torch.nn.Module) -> dict[str, int]:
    adapter = getattr(model, "_w27_task_scaled_adapter", None)
    scale_id = id(adapter.log_scales) if adapter is not None else None
    return {
        name: int(parameter._version)
        for name, parameter in model.named_parameters()
        if id(parameter) != scale_id
    }


def is_passing_w25_result(result: dict[str, Any]) -> bool:
    return bool(
        result.get("status") == W25_DEVELOPMENT_STATUS
        and result.get("mode") == "development"
        and result.get("checks")
        and all(result["checks"].values())
        and int(result.get("policy_audit", {}).get("formal_or_test_forwards", -1))
        == 0
    )


def validate_w25_parent(
    audit: dict[str, Any], base_adapter: ExpertFeatureVisualSummary
) -> dict[str, Any]:
    result = json.loads(Path(audit["parents"]["w25_result"]["path"]).read_text())
    if not is_passing_w25_result(result):
        raise ValueError("W27 W25 parent is not a passing non-Test result")
    registered = audit["parents"]["w25_checkpoint"]
    checkpoint_audit = result.get("checkpoint", {})
    if (
        Path(checkpoint_audit.get("path", "")).resolve()
        != Path(registered["path"]).resolve()
        or checkpoint_audit.get("sha256") != registered["sha256"]
    ):
        raise ValueError("W27 W25 result and checkpoint differ")
    checkpoint = torch.load(registered["path"], map_location="cpu", weights_only=False)
    if (
        checkpoint.get("protocol_sha256")
        != result["artifact_audit"]["protocol"]["sha256"]
        or checkpoint.get("parent_checkpoint_sha256")
        != audit["parents"]["v7_checkpoint"]["sha256"]
    ):
        raise ValueError("W27 W25 checkpoint lineage differs")
    W25_LOAD_ADAPTER_STATE(base_adapter, checkpoint["adapter_state"])
    return {
        "result_status": result["status"],
        "checkpoint_sha256": registered["sha256"],
        "adapter_tensor_count": len(checkpoint["adapter_state"]),
        "formal_or_test_forwards": 0,
    }


def build_parent(
    protocol: dict[str, Any],
    audit: dict[str, Any],
    parent_protocol: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    model, model_audit = W25_BUILD_PARENT(
        protocol, audit, parent_protocol, device
    )
    architecture = protocol["architecture"]
    base_adapter = ExpertFeatureVisualSummary(
        output_dim=int(architecture["output_dim"]),
        rank=int(architecture["base_rank"]),
    ).to(device)
    w25_audit = validate_w25_parent(audit, base_adapter)
    adapter = TaskScaledExpertFeatureVisualSummary(
        base_adapter,
        num_tasks=int(architecture["num_tasks"]),
        minimum_log_scale=float(architecture["minimum_log_scale"]),
        maximum_log_scale=float(architecture["maximum_log_scale"]),
    ).to(device)
    model.enable_decoder_visual_summary_adapter(adapter)
    model._w27_task_scaled_adapter = adapter
    model.requires_grad_(False).eval()
    return model, {
        **model_audit,
        "base_model": "complete frozen W25 Development adapter over W24 v7",
        "new_trainable_module": "thirteen task log-scales",
        "w25_parent": w25_audit,
        "formal_evaluation_authorized": False,
    }


def install_adapter(
    model: torch.nn.Module, architecture: dict[str, Any], device: torch.device
) -> TaskScaleHandle:
    del device
    adapter = getattr(model, "_w27_task_scaled_adapter", None)
    if not isinstance(adapter, TaskScaledExpertFeatureVisualSummary):
        raise TypeError("W27 task-scaled W25 parent was not installed")
    if (
        len(adapter.log_scales) != int(architecture["num_tasks"])
        or adapter.log_scales.numel()
        != int(architecture["trainable_parameter_count"])
    ):
        raise RuntimeError("W27 task-scale parameter count differs from protocol")
    model.requires_grad_(False)
    adapter.log_scales.requires_grad_(True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if len(trainable) != 1 or trainable[0] is not adapter.log_scales:
        raise RuntimeError("W27 exposed parameters outside the task scales")
    model.eval()
    return TaskScaleHandle(adapter)


def full_parent_equivalence(
    model: torch.nn.Module,
    handle: TaskScaleHandle,
    batch: Any,
    parent_output: dict[str, Any],
) -> dict[str, Any]:
    adapter = handle.adapter
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        candidate = model(batch)
        predictions = model.stage2_model(batch.stage2)["predictions"]
        parent_summary = adapter.base_adapter(batch.stage2, predictions)
        candidate_summary = adapter(batch.stage2, predictions)
    logits_equal = torch.equal(
        parent_output["answer_logits"], candidate["answer_logits"]
    )
    summary_equal = torch.equal(parent_summary, candidate_summary)
    scales_one = torch.equal(adapter.scales(), torch.ones_like(adapter.log_scales))
    if not logits_equal or not summary_equal or not scales_one:
        raise RuntimeError("W27 initialization does not preserve the W25 parent")
    return {
        "answer_logits_exact": logits_equal,
        "decoder_summary_exact": summary_equal,
        "task_scales_exact_one": scales_one,
        "checked_batch_size": len(batch.questions),
        "trainable_parameter_count": adapter.log_scales.numel(),
    }


def finalize_result(output_dir: Path) -> dict[str, Any] | None:
    result_path = output_dir / "result.json"
    if not result_path.is_file():
        return None
    result = json.loads(result_path.read_text())
    checkpoint_path = Path(result["checkpoint"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    values = checkpoint["adapter_state"]["log_scales"].float()
    scales = values.clamp(
        float(result["architecture"]["minimum_log_scale"]),
        float(result["architecture"]["maximum_log_scale"]),
    ).exp()
    checks = dict(result["checks"])
    checks["task_scale_gradient_nonzero"] = checks.pop("adapter_gradient_nonzero")
    result.update(
        {
            "format_version": 2,
            "runner_revision": 27,
            "checks": checks,
            "task_scale_audit": {
                "log_scales": values.tolist(),
                "scales": scales.tolist(),
                "minimum_scale": float(scales.min()),
                "maximum_scale": float(scales.max()),
                "mean_scale": float(scales.mean()),
                "scale_l2_from_one": float((scales - 1.0).norm()),
                "finite": bool(torch.isfinite(scales).all()),
            },
        }
    )
    atomic_write_json(result_path, result)
    return result


def main() -> None:
    original = {
        "EXPECTED_STATUS": w25.EXPECTED_STATUS,
        "RESULT_STATUS": w25.RESULT_STATUS,
        "adapter_state": w25.adapter_state,
        "load_adapter_state": w25.load_adapter_state,
        "parent_parameter_versions": w25.parent_parameter_versions,
        "build_parent": w25.build_parent,
        "install_adapter": w25.install_adapter,
        "full_parent_equivalence": w25.full_parent_equivalence,
    }
    w25.EXPECTED_STATUS = EXPECTED_STATUS
    w25.RESULT_STATUS = RESULT_STATUS
    w25.adapter_state = adapter_state
    w25.load_adapter_state = load_adapter_state
    w25.parent_parameter_versions = parent_parameter_versions
    w25.build_parent = build_parent
    w25.install_adapter = install_adapter
    w25.full_parent_equivalence = full_parent_equivalence
    try:
        w25.main()
        args = w25.parse_args()
        result = finalize_result(args.output_dir)
        if result is None:
            print(json.dumps({"status": "W27_EXACT_STOP"}), flush=True)
        else:
            print(
                json.dumps(
                    {"status": result["status"], "checks": result["checks"]},
                    indent=2,
                )
            )
    finally:
        for name, value in original.items():
            setattr(w25, name, value)


if __name__ == "__main__":
    main()
