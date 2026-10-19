#!/usr/bin/env python3
"""Train direct rich-expert residuals over the frozen W24 v7 decoder path."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_write_json
from agrimoe.models.language.decoder_rich_expert_residual import (
    AtomicExpertFeatureConcatenator,
    DirectRichExpertDecoderResidual,
)
from scripts import train_uft_r2s_w22m_decoder_visual_residual as w22m
from scripts import train_uft_r2s_w25_expert_summary_adapter as w25

EXPECTED_STATUS = "W26_DIRECT_RICH_EXPERT_RESIDUAL_NON_TEST_PREREGISTERED"
RESULT_STATUS = {
    "smoke": "W26_DIRECT_RICH_EXPERT_RESIDUAL_SMOKE_PASSED",
    "development": "W26_DIRECT_RICH_EXPERT_RESIDUAL_DEVELOPMENT_COMPLETED",
}

W25_BUILD_PARENT = w25.build_parent


class DirectResidualHandle:
    """Expose only W26 tensors while retaining wrappers in the model tree."""

    def __init__(self, layers: list[DirectRichExpertDecoderResidual]) -> None:
        if not layers:
            raise ValueError("W26 requires at least one direct residual layer")
        self.layers = tuple(layers)

    def named_parameters(self) -> Iterator[tuple[str, torch.nn.Parameter]]:
        for position, layer in enumerate(self.layers):
            for name, parameter in layer.named_parameters():
                if not name.startswith("base_ffn."):
                    yield f"layers.{position}.{name}", parameter

    def parameters(self) -> Iterator[torch.nn.Parameter]:
        for _, parameter in self.named_parameters():
            yield parameter


def direct_parameter_map(
    handle: DirectResidualHandle,
) -> dict[str, torch.nn.Parameter]:
    parameters = dict(handle.named_parameters())
    if not parameters:
        raise RuntimeError("W26 found no direct residual parameters")
    if len({id(parameter) for parameter in parameters.values()}) != len(parameters):
        raise RuntimeError("W26 direct residual parameters are not disjoint")
    return parameters


def adapter_state(handle: DirectResidualHandle) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in direct_parameter_map(handle).items()
    }


def load_adapter_state(
    handle: DirectResidualHandle, state: dict[str, torch.Tensor]
) -> None:
    expected = direct_parameter_map(handle)
    if set(state) != set(expected):
        raise ValueError("W26 direct residual checkpoint keys differ")
    mismatches = [
        name for name, value in state.items() if value.shape != expected[name].shape
    ]
    if mismatches:
        raise ValueError(
            f"W26 direct residual checkpoint shapes differ: {mismatches[:3]}"
        )
    with torch.no_grad():
        for name, parameter in expected.items():
            parameter.copy_(state[name].to(device=parameter.device, dtype=parameter.dtype))


def parent_parameter_versions(model: torch.nn.Module) -> dict[str, int]:
    handle = getattr(model, "_w26_direct_residual_handle", None)
    new_ids = (
        {id(parameter) for parameter in direct_parameter_map(handle).values()}
        if isinstance(handle, DirectResidualHandle)
        else set()
    )
    return {
        name: int(parameter._version)
        for name, parameter in model.named_parameters()
        if id(parameter) not in new_ids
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
    return model, {
        **model_audit,
        "new_trainable_module": "DirectRichExpertDecoderResidual x12",
        "rich_expert_injection": "outside the frozen W22R decoder residual",
        "router_path": "unchanged frozen W24 v7",
    }


def install_adapter(
    model: torch.nn.Module, architecture: dict[str, Any], device: torch.device
) -> DirectResidualHandle:
    controller = getattr(model, "moe_controller", None)
    if controller is None:
        raise TypeError("W26 requires the frozen v7 MoE controller")
    decoder_layers = w22m.language_decoder_layers(model)
    wrappers: list[DirectRichExpertDecoderResidual] = []
    for decoder_index, moe_layer in zip(
        controller.layer_indices, controller.layers
    ):
        inherited_ffn = decoder_layers[decoder_index].mlp
        if getattr(inherited_ffn, "base_ffn", None) is not moe_layer:
            raise RuntimeError("W26 expected the frozen W22R residual outside each MoE")
        wrapper = DirectRichExpertDecoderResidual(
            inherited_ffn,
            hidden_size=int(model.language_model.config.hidden_size),
            rank=int(architecture["rank"]),
            num_tasks=int(architecture["num_tasks"]),
        ).to(device)
        decoder_layers[decoder_index].mlp = wrapper
        wrappers.append(wrapper)
    if len(wrappers) != int(architecture["decoder_layers"]):
        raise RuntimeError("W26 direct residual layer count differs from protocol")
    if tuple(controller.layer_indices) != tuple(
        range(len(decoder_layers) - len(wrappers), len(decoder_layers))
    ):
        raise RuntimeError("W26 residuals do not cover exactly the registered final layers")
    if AtomicExpertFeatureConcatenator.output_dim != int(
        architecture["feature_total_dim"]
    ):
        raise RuntimeError("W26 atomic expert width differs from protocol")

    model.enable_decoder_expert_feature_adapter(
        AtomicExpertFeatureConcatenator().to(device)
    )
    handle = DirectResidualHandle(wrappers)
    model._w26_direct_residual_handle = handle
    model.requires_grad_(False)
    parameters = direct_parameter_map(handle)
    if len(parameters) != int(architecture["trainable_parameter_tensors"]):
        raise RuntimeError("W26 trainable tensor count differs from protocol")
    if sum(value.numel() for value in parameters.values()) != int(
        architecture["trainable_parameter_count"]
    ):
        raise RuntimeError("W26 trainable parameter count differs from protocol")
    for parameter in parameters.values():
        parameter.requires_grad_(True)
    trainable_ids = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }
    expected_ids = {id(parameter) for parameter in parameters.values()}
    if trainable_ids != expected_ids:
        raise RuntimeError("W26 exposed parameters outside the direct residuals")
    model.eval()
    return handle


def full_parent_equivalence(
    model: torch.nn.Module,
    handle: DirectResidualHandle,
    batch: Any,
    parent_output: dict[str, Any],
) -> dict[str, Any]:
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        candidate = model(batch)
        stage2_output = model.stage2_model(batch.stage2)
        features = model.decoder_expert_feature_adapter(
            batch.stage2, stage2_output["predictions"]
        )
    logits_equal = torch.equal(
        parent_output["answer_logits"], candidate["answer_logits"]
    )
    output_projections_zero = all(
        torch.count_nonzero(layer.output_projection.weight).item() == 0
        for layer in handle.layers
    )
    expected_shape = (
        len(batch.questions),
        AtomicExpertFeatureConcatenator.output_dim,
    )
    features_aligned = tuple(features.shape) == expected_shape
    if not logits_equal or not output_projections_zero or not features_aligned:
        raise RuntimeError("W26 zero initialization does not preserve the v7 parent")
    parameters = direct_parameter_map(handle)
    return {
        "answer_logits_exact": logits_equal,
        "direct_output_projections_exact_zero": output_projections_zero,
        "atomic_expert_features_aligned": features_aligned,
        "atomic_expert_feature_shape": list(features.shape),
        "direct_residual_layer_count": len(handle.layers),
        "trainable_parameter_tensors": len(parameters),
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in parameters.values()
        ),
        # Compatibility key consumed by the frozen W25 loop and renamed below.
        "decoder_summary_exact": (
            logits_equal and output_projections_zero and features_aligned
        ),
    }


def finalize_result(output_dir: Path) -> dict[str, Any] | None:
    result_path = output_dir / "result.json"
    if not result_path.is_file():
        return None
    result = json.loads(result_path.read_text())
    checks = dict(result["checks"])
    checks["parent_direct_residual_exact_at_initialization"] = checks.pop(
        "parent_decoder_summary_exact_at_initialization"
    )
    checks["direct_residual_gradient_nonzero"] = checks.pop(
        "adapter_gradient_nonzero"
    )
    equivalence = dict(result["parent_equivalence"])
    equivalence.pop("decoder_summary_exact", None)
    training = dict(result["training"])
    training.update(
        {
            "trainable_parameter_tensors": equivalence[
                "trainable_parameter_tensors"
            ],
            "trainable_parameter_count": equivalence["trainable_parameter_count"],
        }
    )
    result.update(
        {
            "format_version": 2,
            "runner_revision": 26,
            "parent_equivalence": equivalence,
            "training": training,
            "checks": checks,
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
            print(json.dumps({"status": "W26_EXACT_STOP"}), flush=True)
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
