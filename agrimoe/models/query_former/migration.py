"""Auditable W35 Query-Former migration for the Qwen2.5-VL text width."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .stage2_model import Stage2QueryModel

DEFAULT_SOURCE_PREFIX = "stage2_model.query_model."

# These are the only tensors whose shapes change when an otherwise identical W35
# Query-Former is widened from 2,048-dimensional to 3,584-dimensional text input.
TEXT_WIDTH_REINITIALIZED_KEYS = frozenset(
    {
        "task_encoder.description_projection.weight",
        "text_projection.weight",
        "r2s_question_queries.text_norm.weight",
        "r2s_question_queries.text_norm.bias",
        "r2s_question_queries.text_projection.weight",
    }
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_model_state(payload: Any) -> Mapping[str, torch.Tensor]:
    if not isinstance(payload, Mapping):
        raise ValueError("W35 checkpoint payload must be a mapping")
    state = payload.get("model_state")
    if not isinstance(state, Mapping) or not state:
        raise ValueError("W35 checkpoint must contain a non-empty model_state mapping")
    return state


def _parameter_by_name(model: nn.Module, name: str) -> nn.Parameter:
    parameters = dict(model.named_parameters())
    parameter = parameters.get(name)
    if parameter is None:
        raise ValueError(f"shape-mismatched target is not a parameter: {name}")
    return parameter


def _reinitialize_parameter(model: nn.Module, name: str) -> str:
    """Reset one width-dependent parameter without disturbing compatible siblings."""

    parameter = _parameter_by_name(model, name)
    with torch.no_grad():
        if name in {
            "task_encoder.description_projection.weight",
            "text_projection.weight",
            "r2s_question_queries.text_projection.weight",
        }:
            nn.init.kaiming_uniform_(parameter, a=math.sqrt(5))
            return "kaiming_uniform_(a=sqrt(5))"
        if name == "r2s_question_queries.text_norm.weight":
            nn.init.ones_(parameter)
            return "ones_"
        if name == "r2s_question_queries.text_norm.bias":
            nn.init.zeros_(parameter)
            return "zeros_"
    raise ValueError(f"unsupported shape-mismatched parameter; refusing an implicit reset: {name}")


def migrate_w35_query_model(
    target: Stage2QueryModel,
    checkpoint_path: str | Path,
    *,
    source_prefix: str = DEFAULT_SOURCE_PREFIX,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Migrate compatible W35 Query-Former tensors and return a complete audit.

    Source and target keys are partitioned explicitly. A tensor is copied only when
    its normalized key exists in the target and its shape matches exactly. The
    function deliberately does not delegate partial loading to ``load_state_dict``.
    """

    if not isinstance(target, Stage2QueryModel):
        raise TypeError("target must be a Stage2QueryModel")
    if not isinstance(source_prefix, str):
        raise TypeError("source_prefix must be a string")

    resolved = Path(checkpoint_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    checkpoint_sha256 = _sha256_file(resolved)
    if expected_sha256 is not None and checkpoint_sha256 != expected_sha256:
        raise ValueError(
            "W35 checkpoint SHA-256 mismatch: "
            f"expected={expected_sha256} observed={checkpoint_sha256}"
        )

    try:
        payload = torch.load(
            resolved,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    except Exception as error:
        raise ValueError(f"failed to load W35 checkpoint: {resolved}") from error
    checkpoint_state = _extract_model_state(payload)

    source_state: dict[str, torch.Tensor] = {}
    for full_name, tensor in checkpoint_state.items():
        if not isinstance(full_name, str):
            raise ValueError("W35 model_state keys must be strings")
        if not full_name.startswith(source_prefix):
            continue
        normalized_name = full_name[len(source_prefix) :]
        if not normalized_name:
            raise ValueError("source prefix resolves to an empty tensor name")
        if normalized_name in source_state:
            raise ValueError(f"duplicate normalized source key: {normalized_name}")
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"W35 model_state value is not a tensor: {full_name}")
        source_state[normalized_name] = tensor
    if not source_state:
        raise ValueError(f"no W35 tensors found under source_prefix={source_prefix!r}")

    target_state = target.state_dict()
    loaded: list[str] = []
    skipped_shape_mismatch: list[dict[str, Any]] = []
    missing_in_source: list[str] = []
    for name, target_tensor in target_state.items():
        source_tensor = source_state.get(name)
        if source_tensor is None:
            missing_in_source.append(name)
        elif source_tensor.shape != target_tensor.shape:
            skipped_shape_mismatch.append(
                {
                    "key": name,
                    "source_shape": list(source_tensor.shape),
                    "target_shape": list(target_tensor.shape),
                }
            )
        else:
            loaded.append(name)
    unexpected_in_source = sorted(set(source_state).difference(target_state))

    mismatch_names = {item["key"] for item in skipped_shape_mismatch}
    unsupported_mismatches = sorted(mismatch_names.difference(TEXT_WIDTH_REINITIALIZED_KEYS))
    if unsupported_mismatches:
        raise ValueError(
            "unsupported W35 shape mismatches require an explicit reset policy: "
            f"{unsupported_mismatches}"
        )

    # Reset both before and after copying. The second reset guarantees that no source
    # value can influence a widened parameter, while compatible sibling biases remain
    # loaded from W35 because parameters are reset individually rather than by module.
    reset_methods: dict[str, str] = {}
    for name in sorted(mismatch_names):
        reset_methods[name] = _reinitialize_parameter(target, name)

    with torch.no_grad():
        current_target_state = target.state_dict()
        for name in loaded:
            destination = current_target_state[name]
            source = source_state[name]
            destination.copy_(source.to(device=destination.device, dtype=destination.dtype))

    for name in sorted(mismatch_names):
        method = _reinitialize_parameter(target, name)
        if method != reset_methods[name]:
            raise RuntimeError(f"inconsistent reset method for {name}")

    # Target concept labels remain valid auxiliary supervision, but must never become
    # an input condition to Query-Former or Bridge routing.
    target.set_concept_conditioning(False)

    loaded.sort()
    missing_in_source.sort()
    skipped_shape_mismatch.sort(key=lambda item: item["key"])
    source_keys = sorted(source_state)
    target_keys = sorted(target_state)
    reinitialized = sorted(mismatch_names)
    return {
        "checkpoint_path": str(resolved),
        "checkpoint_sha256": checkpoint_sha256,
        "source_prefix": source_prefix,
        "loaded": loaded,
        "skipped_shape_mismatch": skipped_shape_mismatch,
        "missing_in_source": missing_in_source,
        "unexpected_in_source": unexpected_in_source,
        "reinitialized": reinitialized,
        "reinitialization_events": [
            {
                "key": name,
                "method": reset_methods[name],
                "phases": ["before_load", "after_load"],
            }
            for name in reinitialized
        ],
        "source_keys": source_keys,
        "target_keys": target_keys,
        "source_tensor_count": len(source_keys),
        "target_tensor_count": len(target_keys),
        "concept_conditioning": False,
    }
