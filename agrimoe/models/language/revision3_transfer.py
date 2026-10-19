"""Strict Stage 2B Revision 3 transfer utilities for later language stages."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn

from agrimoe.data import ConceptVocabulary, VisionLanguageBatch, VisionLanguageCollator
from agrimoe.data.stage4_cache import sha256_file

from .modality_isolated_bridge import RGBResidualTokenAdapter


@dataclass(frozen=True)
class Revision3CheckpointState:
    """Validated trainable tensors split into bridge and RGB-adapter namespaces."""

    bridge_state: dict[str, torch.Tensor]
    rgb_adapter_state: dict[str, torch.Tensor]
    audit: dict[str, Any]


def load_revision3_checkpoint_state(
    checkpoint_path: Path,
    *,
    expected_sha256: str | None = None,
    expected_next_epoch: int = 5,
) -> Revision3CheckpointState:
    """Validate and split one accepted Revision 3 trainable checkpoint."""

    resolved = checkpoint_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    observed_sha256 = sha256_file(resolved)
    if expected_sha256 and observed_sha256 != expected_sha256:
        raise ValueError(
            "Stage 2B Revision 3 checkpoint SHA-256 mismatch: "
            f"expected={expected_sha256} observed={observed_sha256}"
        )
    payload = torch.load(resolved, map_location="cpu", weights_only=False)
    if int(payload.get("next_epoch", -1)) != expected_next_epoch:
        raise ValueError(
            "Stage 3 requires a completed Revision 3 checkpoint with "
            f"next_epoch={expected_next_epoch}"
        )
    trainable_state = payload.get("trainable_model")
    if not isinstance(trainable_state, dict) or not trainable_state:
        raise ValueError("Revision 3 checkpoint has no trainable_model state")

    bridge_prefix = "bridge."
    adapter_prefix = "visual_tokenizer.rgb_adapter."
    bridge_state = {
        name[len(bridge_prefix) :]: tensor
        for name, tensor in trainable_state.items()
        if name.startswith(bridge_prefix)
    }
    adapter_state = {
        name[len(adapter_prefix) :]: tensor
        for name, tensor in trainable_state.items()
        if name.startswith(adapter_prefix)
    }
    recognized = {
        name
        for name in trainable_state
        if name.startswith(bridge_prefix) or name.startswith(adapter_prefix)
    }
    unknown = sorted(set(trainable_state).difference(recognized))
    if unknown:
        raise ValueError(f"unknown Revision 3 checkpoint tensors: {unknown[:8]}")
    if not bridge_state or not adapter_state:
        raise ValueError("Revision 3 checkpoint must contain bridge and RGB-adapter tensors")
    return Revision3CheckpointState(
        bridge_state=bridge_state,
        rgb_adapter_state=adapter_state,
        audit={
            "path": str(resolved),
            "sha256": observed_sha256,
            "next_epoch": int(payload["next_epoch"]),
            "bridge_tensor_count": len(bridge_state),
            "rgb_adapter_tensor_count": len(adapter_state),
            "unknown_tensor_count": len(unknown),
        },
    )


def load_revision3_bridge(
    bridge: nn.Module,
    checkpoint: Revision3CheckpointState,
) -> dict[str, Any]:
    """Load every and only trainable bridge tensor before installing Stage 3 MoE layers."""

    expected_trainable = {
        name for name, parameter in bridge.named_parameters() if parameter.requires_grad
    }
    observed = set(checkpoint.bridge_state)
    if observed != expected_trainable:
        missing = sorted(expected_trainable.difference(observed))
        unexpected = sorted(observed.difference(expected_trainable))
        raise ValueError(
            "Revision 3 bridge trainable tensor set mismatch: "
            f"missing={missing[:8]} unexpected={unexpected[:8]}"
        )
    model_state = bridge.state_dict()
    shape_mismatches = [
        name
        for name, tensor in checkpoint.bridge_state.items()
        if name not in model_state or model_state[name].shape != tensor.shape
    ]
    if shape_mismatches:
        raise ValueError(f"Revision 3 bridge tensor shape mismatch: {shape_mismatches[:8]}")
    incompatible = bridge.load_state_dict(checkpoint.bridge_state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            f"unexpected Revision 3 bridge tensors: {incompatible.unexpected_keys[:8]}"
        )
    missing_trainable = sorted(expected_trainable.intersection(incompatible.missing_keys))
    if missing_trainable:
        raise ValueError(f"Revision 3 bridge tensors were not loaded: {missing_trainable[:8]}")
    return {
        **checkpoint.audit,
        "loaded_bridge_tensor_count": len(checkpoint.bridge_state),
        "exact_trainable_tensor_set": True,
    }


def build_frozen_revision3_rgb_adapter(
    checkpoint: Revision3CheckpointState,
    *,
    feature_dim: int = 256,
    bottleneck_dim: int = 128,
) -> RGBResidualTokenAdapter:
    """Reconstruct the accepted RGB-only adapter and freeze it for Stage 3."""

    adapter = RGBResidualTokenAdapter(feature_dim, bottleneck_dim)
    expected = set(adapter.state_dict())
    observed = set(checkpoint.rgb_adapter_state)
    if observed != expected:
        missing = sorted(expected.difference(observed))
        unexpected = sorted(observed.difference(expected))
        raise ValueError(
            "Revision 3 RGB-adapter tensor set mismatch: "
            f"missing={missing[:8]} unexpected={unexpected[:8]}"
        )
    adapter.load_state_dict(checkpoint.rgb_adapter_state, strict=True)
    adapter.requires_grad_(False)
    return adapter.eval()


class Revision3VisionLanguageCollator:
    """Apply the frozen R3 adapter lazily to cached RGB tokens only."""

    RGB_MODALITY_ID = 0

    def __init__(
        self,
        vocabulary: ConceptVocabulary,
        rgb_adapter: RGBResidualTokenAdapter,
    ) -> None:
        self.base_collator = VisionLanguageCollator(vocabulary)
        self.rgb_adapter = rgb_adapter.eval()
        if any(parameter.requires_grad for parameter in self.rgb_adapter.parameters()):
            raise ValueError("Stage 3 RGB adapter must remain frozen")

    def __call__(self, samples: list[Any]) -> VisionLanguageBatch:
        batch = self.base_collator(samples)
        rgb_mask = batch.stage2.visual_mask & (
            batch.stage2.modality_ids == self.RGB_MODALITY_ID
        )
        with torch.no_grad():
            visual_tokens = self.rgb_adapter(batch.stage2.visual_tokens, rgb_mask)
        # Replacing only visual_tokens preserves every semantic, wavelength and split field.
        stage2 = replace(batch.stage2, visual_tokens=visual_tokens)
        return replace(batch, stage2=stage2)
