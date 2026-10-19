"""Token-level adapter for the official wavelength-conditioned DOFA backbone."""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class DOFALoadReport:
    """Checkpoint compatibility summary kept with experiment metadata."""

    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]


def _load_module(module_name: str, module_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create an import specification for {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_dofa_module(source_root: Path) -> ModuleType:
    """Load DOFA without permanently adding the third-party repository to ``sys.path``."""

    layer_path = source_root / "wave_dynamic_layer.py"
    model_path = source_root / "dofa_v1.py"
    if not layer_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(
            f"DOFA source must contain dofa_v1.py and wave_dynamic_layer.py: {source_root}"
        )
    dynamic_layer = _load_module("agrimoe_dofa_dynamic_layer", layer_path)
    previous = sys.modules.get("wave_dynamic_layer")
    sys.modules["wave_dynamic_layer"] = dynamic_layer
    try:
        return _load_module("agrimoe_dofa_v1", model_path)
    finally:
        if previous is None:
            sys.modules.pop("wave_dynamic_layer", None)
        else:
            sys.modules["wave_dynamic_layer"] = previous


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("DOFA checkpoint must be a dictionary")
    for key in ("model", "state_dict"):
        nested = checkpoint.get(key)
        if isinstance(nested, dict):
            checkpoint = nested
            break
    state = {
        name.removeprefix("module."): value
        for name, value in checkpoint.items()
        if isinstance(name, str) and isinstance(value, torch.Tensor)
    }
    if not state:
        raise ValueError("DOFA checkpoint contains no tensor state")
    return state


class DOFABackboneAdapter(nn.Module):
    """Expose DOFA patch tokens for RGB, MSI, and HSI with per-sample wavelengths.

    The official inference wrapper accepts one wavelength list for a complete batch and returns
    only a pooled feature. Agricultural batches can contain padded bands or multiple sensors, so
    this adapter handles each sample's valid wavelength set and returns spatial patch tokens.
    """

    feature_dim = 768
    patch_size = 16

    def __init__(
        self,
        checkpoint_path: str | os.PathLike[str] | None = None,
        *,
        source_root: str | os.PathLike[str] | None = None,
        image_size: int = 224,
        frozen: bool = True,
    ) -> None:
        super().__init__()
        if image_size <= 0 or image_size % self.patch_size:
            raise ValueError("DOFA image_size must be positive and divisible by patch_size=16")
        root = self._resolve_source_root(source_root)
        dofa_module = _load_dofa_module(root)
        self.backbone = dofa_module.vit_base_patch16(
            img_size=image_size,
            num_classes=0,
            global_pool=False,
        )
        self.image_size = image_size
        self.spatial_shape = (image_size // self.patch_size, image_size // self.patch_size)
        self.load_report: DOFALoadReport | None = None
        if checkpoint_path is not None:
            self.load_report = self.load_checkpoint(checkpoint_path)
        if frozen:
            self.freeze_backbone()

    @staticmethod
    def _resolve_source_root(source_root: str | os.PathLike[str] | None) -> Path:
        if source_root is not None:
            return Path(source_root).expanduser().resolve()
        environment_root = os.environ.get("AGRIMOE_DOFA_ROOT")
        if environment_root:
            return Path(environment_root).expanduser().resolve()
        workspace_candidate = Path(__file__).resolve().parents[4] / "DOFA"
        if workspace_candidate.is_dir():
            return workspace_candidate
        raise FileNotFoundError("DOFA source was not found; set AGRIMOE_DOFA_ROOT")

    def load_checkpoint(self, checkpoint_path: str | os.PathLike[str]) -> DOFALoadReport:
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"DOFA checkpoint was not found: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        incompatible = self.backbone.load_state_dict(_extract_state_dict(checkpoint), strict=False)
        report = DOFALoadReport(
            missing_keys=tuple(incompatible.missing_keys),
            unexpected_keys=tuple(incompatible.unexpected_keys),
        )
        # The classification head is intentionally absent; other mismatches indicate a wrong
        # checkpoint or model revision and must not be silently accepted.
        backbone_missing = tuple(key for key in report.missing_keys if not key.startswith("head."))
        allowed_pretraining_prefixes = ("head.", "mask_token", "projector.")
        backbone_unexpected = tuple(
            key
            for key in report.unexpected_keys
            if not key.startswith(allowed_pretraining_prefixes)
        )
        if backbone_missing or backbone_unexpected:
            raise RuntimeError(
                "DOFA checkpoint is incompatible with the visual backbone: "
                f"missing={backbone_missing}, unexpected={backbone_unexpected}"
            )
        return report

    def freeze_backbone(self) -> None:
        self.backbone.eval()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)

    def unfreeze_last_blocks(self, count: int) -> None:
        if count < 0 or count > len(self.backbone.blocks):
            raise ValueError(f"count must be in [0, {len(self.backbone.blocks)}]")
        if count:
            for block in self.backbone.blocks[-count:]:
                for parameter in block.parameters():
                    parameter.requires_grad_(True)
        for parameter in self.backbone.norm.parameters():
            parameter.requires_grad_(True)

    def unfreeze_dynamic_patch_embedding(self) -> None:
        for parameter in self.backbone.patch_embed.parameters():
            parameter.requires_grad_(True)

    @staticmethod
    def normalize_wavelengths(wavelengths: torch.Tensor) -> torch.Tensor:
        """Return wavelengths in micrometers, accepting common nanometer metadata."""

        if not wavelengths.is_floating_point():
            raise TypeError("wavelengths must use a floating dtype")
        if not torch.isfinite(wavelengths).all() or (wavelengths <= 0).any():
            raise ValueError("valid wavelengths must be finite and positive")
        # Agricultural ENVI and Sentinel metadata are stored in nm, while DOFA expects µm.
        normalized = torch.where(wavelengths > 20.0, wavelengths / 1000.0, wavelengths)
        if (normalized > 20.0).any():
            raise ValueError("normalized wavelengths must not exceed 20 micrometers")
        return normalized

    def _forward_one(self, image: torch.Tensor, wavelengths: torch.Tensor) -> torch.Tensor:
        # image: [1, C_valid, 224, 224]; wavelengths: [C_valid] in micrometers.
        patch_tokens, _ = self.backbone.patch_embed(image, wavelengths)
        patch_tokens = patch_tokens + self.backbone.pos_embed[:, 1:, :]
        cls_token = self.backbone.cls_token + self.backbone.pos_embed[:, :1, :]
        tokens = torch.cat((cls_token.expand(1, -1, -1), patch_tokens), dim=1)
        for block in self.backbone.blocks:
            tokens = block(tokens)
        return self.backbone.norm(tokens[:, 1:, :])

    def _forward_batch(self, images: torch.Tensor, wavelengths: torch.Tensor) -> torch.Tensor:
        """Run identical-wavelength samples together without changing the ViT computation."""

        if images.ndim != 4 or wavelengths.ndim != 1:
            raise ValueError("batched DOFA inputs must have shapes [B, C, H, W] and [C]")
        patch_tokens, _ = self.backbone.patch_embed(images, wavelengths)
        patch_tokens = patch_tokens + self.backbone.pos_embed[:, 1:, :]
        cls_token = self.backbone.cls_token + self.backbone.pos_embed[:, :1, :]
        tokens = torch.cat((cls_token.expand(len(images), -1, -1), patch_tokens), dim=1)
        for block in self.backbone.blocks:
            tokens = block(tokens)
        return self.backbone.norm(tokens[:, 1:, :])

    def forward(
        self,
        images: torch.Tensor,
        wavelengths: torch.Tensor,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if images.ndim != 4 or not images.is_floating_point():
            raise ValueError("images must be floating point with shape [B, C, H, W]")
        batch_size, channels, _, _ = images.shape
        if wavelengths.shape != (batch_size, channels):
            raise ValueError(f"wavelengths must have shape {(batch_size, channels)}")
        if band_padding_mask is None:
            band_padding_mask = torch.zeros_like(wavelengths, dtype=torch.bool)
        if band_padding_mask.shape != wavelengths.shape or band_padding_mask.dtype != torch.bool:
            raise ValueError("band_padding_mask must be bool and match wavelengths")
        if (~band_padding_mask).sum(dim=1).min() <= 0:
            raise ValueError("every sample must contain at least one valid band")

        resized = F.interpolate(
            images,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        valid_masks = ~band_padding_mask
        groups: dict[tuple[tuple[bool, ...], tuple[float, ...]], list[int]] = {}
        normalized_wavelengths = []
        for sample_index in range(batch_size):
            valid = valid_masks[sample_index]
            sample_wavelengths = self.normalize_wavelengths(wavelengths[sample_index, valid])
            normalized_wavelengths.append(sample_wavelengths)
            key = (
                tuple(bool(value) for value in valid.tolist()),
                tuple(float(value) for value in sample_wavelengths.tolist()),
            )
            groups.setdefault(key, []).append(sample_index)

        # Grouping is exact on valid-band masks and normalized wavelengths. DOFA has no
        # batch-dependent layers, so this is numerically equivalent to _forward_one while
        # allowing the common RGB path to use one batched ViT forward.
        token_count = self.spatial_shape[0] * self.spatial_shape[1]
        sample_tokens: torch.Tensor | None = None
        for (valid_key, _), indices in groups.items():
            valid = torch.tensor(valid_key, dtype=torch.bool, device=resized.device)
            index_tensor = torch.tensor(indices, dtype=torch.long, device=resized.device)
            group_wavelengths = normalized_wavelengths[indices[0]]
            group_tokens = self._forward_batch(
                resized.index_select(0, index_tensor)[:, valid], group_wavelengths
            )
            if sample_tokens is None:
                sample_tokens = group_tokens.new_empty(
                    (batch_size, token_count, self.feature_dim)
                )
            sample_tokens.index_copy_(0, index_tensor, group_tokens)
        if sample_tokens is None:
            raise RuntimeError("DOFA grouping produced no samples")
        tokens = sample_tokens
        token_mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return {
            "tokens": tokens,
            "pooled": tokens.mean(dim=1),
            "token_mask": token_mask,
        }
