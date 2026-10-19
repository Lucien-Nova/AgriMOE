"""Adapter for the official GFM Swin backbone."""

from __future__ import annotations

import importlib.util
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
from scipy.interpolate import RectBivariateSpline
from torch import nn


@dataclass(frozen=True)
class LoadReport:
    """Result of loading a GFM checkpoint into the backbone."""

    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]


def _extract_backbone_state(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must contain a state-dict mapping")
    state = checkpoint.get("model", checkpoint)
    if not isinstance(state, dict):
        raise TypeError("checkpoint['model'] must be a state-dict mapping")

    converted: dict[str, torch.Tensor] = {}
    for original_key, value in state.items():
        key = original_key.removeprefix("module.")
        if key.startswith("encoder."):
            key = key.removeprefix("encoder.")
        elif any(key.startswith(prefix) for prefix in ("teacher.", "decoder.", "projector.")):
            continue
        if key == "mask_token" or key.startswith("head."):
            continue
        if isinstance(value, torch.Tensor):
            converted[key] = value
    return converted


def _geometric_coordinates(source_size: int, target_size: int) -> tuple[np.ndarray, np.ndarray]:
    def progression(ratio: float) -> float:
        count = source_size // 2
        return (1.0 - ratio**count) / (1.0 - ratio)

    left, right = 1.01, 1.5
    while right - left > 1e-6:
        ratio = (left + right) / 2.0
        if progression(ratio) > target_size // 2:
            right = ratio
        else:
            left = ratio

    distances: list[float] = []
    current = 1.0
    for index in range(source_size // 2):
        distances.append(current)
        current += ratio ** (index + 1)
    source = np.asarray([-item for item in reversed(distances)] + [0.0] + distances)
    half_target = target_size // 2
    target = np.arange(-half_target, half_target + 0.1, 1.0)
    return source, target


def _resize_relative_position_bias(
    source: torch.Tensor, target_shape: torch.Size
) -> torch.Tensor:
    source_length, source_heads = source.shape
    target_length, target_heads = target_shape
    if source_heads != target_heads:
        raise ValueError(
            f"relative-position head mismatch: checkpoint={source_heads}, model={target_heads}"
        )
    if source_length == target_length:
        return source

    source_size = math.isqrt(source_length)
    target_size = math.isqrt(target_length)
    if source_size**2 != source_length or target_size**2 != target_length:
        raise ValueError("relative-position tables must have square spatial lengths")

    source_coordinates, target_coordinates = _geometric_coordinates(source_size, target_size)
    resized_heads = []
    for head_index in range(source_heads):
        values = source[:, head_index].reshape(source_size, source_size).float().cpu().numpy()
        spline = RectBivariateSpline(
            source_coordinates,
            source_coordinates,
            values,
            kx=min(3, source_size - 1),
            ky=min(3, source_size - 1),
        )
        resized = spline(target_coordinates, target_coordinates)
        resized_heads.append(torch.from_numpy(resized).reshape(-1, 1))
    return torch.cat(resized_heads, dim=1).to(dtype=source.dtype, device=source.device)


def convert_gfm_checkpoint(
    checkpoint: Any, model_state: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Extract backbone keys and adapt GFM relative-position tables."""

    converted = _extract_backbone_state(checkpoint)
    for key in tuple(converted):
        if key.endswith(("relative_position_index", "relative_coords_table", "attn_mask")):
            converted.pop(key)
            continue
        if "relative_position_bias_table" in key and key in model_state:
            converted[key] = _resize_relative_position_bias(converted[key], model_state[key].shape)
    return converted


def _load_gfm_swin_module(source_root: Path) -> ModuleType:
    module_path = source_root / "models" / "swin_transformer.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"GFM Swin source was not found: {module_path}")
    spec = importlib.util.spec_from_file_location("agrimoe_gfm_swin", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import GFM Swin source: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GFMBackboneAdapter(nn.Module):
    """Expose GFM's final patch tokens through the AgriMoE backbone contract."""

    def __init__(
        self,
        checkpoint_path: str | os.PathLike[str] | None = None,
        *,
        gfm_source_root: str | os.PathLike[str] | None = None,
        image_size: int = 256,
        window_size: int = 8,
        frozen: bool = True,
        unfreeze_last_n_blocks: int = 0,
    ) -> None:
        super().__init__()
        source_root = self._resolve_source_root(gfm_source_root)
        swin_module = _load_gfm_swin_module(source_root)
        self.backbone = swin_module.SwinTransformer(
            img_size=image_size,
            patch_size=4,
            in_chans=3,
            num_classes=0,
            embed_dim=128,
            depths=[2, 2, 18, 2],
            num_heads=[4, 8, 16, 32],
            window_size=window_size,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_path_rate=0.1,
            ape=False,
            patch_norm=True,
            use_checkpoint=False,
        )
        self.image_size = image_size
        self.feature_dim = self.backbone.num_features
        self.spatial_shape = tuple(self.backbone.layers[-1].input_resolution)
        self.load_report: LoadReport | None = None

        if checkpoint_path is not None:
            self.load_report = self.load_checkpoint(checkpoint_path)
        if frozen:
            self.freeze_backbone()
        if unfreeze_last_n_blocks:
            self.unfreeze_last_blocks(unfreeze_last_n_blocks)

    @staticmethod
    def _resolve_source_root(source_root: str | os.PathLike[str] | None) -> Path:
        if source_root is not None:
            return Path(source_root).expanduser().resolve()
        environment_root = os.environ.get("AGRIMOE_GFM_ROOT")
        if environment_root:
            return Path(environment_root).expanduser().resolve()
        workspace_candidate = Path(__file__).resolve().parents[4] / "Geospatial_Foundation_Models"
        if workspace_candidate.is_dir():
            return workspace_candidate
        raise FileNotFoundError(
            "set gfm_source_root or AGRIMOE_GFM_ROOT to the official GFM repository"
        )

    def load_checkpoint(self, checkpoint_path: str | os.PathLike[str]) -> LoadReport:
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"GFM checkpoint was not found: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = convert_gfm_checkpoint(checkpoint, self.backbone.state_dict())
        incompatible = self.backbone.load_state_dict(state, strict=False)
        learnable_missing = [
            key
            for key in incompatible.missing_keys
            if not key.endswith(("relative_position_index", "attn_mask"))
        ]
        if learnable_missing or incompatible.unexpected_keys:
            raise RuntimeError(
                "checkpoint is incompatible with the GFM backbone: "
                f"missing={learnable_missing}, unexpected={incompatible.unexpected_keys}"
            )
        report = LoadReport(tuple(incompatible.missing_keys), tuple(incompatible.unexpected_keys))
        self.load_report = report
        return report

    def freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def unfreeze_last_blocks(self, count: int) -> None:
        blocks = [block for layer in self.backbone.layers for block in layer.blocks]
        if count < 0 or count > len(blocks):
            raise ValueError(f"count must be between 0 and {len(blocks)}, got {count}")
        self.freeze_backbone()
        if count == 0:
            return
        for block in blocks[-count:]:
            for parameter in block.parameters():
                parameter.requires_grad = True

    def _validate_images(self, images: torch.Tensor) -> None:
        if not isinstance(images, torch.Tensor):
            raise TypeError("images must be a torch.Tensor")
        if images.ndim != 4:
            raise ValueError(f"images must have shape [B, 3, H, W], got {tuple(images.shape)}")
        if images.shape[1] != 3:
            raise ValueError(f"GFM RGB backbone requires 3 channels, got {images.shape[1]}")
        if tuple(images.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError(
                f"expected spatial size {(self.image_size, self.image_size)}, "
                f"got {tuple(images.shape[-2:])}"
            )
        if not images.is_floating_point():
            raise TypeError(f"images must use a floating dtype, got {images.dtype}")
        parameter = next(self.backbone.parameters())
        if images.device != parameter.device:
            raise ValueError(f"images are on {images.device}, backbone is on {parameter.device}")
        if images.dtype != parameter.dtype:
            raise TypeError(f"images use {images.dtype}, backbone uses {parameter.dtype}")

    def forward(
        self,
        images: torch.Tensor,
        *,
        return_pooled: bool = True,
        return_hidden_states: bool = False,
    ) -> dict[str, Any]:
        self._validate_images(images)
        tokens = self.backbone.patch_embed(images)
        if self.backbone.ape:
            tokens = tokens + self.backbone.absolute_pos_embed
        tokens = self.backbone.pos_drop(tokens)

        hidden_states = []
        for layer in self.backbone.layers:
            tokens = layer(tokens)
            if return_hidden_states:
                hidden_states.append(tokens)
        tokens = self.backbone.norm(tokens)

        output: dict[str, Any] = {
            "tokens": tokens,
            "spatial_shape": self.spatial_shape,
        }
        if return_pooled:
            output["pooled"] = self.backbone.avgpool(tokens.transpose(1, 2)).flatten(1)
        if return_hidden_states:
            output["hidden_states"] = tuple(hidden_states)
        return output
