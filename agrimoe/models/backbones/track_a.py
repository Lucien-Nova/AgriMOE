"""Frozen encoder contract used by the Track A Common Decoder comparison."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional

from .dofa_adapter import DOFABackboneAdapter
from .gfm_adapter import GFMBackboneAdapter


class TrackAEncoderAdapter(nn.Module, ABC):
    """Normalize third-party encoder outputs without changing frozen model semantics."""

    model_id: str
    feature_dim: int
    supported_modalities: Collection[str]

    def assert_frozen(self) -> None:
        trainable = [name for name, parameter in self.named_parameters() if parameter.requires_grad]
        if trainable:
            raise RuntimeError(f"Track A encoder contains trainable parameters: {trainable[:5]}")

    @abstractmethod
    def forward(
        self,
        images: torch.Tensor,
        *,
        modality: str,
        wavelengths: torch.Tensor | None = None,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | tuple[int, int]]:
        """Return spatial tokens, pooled features, a valid-token mask, and spatial shape."""


class DOFATrackAEncoderAdapter(TrackAEncoderAdapter):
    """Use either official DOFA or the frozen AgriMoE Stage 1 DOFA encoder."""

    RGB_WAVELENGTHS_UM = (0.665, 0.560, 0.490)
    feature_dim = 768
    supported_modalities = frozenset({"rgb", "msi", "hsi"})

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        source_root: str | Path,
        model_id: str = "V2_dofa_base",
        stage1_checkpoint_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.encoder = DOFABackboneAdapter(
            checkpoint_path,
            source_root=source_root,
            image_size=224,
            frozen=True,
        )
        if stage1_checkpoint_path is not None:
            self.load_stage1_visual_weights(stage1_checkpoint_path)
        self.encoder.freeze_backbone()
        self.assert_frozen()

    def load_stage1_visual_weights(self, checkpoint_path: str | Path) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model", checkpoint)
        if not isinstance(state, dict):
            raise TypeError("Stage 1 checkpoint must contain a model state dictionary")
        prefix = "visual_encoder."
        visual_state = {
            key[len(prefix) :]: value
            for key, value in state.items()
            if isinstance(key, str) and key.startswith(prefix)
        }
        if not visual_state:
            raise ValueError("Stage 1 checkpoint contains no visual_encoder parameters")
        self.encoder.load_state_dict(visual_state, strict=True)

    def forward(
        self,
        images: torch.Tensor,
        *,
        modality: str,
        wavelengths: torch.Tensor | None = None,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | tuple[int, int]]:
        if modality not in self.supported_modalities:
            raise ValueError(f"{self.model_id} does not support {modality}")
        if wavelengths is None:
            if modality != "rgb" or images.shape[1] != 3:
                raise ValueError(f"{self.model_id} requires wavelengths for {modality}")
            wavelengths = images.new_tensor(self.RGB_WAVELENGTHS_UM)[None].expand(
                images.shape[0], -1
            )
        if band_padding_mask is None:
            band_padding_mask = torch.zeros_like(wavelengths, dtype=torch.bool)
        encoded = self.encoder(images, wavelengths, band_padding_mask)
        return {**encoded, "spatial_shape": self.encoder.spatial_shape}


class GFMTrackAEncoderAdapter(TrackAEncoderAdapter):
    """Adapt the RGB-only GFM Swin encoder to the common token contract."""

    feature_dim = 1024
    supported_modalities = frozenset({"rgb"})

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        source_root: str | Path,
        model_id: str = "V1_gfm_swin_base",
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.encoder = GFMBackboneAdapter(
            checkpoint_path,
            gfm_source_root=source_root,
            image_size=256,
            frozen=True,
        )
        self.encoder.freeze_backbone()
        self.assert_frozen()

    def forward(
        self,
        images: torch.Tensor,
        *,
        modality: str,
        wavelengths: torch.Tensor | None = None,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | tuple[int, int]]:
        del wavelengths, band_padding_mask
        if modality != "rgb" or images.shape[1] != 3:
            raise ValueError(f"{self.model_id} supports only three-channel RGB")
        resized = functional.interpolate(
            images,
            size=(self.encoder.image_size, self.encoder.image_size),
            mode="bilinear",
            align_corners=False,
        )
        mean = resized.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        standard_deviation = resized.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        encoded = self.encoder((resized - mean) / standard_deviation)
        token_mask = torch.ones(
            encoded["tokens"].shape[:2],
            dtype=torch.bool,
            device=images.device,
        )
        return {
            "tokens": encoded["tokens"],
            "pooled": encoded["pooled"],
            "token_mask": token_mask,
            "spatial_shape": encoded["spatial_shape"],
        }
