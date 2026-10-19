"""First-stage RGB, MSI, and HSI encoder interfaces."""

from __future__ import annotations

from typing import TypedDict

import torch
from torch import nn

from agrimoe.models.backbones import GFMBackboneAdapter

MODALITY_IDS = {"rgb": 0, "msi": 1, "hsi": 2}


class EncoderOutput(TypedDict):
    """Common output contract for every visual modality encoder."""

    tokens: torch.Tensor
    pooled: torch.Tensor
    token_mask: torch.Tensor
    modality_id: torch.Tensor


def _build_output(tokens: torch.Tensor, modality: str) -> EncoderOutput:
    if tokens.ndim != 3:
        raise ValueError(f"tokens must have shape [B, N, D], got {tuple(tokens.shape)}")
    batch_size, token_count, _ = tokens.shape
    return {
        "tokens": tokens,
        "pooled": tokens.mean(dim=1),
        "token_mask": torch.ones(
            (batch_size, token_count), dtype=torch.bool, device=tokens.device
        ),
        "modality_id": torch.full(
            (batch_size,), MODALITY_IDS[modality], dtype=torch.long, device=tokens.device
        ),
    }


class RGBEncoder(nn.Module):
    """Project GFM RGB patch tokens into the shared encoder dimension."""

    def __init__(self, backbone: GFMBackboneAdapter, output_dim: int = 256) -> None:
        super().__init__()
        if output_dim <= 0:
            raise ValueError(f"output_dim must be positive, got {output_dim}")
        self.backbone = backbone
        self.output_dim = output_dim
        self.token_projection = nn.Linear(backbone.feature_dim, output_dim)

    def forward(self, images: torch.Tensor) -> EncoderOutput:
        backbone_output = self.backbone(images, return_pooled=False)
        tokens = self.token_projection(backbone_output["tokens"])
        return _build_output(tokens, "rgb")


class _PatchEncoderBase(nn.Module):
    modality: str

    def __init__(self, in_channels: int, output_dim: int, patch_size: int) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if output_dim <= 0:
            raise ValueError(f"output_dim must be positive, got {output_dim}")
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}")
        self.in_channels = in_channels
        self.output_dim = output_dim
        self.patch_size = patch_size
        self.output_norm = nn.LayerNorm(output_dim)

    def _prepare_input(
        self, images: torch.Tensor, band_padding_mask: torch.Tensor | None
    ) -> torch.Tensor:
        if not isinstance(images, torch.Tensor):
            raise TypeError("images must be a torch.Tensor")
        if images.ndim != 4:
            raise ValueError(f"images must have shape [B, C, H, W], got {tuple(images.shape)}")
        if not images.is_floating_point():
            raise TypeError(f"images must use a floating dtype, got {images.dtype}")
        batch_size, channels, height, width = images.shape
        if channels > self.in_channels:
            raise ValueError(
                f"input has {channels} bands, configured maximum is {self.in_channels}"
            )
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"spatial shape {(height, width)} must be divisible by patch_size={self.patch_size}"
            )
        if band_padding_mask is not None:
            if band_padding_mask.shape != (batch_size, channels):
                raise ValueError(
                    f"band_padding_mask must have shape {(batch_size, channels)}, "
                    f"got {tuple(band_padding_mask.shape)}"
                )
            if band_padding_mask.dtype != torch.bool:
                raise TypeError("band_padding_mask must use torch.bool")
            images = images.masked_fill(band_padding_mask[:, :, None, None], 0.0)
        if channels < self.in_channels:
            padding = images.new_zeros(
                (batch_size, self.in_channels - channels, height, width)
            )
            images = torch.cat((images, padding), dim=1)
        return images

    def _tokens_from_feature_map(self, feature_map: torch.Tensor) -> EncoderOutput:
        tokens = feature_map.flatten(2).transpose(1, 2)
        tokens = self.output_norm(tokens)
        return _build_output(tokens, self.modality)


class MSIEncoder(_PatchEncoderBase):
    """Encode padded multi-spectral bands with one multi-channel patch embedding."""

    modality = "msi"

    def __init__(self, in_channels: int, output_dim: int = 256, patch_size: int = 4) -> None:
        super().__init__(in_channels, output_dim, patch_size)
        self.patch_embedding = nn.Conv2d(
            in_channels,
            output_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(
        self, images: torch.Tensor, band_padding_mask: torch.Tensor | None = None
    ) -> EncoderOutput:
        images = self._prepare_input(images, band_padding_mask)
        return self._tokens_from_feature_map(self.patch_embedding(images))


class HSIEncoder(_PatchEncoderBase):
    """Encode HSI through explicit per-pixel spectral and spatial projections."""

    modality = "hsi"

    def __init__(
        self,
        in_channels: int,
        output_dim: int = 256,
        spectral_dim: int = 64,
        patch_size: int = 4,
    ) -> None:
        super().__init__(in_channels, output_dim, patch_size)
        if spectral_dim <= 0:
            raise ValueError(f"spectral_dim must be positive, got {spectral_dim}")
        self.spectral_projection = nn.Linear(in_channels, spectral_dim)
        self.spectral_activation = nn.GELU()
        self.spatial_patch_embedding = nn.Conv2d(
            spectral_dim,
            output_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(
        self, images: torch.Tensor, band_padding_mask: torch.Tensor | None = None
    ) -> EncoderOutput:
        images = self._prepare_input(images, band_padding_mask)
        spectral_features = self.spectral_projection(images.permute(0, 2, 3, 1))
        spectral_features = self.spectral_activation(spectral_features).permute(0, 3, 1, 2)
        feature_map = self.spatial_patch_embedding(spectral_features)
        return self._tokens_from_feature_map(feature_map)
