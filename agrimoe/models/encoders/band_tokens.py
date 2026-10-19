"""Explicit wavelength-aware band tokens for spectral Query-Former attribution."""

from __future__ import annotations

import math

import torch
from torch import nn


class WavelengthAwareBandTokenizer(nn.Module):
    """Encode each valid MSI/HSI band without collapsing the band axis.

    Content statistics preserve a compact signal summary, while Fourier wavelength features give
    tokens a sensor-independent physical coordinate. ``band_mask=True`` always means a real token;
    padded bands are zeroed and cannot receive Query-Former attention.
    """

    def __init__(self, output_dim: int, wavelength_frequencies: int = 16) -> None:
        super().__init__()
        if output_dim <= 0 or wavelength_frequencies <= 0:
            raise ValueError("band tokenizer dimensions must be positive")
        self.output_dim = output_dim
        self.wavelength_frequencies = wavelength_frequencies
        self.content_projection = nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )
        self.wavelength_projection = nn.Sequential(
            nn.Linear(wavelength_frequencies * 2, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )
        self.output_norm = nn.LayerNorm(output_dim)

    def _wavelength_features(self, wavelengths_um: torch.Tensor) -> torch.Tensor:
        frequencies = torch.exp(
            torch.linspace(
                0.0,
                math.log(1000.0),
                self.wavelength_frequencies,
                device=wavelengths_um.device,
                dtype=wavelengths_um.dtype,
            )
        )
        phases = wavelengths_um[:, :, None] * frequencies[None, None, :] * math.pi
        return torch.cat((torch.sin(phases), torch.cos(phases)), dim=-1)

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
        band_mask = ~band_padding_mask
        safe_images = images.masked_fill(band_padding_mask[:, :, None, None], 0.0)
        flattened = safe_images.flatten(2)
        content = torch.stack(
            (
                flattened.mean(dim=-1),
                flattened.std(dim=-1, unbiased=False),
                flattened.amin(dim=-1),
                flattened.amax(dim=-1),
            ),
            dim=-1,
        )

        wavelengths_um = torch.where(wavelengths > 20.0, wavelengths / 1000.0, wavelengths)
        safe_wavelengths = wavelengths_um.masked_fill(~band_mask, 0.0)
        wavelength_features = self._wavelength_features(safe_wavelengths)
        tokens = self.content_projection(content) + self.wavelength_projection(wavelength_features)
        tokens = self.output_norm(tokens).masked_fill(~band_mask[:, :, None], 0.0)
        return {
            "band_tokens": tokens,
            "band_mask": band_mask,
            "band_wavelengths": safe_wavelengths,
        }
