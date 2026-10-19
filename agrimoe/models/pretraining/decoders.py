"""Lightweight patch decoders for RGB, MSI, and HSI reconstruction."""

from __future__ import annotations

import torch
from torch import nn


class _LightweightPatchDecoder(nn.Module):
    def __init__(self, token_dim: int, output_channels: int, patch_size: int) -> None:
        super().__init__()
        if token_dim <= 0 or output_channels <= 0 or patch_size <= 0:
            raise ValueError("token_dim, output_channels, and patch_size must be positive")
        self.token_dim = token_dim
        self.output_channels = output_channels
        self.patch_size = patch_size
        self.projection = nn.Linear(
            token_dim,
            output_channels * patch_size * patch_size,
        )

    def forward(self, tokens: torch.Tensor, spatial_shape: tuple[int, int]) -> torch.Tensor:
        if tokens.ndim != 3:
            raise ValueError(f"tokens must have shape [B, N, D], got {tuple(tokens.shape)}")
        if tokens.shape[-1] != self.token_dim:
            raise ValueError(f"expected token dimension {self.token_dim}, got {tokens.shape[-1]}")
        grid_height, grid_width = spatial_shape
        if grid_height <= 0 or grid_width <= 0:
            raise ValueError(f"spatial_shape must be positive, got {spatial_shape}")
        if tokens.shape[1] != grid_height * grid_width:
            raise ValueError(
                f"token count {tokens.shape[1]} does not match spatial shape {spatial_shape}"
            )

        batch_size = tokens.shape[0]
        patches = self.projection(tokens).reshape(
            batch_size,
            grid_height,
            grid_width,
            self.output_channels,
            self.patch_size,
            self.patch_size,
        )
        return (
            patches.permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .reshape(
                batch_size,
                self.output_channels,
                grid_height * self.patch_size,
                grid_width * self.patch_size,
            )
        )


class RGBLightweightDecoder(_LightweightPatchDecoder):
    def __init__(self, token_dim: int, patch_size: int) -> None:
        super().__init__(token_dim, output_channels=3, patch_size=patch_size)


class MSILightweightDecoder(_LightweightPatchDecoder):
    def __init__(self, token_dim: int, output_channels: int, patch_size: int) -> None:
        super().__init__(token_dim, output_channels=output_channels, patch_size=patch_size)


class HSILightweightDecoder(_LightweightPatchDecoder):
    def __init__(self, token_dim: int, output_channels: int, patch_size: int) -> None:
        super().__init__(token_dim, output_channels=output_channels, patch_size=patch_size)


class SharedTransformerReconstructionDecoder(nn.Module):
    """MAE-style shared decoder with modality-specific patch prediction heads.

    ``spatial_mask=True`` and ``band_mask=True`` mean valid tokens. PyTorch's
    ``src_key_padding_mask`` uses the inverse convention, so masks are inverted exactly once at
    the Transformer boundary. Only spatial outputs are converted back to image patches; appended
    band tokens provide spectral context without changing the spatial reconstruction grid.
    """

    def __init__(
        self,
        spatial_dim: int,
        band_dim: int,
        output_channels: dict[str, int],
        *,
        patch_size: int = 16,
        decoder_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        if min(spatial_dim, band_dim, patch_size, decoder_dim, num_layers, num_heads) <= 0:
            raise ValueError("decoder dimensions must be positive")
        if decoder_dim % num_heads:
            raise ValueError("decoder_dim must be divisible by num_heads")
        if set(output_channels) != {"rgb", "msi", "hsi"}:
            raise ValueError("output_channels must define rgb, msi, and hsi")
        if any(channels <= 0 for channels in output_channels.values()):
            raise ValueError("all modality output channel counts must be positive")
        self.patch_size = patch_size
        self.decoder_dim = decoder_dim
        self.spatial_projection = nn.Linear(spatial_dim, decoder_dim)
        self.band_projection = nn.Linear(band_dim, decoder_dim)
        self.position_projection = nn.Sequential(
            nn.Linear(2, decoder_dim),
            nn.GELU(),
            nn.Linear(decoder_dim, decoder_dim),
        )
        self.modality_embedding = nn.Embedding(3, decoder_dim)
        self.token_type_embedding = nn.Embedding(2, decoder_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=decoder_dim,
            nhead=num_heads,
            dim_feedforward=decoder_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(decoder_dim),
        )
        self.output_heads = nn.ModuleDict(
            {
                modality: nn.Linear(
                    decoder_dim,
                    channels * patch_size * patch_size,
                )
                for modality, channels in output_channels.items()
            }
        )
        self.output_channels = dict(output_channels)

    def _spatial_positions(
        self,
        spatial_shape: tuple[int, int],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        grid_height, grid_width = spatial_shape
        if grid_height <= 0 or grid_width <= 0:
            raise ValueError("spatial_shape values must be positive")
        rows = torch.linspace(-1.0, 1.0, grid_height, device=device, dtype=dtype)
        columns = torch.linspace(-1.0, 1.0, grid_width, device=device, dtype=dtype)
        row_grid, column_grid = torch.meshgrid(rows, columns, indexing="ij")
        return torch.stack((row_grid, column_grid), dim=-1).reshape(1, -1, 2)

    def forward(
        self,
        spatial_tokens: torch.Tensor,
        spatial_mask: torch.Tensor,
        spatial_shape: tuple[int, int],
        modality: str,
        *,
        band_tokens: torch.Tensor | None = None,
        band_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if modality not in self.output_heads:
            raise ValueError(f"unsupported reconstruction modality: {modality}")
        if spatial_tokens.ndim != 3:
            raise ValueError("spatial_tokens must have shape [B, N, D]")
        if spatial_mask.shape != spatial_tokens.shape[:2] or spatial_mask.dtype != torch.bool:
            raise ValueError("spatial_mask must be bool with shape [B, N]")
        grid_height, grid_width = spatial_shape
        if spatial_tokens.shape[1] != grid_height * grid_width:
            raise ValueError("spatial token count does not match spatial_shape")
        modality_id = {"rgb": 0, "msi": 1, "hsi": 2}[modality]
        modality_embedding = self.modality_embedding.weight[modality_id][None, None]
        positions = self._spatial_positions(
            spatial_shape,
            device=spatial_tokens.device,
            dtype=spatial_tokens.dtype,
        )
        decoded_spatial = (
            self.spatial_projection(spatial_tokens)
            + self.position_projection(positions)
            + modality_embedding
            + self.token_type_embedding.weight[0][None, None]
        )
        sequence = decoded_spatial
        sequence_mask = spatial_mask
        if band_tokens is not None:
            if band_mask is None:
                raise ValueError("band_mask is required with band_tokens")
            if band_tokens.ndim != 3 or band_mask.shape != band_tokens.shape[:2]:
                raise ValueError("band tokens and mask must have shapes [B, C, D] and [B, C]")
            if band_mask.dtype != torch.bool or band_tokens.shape[0] != spatial_tokens.shape[0]:
                raise ValueError("band_mask must be bool and share the spatial batch size")
            decoded_bands = (
                self.band_projection(band_tokens)
                + modality_embedding
                + self.token_type_embedding.weight[1][None, None]
            )
            sequence = torch.cat((sequence, decoded_bands), dim=1)
            sequence_mask = torch.cat((sequence_mask, band_mask), dim=1)
        decoded = self.transformer(sequence, src_key_padding_mask=~sequence_mask)
        spatial_output = decoded[:, : spatial_tokens.shape[1]]
        patches = self.output_heads[modality](spatial_output).reshape(
            spatial_tokens.shape[0],
            grid_height,
            grid_width,
            self.output_channels[modality],
            self.patch_size,
            self.patch_size,
        )
        return (
            patches.permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .reshape(
                spatial_tokens.shape[0],
                self.output_channels[modality],
                grid_height * self.patch_size,
                grid_width * self.patch_size,
            )
        )
