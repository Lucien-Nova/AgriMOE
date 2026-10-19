"""Parameter-efficient residual adapters for the final DOFA Transformer blocks."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ZeroInitializedBlockAdapter(nn.Module):
    """Add a bottleneck residual whose initial mapping is exactly the identity."""

    def __init__(self, feature_dim: int, rank: int, dropout: float = 0.0) -> None:
        super().__init__()
        if min(feature_dim, rank) <= 0 or not 0 <= dropout < 1:
            raise ValueError("invalid DOFA block-adapter dimensions or dropout")
        self.norm = nn.LayerNorm(feature_dim)
        self.down = nn.Linear(feature_dim, rank, bias=False)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(rank, feature_dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        residual = self.up(self.dropout(self.activation(self.down(self.norm(tokens)))))
        return tokens + residual


class DOFATopBlockAdapterEncoder(nn.Module):
    """Freeze DOFA and insert trainable residual adapters after its final blocks."""

    def __init__(
        self,
        encoder: nn.Module,
        *,
        adapted_blocks: int = 2,
        rank: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        backbone = encoder.backbone
        block_count = len(backbone.blocks)
        if adapted_blocks <= 0 or adapted_blocks > block_count:
            raise ValueError(f"adapted_blocks must be in [1, {block_count}]")
        feature_dim = int(backbone.pos_embed.shape[-1])
        self.encoder = encoder
        self.encoder.requires_grad_(False).eval()
        self.first_adapted_block = block_count - adapted_blocks
        self.adapters = nn.ModuleList(
            ZeroInitializedBlockAdapter(feature_dim, rank, dropout) for _ in range(adapted_blocks)
        )

    @property
    def backbone(self) -> nn.Module:
        return self.encoder.backbone

    @property
    def image_size(self) -> int:
        return int(self.encoder.image_size)

    def train(self, mode: bool = True) -> DOFATopBlockAdapterEncoder:
        super().train(mode)
        # The pretrained encoder remains deterministic even while adapters train.
        self.encoder.eval()
        return self

    def encode_prefix(
        self,
        images: torch.Tensor,
        wavelengths: torch.Tensor,
        band_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the frozen dynamic patch embed and blocks before the first adapter."""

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
        prefixes = []
        for sample_index in range(batch_size):
            valid = ~band_padding_mask[sample_index]
            sample_wavelengths = self.encoder.normalize_wavelengths(
                wavelengths[sample_index, valid]
            )
            patch_tokens, _ = self.backbone.patch_embed(
                resized[sample_index : sample_index + 1, valid], sample_wavelengths
            )
            patch_tokens = patch_tokens + self.backbone.pos_embed[:, 1:, :]
            cls_token = self.backbone.cls_token + self.backbone.pos_embed[:, :1, :]
            tokens = torch.cat((cls_token.expand(1, -1, -1), patch_tokens), dim=1)
            for block in self.backbone.blocks[: self.first_adapted_block]:
                tokens = block(tokens)
            prefixes.append(tokens)
        return torch.cat(prefixes)

    def forward_from_prefix(self, prefix_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the frozen DOFA tail and trainable adapters from cached prefix tokens."""

        if prefix_tokens.ndim != 3 or prefix_tokens.shape[-1] != self.backbone.pos_embed.shape[-1]:
            raise ValueError("DOFA prefix tokens have an incompatible shape")
        tokens = prefix_tokens
        tail_blocks = self.backbone.blocks[self.first_adapted_block :]
        for block, adapter in zip(tail_blocks, self.adapters):
            tokens = adapter(block(tokens))
        # Match the official adapter's operation order exactly for zero-init identity.
        spatial_tokens = self.backbone.norm(tokens[:, 1:, :])
        token_mask = torch.ones(
            spatial_tokens.shape[:2], dtype=torch.bool, device=spatial_tokens.device
        )
        return {
            "tokens": spatial_tokens,
            "pooled": spatial_tokens.mean(dim=1),
            "token_mask": token_mask,
        }

    def forward(
        self,
        images: torch.Tensor,
        wavelengths: torch.Tensor,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        prefix = self.encode_prefix(images, wavelengths, band_padding_mask)
        return self.forward_from_prefix(prefix)


__all__ = ["DOFATopBlockAdapterEncoder", "ZeroInitializedBlockAdapter"]
