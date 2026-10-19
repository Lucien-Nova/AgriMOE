"""Visual-token projection and modality identity injection for Stage 2."""

from __future__ import annotations

import torch
from torch import nn


class MultimodalProjector(nn.Module):
    """Project Stage 1 tokens into Query-Former space and add modality embeddings."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_modalities: int = 3,
        num_token_types: int = 2,
    ) -> None:
        super().__init__()
        if min(input_dim, hidden_dim, num_modalities, num_token_types) <= 0:
            raise ValueError("projector dimensions must be positive")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_modalities = num_modalities
        self.projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.modality_embedding = nn.Embedding(num_modalities, hidden_dim)
        self.token_type_embedding = nn.Embedding(num_token_types, hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor,
        modality_ids: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if visual_tokens.ndim != 3 or visual_tokens.shape[-1] != self.input_dim:
            raise ValueError("visual_tokens must have shape [B, N, input_dim]")
        if visual_mask.shape != visual_tokens.shape[:2] or visual_mask.dtype != torch.bool:
            raise ValueError("visual_mask must be bool with shape [B, N]")
        projected = self.projection(visual_tokens)
        if modality_ids is not None:
            if modality_ids.shape != visual_mask.shape or modality_ids.dtype != torch.long:
                raise ValueError("modality_ids must be long with shape [B, N]")
            valid_ids = modality_ids[visual_mask]
            invalid_ids = valid_ids.numel() and (
                valid_ids.min() < 0 or valid_ids.max() >= self.num_modalities
            )
            if invalid_ids:
                raise ValueError("valid modality IDs are outside the configured range")
            # Padding IDs may be -1; clamp only for lookup and zero them with visual_mask later.
            projected = projected + self.modality_embedding(modality_ids.clamp(min=0))
        if token_type_ids is not None:
            if token_type_ids.shape != visual_mask.shape or token_type_ids.dtype != torch.long:
                raise ValueError("token_type_ids must be long with shape [B, N]")
            valid_types = token_type_ids[visual_mask]
            invalid_types = valid_types.numel() and (
                valid_types.min() < 0
                or valid_types.max() >= self.token_type_embedding.num_embeddings
            )
            if invalid_types:
                raise ValueError("valid token type IDs are outside the configured range")
            projected = projected + self.token_type_embedding(token_type_ids.clamp(min=0))
        return self.output_norm(projected).masked_fill(~visual_mask[:, :, None], 0.0)
