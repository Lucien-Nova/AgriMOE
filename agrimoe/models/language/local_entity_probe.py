"""Local-token probes for frozen agricultural visual representations."""

from __future__ import annotations

import torch
from torch import nn


def masked_visual_statistics(
    tokens: torch.Tensor, token_mask: torch.Tensor
) -> torch.Tensor:
    """Concatenate masked token mean, standard deviation, and maximum."""

    if tokens.ndim != 3:
        raise ValueError("visual tokens must have shape [B, T, D]")
    if token_mask.shape != tokens.shape[:2] or token_mask.dtype != torch.bool:
        raise ValueError("token mask must be bool with shape [B, T]")
    if not token_mask.any(dim=1).all():
        raise ValueError("every sample must contain at least one valid visual token")
    mask = token_mask[:, :, None]
    count = mask.sum(dim=1).clamp_min(1)
    mean = tokens.masked_fill(~mask, 0.0).sum(dim=1) / count
    centered = (tokens - mean[:, None, :]).masked_fill(~mask, 0.0)
    variance = centered.float().square().sum(dim=1) / count
    maximum = tokens.float().masked_fill(~mask, -torch.inf).amax(dim=1)
    return torch.cat((mean.float(), variance.sqrt(), maximum), dim=1)


class MaskedGatedAttentionPool(nn.Module):
    """Pool local tokens with several learned, mask-aware attention maps."""

    def __init__(self, token_dim: int, hidden_dim: int, attention_heads: int) -> None:
        super().__init__()
        if min(token_dim, hidden_dim, attention_heads) <= 0:
            raise ValueError("attention-pool dimensions must be positive")
        self.token_dim = token_dim
        self.attention_heads = attention_heads
        self.input_norm = nn.LayerNorm(token_dim)
        self.attention = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, attention_heads),
        )

    @property
    def output_dim(self) -> int:
        return self.token_dim * self.attention_heads

    def forward(
        self, tokens: torch.Tensor, token_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tokens.ndim != 3 or tokens.shape[-1] != self.token_dim:
            raise ValueError("tokens do not match the configured attention pool")
        if token_mask.shape != tokens.shape[:2] or token_mask.dtype != torch.bool:
            raise ValueError("token mask must be bool with shape [B, T]")
        if not token_mask.any(dim=1).all():
            raise ValueError("every sample must contain at least one valid visual token")
        normalized = self.input_norm(tokens.float())
        scores = self.attention(normalized).masked_fill(
            ~token_mask[:, :, None], -torch.inf
        )
        attention = scores.softmax(dim=1)
        pooled = torch.einsum("bth,btd->bhd", attention, normalized)
        return pooled.flatten(1), attention


class LocalEntityBranch(nn.Module):
    """Classify one entity family from global statistics or local token pooling."""

    def __init__(
        self,
        token_dim: int,
        output_dim: int,
        *,
        pooling: str,
        hidden_dim: int,
        attention_hidden_dim: int,
        attention_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if pooling not in {"global", "local", "fused"}:
            raise ValueError("entity pooling must be 'global', 'local', or 'fused'")
        if output_dim <= 0 or hidden_dim <= 0 or not 0 <= dropout < 1:
            raise ValueError("invalid entity-branch dimensions or dropout")
        self.pooling = pooling
        self.local_pool = None
        if pooling == "global":
            pooled_dim = token_dim * 3
        else:
            self.local_pool = MaskedGatedAttentionPool(
                token_dim, attention_hidden_dim, attention_heads
            )
            pooled_dim = self.local_pool.output_dim
            if pooling == "fused":
                pooled_dim += token_dim * 3
        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self, tokens: torch.Tensor, token_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attention = None
        global_statistics = None
        if self.pooling in {"global", "fused"}:
            global_statistics = masked_visual_statistics(tokens, token_mask)
        if self.pooling == "global":
            pooled = global_statistics
        else:
            if self.local_pool is None:
                raise RuntimeError("local entity branch has no attention pool")
            pooled, attention = self.local_pool(tokens, token_mask)
            if global_statistics is not None:
                pooled = torch.cat((global_statistics, pooled), dim=1)
        return self.classifier(pooled), attention


class DualLocalEntityProbe(nn.Module):
    """Use independently pooled visual evidence for crop and disease recognition."""

    def __init__(
        self,
        token_dim: int,
        crop_classes: int,
        disease_classes: int,
        *,
        crop_pooling: str,
        disease_pooling: str,
        pair_classes: int | None = None,
        pair_pooling: str = "fused",
        hidden_dim: int = 256,
        attention_hidden_dim: int = 128,
        attention_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        common = {
            "token_dim": token_dim,
            "hidden_dim": hidden_dim,
            "attention_hidden_dim": attention_hidden_dim,
            "attention_heads": attention_heads,
            "dropout": dropout,
        }
        self.crop = LocalEntityBranch(
            output_dim=crop_classes, pooling=crop_pooling, **common
        )
        self.disease = LocalEntityBranch(
            output_dim=disease_classes, pooling=disease_pooling, **common
        )
        self.pair = None
        if pair_classes is not None:
            self.pair = LocalEntityBranch(
                output_dim=pair_classes, pooling=pair_pooling, **common
            )

    def forward(
        self, tokens: torch.Tensor, token_mask: torch.Tensor
    ) -> dict[str, torch.Tensor | None]:
        crop_logits, crop_attention = self.crop(tokens, token_mask)
        disease_logits, disease_attention = self.disease(tokens, token_mask)
        pair_logits = None
        pair_attention = None
        if self.pair is not None:
            pair_logits, pair_attention = self.pair(tokens, token_mask)
        return {
            "crop_logits": crop_logits,
            "disease_logits": disease_logits,
            "pair_logits": pair_logits,
            "crop_attention": crop_attention,
            "disease_attention": disease_attention,
            "pair_attention": pair_attention,
        }


__all__ = [
    "DualLocalEntityProbe",
    "LocalEntityBranch",
    "MaskedGatedAttentionPool",
    "masked_visual_statistics",
]
