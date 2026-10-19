"""RGB-only residual adaptation over an immutable multimodal visual tokenizer."""

from __future__ import annotations

import torch
from torch import nn

from agrimoe.data import MultimodalBatch
from agrimoe.models.fusion import VisualTokenBatch


class RGBResidualTokenAdapter(nn.Module):
    """Apply a zero-initialized bottleneck residual only to valid RGB tokens."""

    def __init__(
        self,
        feature_dim: int,
        bottleneck_dim: int,
        *,
        residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if min(feature_dim, bottleneck_dim) <= 0 or residual_scale <= 0:
            raise ValueError("adapter dimensions and residual scale must be positive")
        self.feature_dim = feature_dim
        self.bottleneck_dim = bottleneck_dim
        self.residual_scale = residual_scale
        self.norm = nn.LayerNorm(feature_dim)
        self.down = nn.Linear(feature_dim, bottleneck_dim)
        self.activation = nn.GELU()
        self.up = nn.Linear(bottleneck_dim, feature_dim)
        # A zero output projection makes the initial adapter an exact identity map.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, tokens: torch.Tensor, rgb_mask: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.shape[-1] != self.feature_dim:
            raise ValueError("adapter tokens must have shape [B, T, feature_dim]")
        if rgb_mask.shape != tokens.shape[:2] or rgb_mask.dtype != torch.bool:
            raise ValueError("RGB mask must be bool with shape [B, T]")
        residual = self.up(self.activation(self.down(self.norm(tokens))))
        adapted = tokens + self.residual_scale * residual.to(tokens.dtype)
        # torch.where preserves MSI, HSI, and padding token values exactly.
        return torch.where(rgb_mask[:, :, None], adapted, tokens)


class ModalityIsolatedVisualTokenizer(nn.Module):
    """Keep the shared Stage 1 tokenizer frozen and adapt only its RGB token stream."""

    RGB_MODALITY_ID = 0

    def __init__(
        self,
        shared_tokenizer: nn.Module,
        rgb_adapter: RGBResidualTokenAdapter,
        *,
        adapter_trainable: bool = True,
    ) -> None:
        super().__init__()
        self.shared_tokenizer = shared_tokenizer
        self.rgb_adapter = rgb_adapter
        for parameter in self.shared_tokenizer.parameters():
            parameter.requires_grad_(False)
        if not adapter_trainable:
            for parameter in self.rgb_adapter.parameters():
                parameter.requires_grad_(False)
        self.shared_tokenizer.eval()

    def train(self, mode: bool = True) -> ModalityIsolatedVisualTokenizer:
        super().train(mode)
        # Shared DOFA, band tokens, and alignment remain deterministic in every arm.
        self.shared_tokenizer.eval()
        return self

    def forward(self, batch: MultimodalBatch) -> VisualTokenBatch:
        with torch.no_grad():
            visual = self.shared_tokenizer(batch)
        rgb_mask = visual.mask & (visual.modality_ids == self.RGB_MODALITY_ID)
        tokens = self.rgb_adapter(visual.tokens, rgb_mask)
        return VisualTokenBatch(
            tokens=tokens,
            mask=visual.mask,
            modality_ids=visual.modality_ids,
            token_type_ids=visual.token_type_ids,
            wavelengths=visual.wavelengths,
            wavelength_mask=visual.wavelength_mask,
        )
