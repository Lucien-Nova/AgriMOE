"""Online visual-token wrapper for Stage 2B joint DOFA and language-bridge training."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from agrimoe.data import OnlineVisionLanguageBatch, Stage2Batch, VisionLanguageBatch


class OnlineVisionLanguageBridge(nn.Module):
    """Encode raw images online and delegate language losses to the established Qwen bridge."""

    def __init__(
        self,
        visual_tokenizer: nn.Module,
        bridge: nn.Module,
        *,
        unfrozen_visual_blocks: int,
        rgb_adapter: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if unfrozen_visual_blocks < 0:
            raise ValueError("unfrozen_visual_blocks must be non-negative")
        self.visual_tokenizer = visual_tokenizer
        self.bridge = bridge
        self.unfrozen_visual_blocks = unfrozen_visual_blocks
        self.rgb_adapter = rgb_adapter

    @property
    def visual_trainable(self) -> bool:
        return any(parameter.requires_grad for parameter in self.visual_tokenizer.parameters())

    @property
    def stage2_model(self) -> nn.Module:
        return self.bridge.stage2_model

    def train(self, mode: bool = True) -> OnlineVisionLanguageBridge:
        super().train(mode)
        if mode and self.unfrozen_visual_blocks:
            # Only the registered final blocks and alignment projection may use train behavior.
            backbone = self.visual_tokenizer.visual_encoder.backbone
            backbone.patch_embed.eval()
            for block in backbone.blocks[: -self.unfrozen_visual_blocks]:
                block.eval()
            self.visual_tokenizer.band_tokenizer.eval()
        return self

    def encode_batch(self, batch: OnlineVisionLanguageBatch) -> VisionLanguageBatch:
        """Create differentiable Stage 2 tokens from raw images and reviewed semantics."""

        visual_gradients = torch.is_grad_enabled() and self.visual_trainable
        with torch.set_grad_enabled(visual_gradients):
            visual = self.visual_tokenizer(batch.images)
            visual_tokens = visual.tokens
            if self.rgb_adapter is not None:
                # Preserve the accepted Stage 2B RGB residual adapter after returning online.
                rgb_mask = visual.mask & (visual.modality_ids == 0)
                visual_tokens = self.rgb_adapter(visual_tokens, rgb_mask)
        semantics = batch.semantics
        stage2 = Stage2Batch(
            visual_tokens=visual_tokens,
            visual_mask=visual.mask,
            modality_ids=visual.modality_ids,
            task_ids=semantics.task_ids,
            task_mask=semantics.task_mask,
            task_descriptions=semantics.task_descriptions,
            concept_targets=semantics.concept_targets,
            concept_mask=semantics.concept_mask,
            text_embeddings=batch.text_embeddings,
            text_mask=torch.ones(
                len(batch.sample_ids), dtype=torch.bool, device=visual.tokens.device
            ),
            sample_ids=batch.sample_ids,
            pair_ids=batch.pair_ids,
            vocabulary_version=semantics.vocabulary_version,
            token_type_ids=visual.token_type_ids,
            token_wavelengths=visual.wavelengths,
        )
        return VisionLanguageBatch(stage2, batch.questions, batch.answers)

    def forward(self, batch: OnlineVisionLanguageBatch) -> dict[str, Any]:
        return self.bridge(self.encode_batch(batch))

    def generate(
        self,
        batch: OnlineVisionLanguageBatch,
        max_new_tokens: int = 64,
        min_new_tokens: int = 2,
    ) -> list[str]:
        return self.bridge.generate(
            self.encode_batch(batch),
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
        )
