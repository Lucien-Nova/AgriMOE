"""Stage 2B Revision 2 bridge with spectral representation retention."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional

from agrimoe.data import MultimodalBatch

from .online_bridge import OnlineVisionLanguageBridge


def semantic_token_ids(tokenizer: Any) -> tuple[int, ...]:
    """Return non-special token IDs whose decoded text contains semantic characters."""

    special_ids = {int(token_id) for token_id in tokenizer.all_special_ids}
    allowed = []
    for token_id in range(len(tokenizer)):
        if token_id in special_ids:
            continue
        decoded = tokenizer.decode(
            [token_id],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if any(character.isalnum() for character in decoded):
            allowed.append(token_id)
    if not allowed:
        raise ValueError("tokenizer contains no decodable alphanumeric token")
    return tuple(allowed)


class RetentionRegularizedOnlineBridge(OnlineVisionLanguageBridge):
    """Compare trainable visual tokens against a frozen Stage 1 teacher."""

    def __init__(
        self,
        visual_tokenizer: nn.Module,
        bridge: nn.Module,
        retention_teacher: nn.Module | None,
        *,
        unfrozen_visual_blocks: int,
    ) -> None:
        super().__init__(
            visual_tokenizer,
            bridge,
            unfrozen_visual_blocks=unfrozen_visual_blocks,
        )
        self.retention_teacher = retention_teacher
        if retention_teacher is not None:
            retention_teacher.eval()
            for parameter in retention_teacher.parameters():
                parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> RetentionRegularizedOnlineBridge:
        super().train(mode)
        if self.retention_teacher is not None:
            # The teacher is immutable even while the student and language bridge train.
            self.retention_teacher.eval()
        return self

    @staticmethod
    def _spatial_mask(tokens: Any) -> torch.Tensor:
        if tokens.token_type_ids is None:
            raise ValueError("retention tokens require token-type metadata")
        mask = tokens.mask & (tokens.token_type_ids == 0)
        if not mask.any(dim=1).all():
            raise ValueError("every replay sample requires spatial visual tokens")
        return mask

    @staticmethod
    def _masked_pool(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(values.dtype)
        return (values * weights[:, :, None]).sum(dim=1) / weights.sum(
            dim=1, keepdim=True
        )

    def spectral_retention_loss(self, batch: MultimodalBatch) -> torch.Tensor:
        """Preserve token-level and pooled Stage 1 geometry on MSI/HSI Train replay."""

        if self.retention_teacher is None:
            raise RuntimeError("spectral retention loss requires a frozen teacher")
        student = self.visual_tokenizer(batch)
        with torch.no_grad():
            teacher = self.retention_teacher(batch)
        if student.tokens.shape != teacher.tokens.shape:
            raise ValueError("student and teacher retention token shapes differ")
        student_mask = self._spatial_mask(student)
        teacher_mask = self._spatial_mask(teacher)
        if not torch.equal(student_mask, teacher_mask):
            raise ValueError("student and teacher retention masks differ")

        student_values = student.tokens.float()
        teacher_values = teacher.tokens.float()
        token_cosine = functional.cosine_similarity(
            student_values, teacher_values, dim=-1
        )
        token_loss = ((1.0 - token_cosine) * student_mask).sum() / student_mask.sum()
        student_pooled = self._masked_pool(student_values, student_mask)
        teacher_pooled = self._masked_pool(teacher_values, teacher_mask)
        pooled_loss = (
            1.0 - functional.cosine_similarity(student_pooled, teacher_pooled, dim=-1)
        ).mean()
        loss = 0.5 * (token_loss + pooled_loss)
        if not torch.isfinite(loss):
            raise FloatingPointError("spectral retention loss is non-finite")
        return loss

