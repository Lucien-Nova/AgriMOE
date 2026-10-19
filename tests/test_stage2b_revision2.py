from __future__ import annotations

import torch
from torch import nn

from agrimoe.data import MultimodalCollator, UnifiedAgriSample
from agrimoe.models.fusion import VisualTokenBatch
from agrimoe.models.language.retention_bridge import (
    RetentionRegularizedOnlineBridge,
    semantic_token_ids,
)


class TinyRetentionTokenizer(nn.Module):
    def __init__(self, direction: tuple[float, float], trainable: bool) -> None:
        super().__init__()
        self.direction = nn.Parameter(torch.tensor(direction), requires_grad=trainable)

    def forward(self, batch) -> VisualTokenBatch:
        size = len(batch.sample_ids)
        tokens = self.direction[None, None].expand(size, 2, -1)
        return VisualTokenBatch(
            tokens=tokens,
            mask=torch.ones(size, 2, dtype=torch.bool, device=tokens.device),
            modality_ids=torch.ones(size, 2, dtype=torch.long, device=tokens.device),
            token_type_ids=torch.zeros(size, 2, dtype=torch.long, device=tokens.device),
            wavelengths=tokens.new_full((size, 2), float("nan")),
        )


class TinyTokenizer:
    all_special_ids = (0,)

    def __len__(self) -> int:
        return 4

    def decode(self, token_ids, **kwargs) -> str:
        del kwargs
        return {0: "<|endoftext|>", 1: "...", 2: "leaf", 3: "叶"}[token_ids[0]]


def make_replay_batch():
    sample = UnifiedAgriSample(
        sample_id="msi-1",
        msi=torch.ones(3, 8, 8),
        wavelengths={"msi": torch.tensor([490.0, 560.0, 665.0])},
    )
    return MultimodalCollator(variable_bands="pad")([sample])


def test_retention_loss_updates_only_student() -> None:
    student = TinyRetentionTokenizer((0.0, 1.0), trainable=True)
    teacher = TinyRetentionTokenizer((1.0, 0.0), trainable=False)
    model = RetentionRegularizedOnlineBridge(
        student,
        nn.Identity(),
        teacher,
        unfrozen_visual_blocks=0,
    )

    loss = model.spectral_retention_loss(make_replay_batch())
    loss.backward()

    assert loss.item() > 0
    assert student.direction.grad is not None
    assert torch.isfinite(student.direction.grad).all()
    assert teacher.direction.grad is None
    assert not any(parameter.requires_grad for parameter in teacher.parameters())


def test_retention_loss_is_zero_for_identical_teacher() -> None:
    student = TinyRetentionTokenizer((1.0, 0.0), trainable=True)
    teacher = TinyRetentionTokenizer((1.0, 0.0), trainable=False)
    model = RetentionRegularizedOnlineBridge(
        student,
        nn.Identity(),
        teacher,
        unfrozen_visual_blocks=0,
    )

    assert torch.allclose(
        model.spectral_retention_loss(make_replay_batch()),
        torch.tensor(0.0),
        atol=1e-7,
    )


def test_semantic_token_filter_excludes_special_and_punctuation() -> None:
    assert semantic_token_ids(TinyTokenizer()) == (2, 3)

