from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    OnlineVisionLanguageCollator,
    OnlineVisionLanguageSample,
    UnifiedAgriSample,
)
from agrimoe.models.fusion import VisualTokenBatch
from agrimoe.models.language import OnlineVisionLanguageBridge
from scripts.evaluate_stage2b_spectral_retention import retention_checks


class TinyVisualTokenizer(nn.Module):
    def __init__(self, trainable: bool) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0), requires_grad=trainable)

    def forward(self, batch) -> VisualTokenBatch:
        rgb = batch.modalities["rgb"]
        pooled = rgb.mean(dim=(-1, -2)).mean(dim=1, keepdim=True) * self.scale
        tokens = pooled[:, :, None].expand(-1, 1, 4)
        size = len(batch.sample_ids)
        return VisualTokenBatch(
            tokens=tokens,
            mask=torch.ones(size, 1, dtype=torch.bool),
            modality_ids=torch.zeros(size, 1, dtype=torch.long),
            token_type_ids=torch.zeros(size, 1, dtype=torch.long),
            wavelengths=tokens.new_full((size, 1), float("nan")),
        )


class TinyBridge(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stage2_model = nn.Identity()

    def forward(self, batch) -> dict[str, torch.Tensor | None]:
        loss = batch.stage2.visual_tokens.square().mean()
        return {
            "loss": loss,
            "language_loss": loss,
            "stage2_loss": loss,
            "moe_loss": loss * 0,
            "moe_diagnostics": None,
        }


def make_batch() -> object:
    vocabulary = ConceptVocabulary.load("configs/concepts/agri_vqa_unified_v1.json")
    sample = OnlineVisionLanguageSample(
        image=UnifiedAgriSample(sample_id="image-1", rgb=torch.ones(3, 8, 8)),
        semantics=AgriculturalSemantics(task_id=0, task_description="description"),
        text_embedding=torch.ones(2048),
        question="What is visible?",
        answer="A healthy leaf.",
        sample_id="sample-1",
        pair_id="image-1",
        dataset="CDDM",
        task_id=0,
    )
    return OnlineVisionLanguageCollator(vocabulary)([sample])


def test_online_bridge_propagates_joint_visual_gradients() -> None:
    tokenizer = TinyVisualTokenizer(trainable=True)
    model = OnlineVisionLanguageBridge(tokenizer, TinyBridge(), unfrozen_visual_blocks=0)

    model(make_batch())["loss"].backward()

    assert tokenizer.scale.grad is not None
    assert torch.isfinite(tokenizer.scale.grad)


def test_online_bridge_detaches_frozen_visual_tokens() -> None:
    tokenizer = TinyVisualTokenizer(trainable=False)
    model = OnlineVisionLanguageBridge(tokenizer, TinyBridge(), unfrozen_visual_blocks=0)

    output = model.encode_batch(make_batch())

    assert not output.stage2.visual_tokens.requires_grad


def test_online_sample_rejects_empty_supervision(tmp_path: Path) -> None:
    del tmp_path
    try:
        OnlineVisionLanguageSample(
            image=UnifiedAgriSample(sample_id="image-1", rgb=torch.ones(3, 8, 8)),
            semantics=AgriculturalSemantics(task_id=0),
            text_embedding=torch.ones(4),
            question="",
            answer="answer",
            sample_id="sample-1",
            pair_id=None,
            dataset="CDDM",
            task_id=0,
        )
    except ValueError as error:
        assert "non-empty" in str(error)
    else:
        raise AssertionError("empty online supervision was accepted")


def test_spectral_retention_gate_requires_both_modalities_and_alignment() -> None:
    bigearthnet = {
        "representation_cosine": {"1": {"mean": 0.99}},
        "paired_rgb_msi_alignment": {"adapted_minus_baseline": -0.01},
    }
    honghu = {"representation_cosine": {"2": {"mean": 0.985}}}

    checks = retention_checks(bigearthnet, honghu, 0.98, 0.05)

    assert all(checks.values())
    honghu["representation_cosine"]["2"]["mean"] = 0.90
    assert not retention_checks(bigearthnet, honghu, 0.98, 0.05)[
        "hsi_representation_retained"
    ]
