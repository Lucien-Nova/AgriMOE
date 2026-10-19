from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    Stage2Sample,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.models.language.qwen_bridge import (
    QwenVisionLanguageBridge,
    RequireAlphanumericFirstToken,
    per_sample_causal_language_loss,
)
from agrimoe.trainers.vision_language_trainer import (
    answer_token_f1,
    has_alphanumeric_text,
    normalized_exact_match,
)


def test_vision_language_collator_preserves_text_and_stage2_masks() -> None:
    vocabulary = ConceptVocabulary.load("configs/concepts/agriculture_v1.json")
    stage2 = Stage2Sample(
        sample_id="sample",
        visual_tokens=torch.randn(3, 8),
        modality_ids=torch.zeros(3, dtype=torch.long),
        semantics=AgriculturalSemantics(task_id=0, crop=("wheat",)),
        text_embedding=torch.randn(6),
    )
    batch = VisionLanguageCollator(vocabulary)(
        [VisionLanguageSample(stage2, "What is shown?", "A wheat leaf.")]
    )
    assert batch.questions == ("What is shown?",)
    assert batch.answers == ("A wheat leaf.",)
    assert batch.stage2.visual_mask.tolist() == [[True, True, True]]


def test_generation_metrics_normalize_case_and_token_overlap() -> None:
    assert normalized_exact_match("Early blight!", "early blight") == 1.0
    assert answer_token_f1("tomato early blight", "early blight") == 0.8
    assert answer_token_f1("rust", "healthy") == 0.0
    assert has_alphanumeric_text("，这是番茄。")
    assert not has_alphanumeric_text("，、。")


def test_per_sample_language_loss_ignores_prompt_and_padding_tokens() -> None:
    logits = torch.zeros(2, 4, 3)
    labels = torch.tensor([[-100, 0, 1, -100], [-100, 2, -100, -100]])
    # Causal shift scores labels at positions 1..S-1 from logits at positions 0..S-2.
    logits[0, 0, 0] = 4.0
    logits[0, 1, 1] = 4.0
    logits[1, 0, 2] = 1.0

    losses = per_sample_causal_language_loss(logits, labels)

    assert losses.shape == (2,)
    assert losses[0] < losses[1]


def test_generation_processor_requires_semantic_first_token_only() -> None:
    processor = RequireAlphanumericFirstToken((1, 3))
    scores = torch.zeros(2, 5)

    first = processor(torch.zeros(2, 1, dtype=torch.long), scores.clone())
    second = processor(torch.zeros(2, 2, dtype=torch.long), scores.clone())

    assert torch.isneginf(first[:, [0, 2, 4]]).all()
    assert first[:, [1, 3]].eq(0).all()
    assert second.eq(0).all()


class _CandidateStage2(nn.Module):
    def forward(self, stage2: object) -> dict[str, dict[str, torch.Tensor]]:
        del stage2
        return {
            "predictions": {
                "visual_queries": torch.tensor([[[2.0]], [[1.0]]]),
                "query_mask": torch.ones(2, 1, dtype=torch.bool),
            }
        }


class _CandidateLanguageModel(nn.Module):
    def forward(
        self,
        *,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        use_cache: bool,
    ) -> SimpleNamespace:
        del attention_mask, use_cache
        logits = torch.zeros(inputs_embeds.shape[0], 3, 4)
        preferred = inputs_embeds[:, 0, 0].long()
        logits[torch.arange(len(logits)), 0, preferred] = 6.0
        logits[torch.arange(len(logits)), 2, preferred] = 6.0
        logits[:, 1, 3] = 6.0
        return SimpleNamespace(logits=logits)


class _CandidateTokenizer:
    def encode(self, candidate: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return {"A": [1], "B": [2], "many": [1, 2]}[candidate]


class _CandidateBridge(QwenVisionLanguageBridge):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.stage2_model = _CandidateStage2()
        self.language_model = _CandidateLanguageModel()
        self.tokenizer = _CandidateTokenizer()
        self.moe_controller = None

    def _prepare_visual_prefix(
        self, predictions: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return predictions["visual_queries"], predictions["query_mask"]

    def _language_inputs(
        self,
        visual_queries: torch.Tensor,
        query_mask: torch.Tensor,
        questions: tuple[str, ...],
        answers: tuple[str, ...] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        del query_mask
        if answers is None:
            inputs = torch.zeros(len(questions), 3, 1)
            inputs[:, 0, 0] = visual_queries[:, 0, 0]
            return inputs, torch.ones(len(questions), 3, dtype=torch.long), None
        candidate_ids = torch.tensor([{"A": 1, "B": 2}[answer] for answer in answers])
        inputs = torch.zeros(len(answers), 3, 1)
        inputs[:, 0, 0] = visual_queries[:, 0, 0]
        labels = torch.full((len(answers), 3), -100, dtype=torch.long)
        labels[:, 1] = candidate_ids
        labels[:, 2] = 3
        return inputs, torch.ones_like(labels), labels


def test_candidate_answer_scores_rank_each_samples_valid_answers() -> None:
    bridge = _CandidateBridge()
    batch = SimpleNamespace(stage2=object(), questions=("first", "second"))

    scores = bridge.score_candidate_answers(batch, (("A", "B"), ("A",)))

    assert scores[0][1] > scores[0][0]
    assert len(scores[1]) == 1


def test_candidate_first_token_scores_require_single_tokens_and_rank_per_sample() -> None:
    bridge = _CandidateBridge()
    batch = SimpleNamespace(stage2=object(), questions=("first", "second"))

    scores = bridge.score_candidate_first_tokens(batch, (("A", "B"), ("A", "B")))

    assert scores[0][1] > scores[0][0]
    assert scores[1][0] > scores[1][1]
    with pytest.raises(ValueError, match="exactly one token"):
        bridge.score_candidate_first_tokens(batch, (("many",), ("A",)))


def test_candidate_answer_scores_validate_batch_and_nonempty_groups() -> None:
    bridge = _CandidateBridge()
    batch = SimpleNamespace(stage2=object(), questions=("only",))

    with pytest.raises(ValueError, match="match the vision-language batch size"):
        bridge.score_candidate_answers(batch, ())
    with pytest.raises(ValueError, match="at least one answer candidate"):
        bridge.score_candidate_answers(batch, ((),))
