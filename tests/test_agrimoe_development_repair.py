from types import SimpleNamespace

import pytest
import torch
from torch import nn

from agrimoe.data import AgriculturalSemantics, Stage2Sample, VisionLanguageSample
from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
from agrimoe.models.moe.semantic_revision2 import (
    Revision2SemanticMoEConfig,
    Revision2SemanticRouter,
)
from scripts.agrimoe_development_repair import (
    left_pad_generation,
    repaired_language_inputs,
    sanitize_sample,
)


def fixture_bridge():
    embedding = nn.Embedding(20, 3)
    return SimpleNamespace(
        language_model=SimpleNamespace(get_input_embeddings=lambda: embedding),
        use_vision_boundaries=False,
        _prompt_ids=lambda question: [1] * len(question),
        tokenizer=SimpleNamespace(eos_token_id=2, encode=lambda *args, **kwargs: [3]),
        max_answer_tokens=16,
        max_sequence_tokens=128,
    )


def test_actual_original_packing_ends_short_prefix_at_padding():
    bridge = fixture_bridge()
    visual = torch.ones(2, 1, 3)
    query_mask = torch.ones(2, 1, dtype=torch.bool)
    args = (visual, query_mask, ("a", "longer"), None)
    original, mask, _ = QwenVisionLanguageBridge._language_inputs(bridge, *args)
    assert mask[0, -1] == 0
    repaired, fixed_mask, labels = repaired_language_inputs(bridge, *args)
    assert fixed_mask[:, -1].eq(1).all()
    assert torch.equal(repaired[0][fixed_mask[0].bool()], original[0][mask[0].bool()])
    assert labels is None


def test_training_inputs_and_labels_are_unchanged():
    bridge = fixture_bridge()
    args = (torch.ones(2, 1, 3), torch.ones(2, 1, dtype=torch.bool), ("a", "long"), ("x", "y"))
    original = QwenVisionLanguageBridge._language_inputs(bridge, *args)
    revised = repaired_language_inputs(bridge, *args)
    assert all(torch.equal(left, right) for left, right in zip(original, revised))


def test_empty_prefix_rejected():
    with pytest.raises(ValueError, match="Empty"):
        left_pad_generation(torch.zeros(1, 2, 3), torch.zeros(1, 2))


def test_semantic_progress_is_not_restored_by_state_dict():
    config = Revision2SemanticMoEConfig(
        hidden_size=8,
        num_tasks=3,
        num_concepts=5,
        num_modalities=3,
        condition_dim=4,
        visual_feature_dim=6,
    )
    original = Revision2SemanticRouter(config)
    original.set_semantic_progress(1.0)
    loaded = Revision2SemanticRouter(config)
    loaded.load_state_dict(original.state_dict())
    assert loaded.semantic_progress == 0.0
    loaded.set_semantic_progress(1.0)
    assert loaded.semantic_progress == original.semantic_progress


def test_sanitize_removes_target_concepts_without_mutating_source():
    sample = VisionLanguageSample(
        Stage2Sample(
            "fixture",
            torch.ones(1, 256),
            torch.zeros(1, dtype=torch.long),
            AgriculturalSemantics(task_id=0, crop=("tomato",), disease=("blight",)),
        ),
        "What crop is shown?",
        "tomato",
        "short",
    )
    sanitized = sanitize_sample(sample)
    assert sanitized.stage2.semantics.crop is None
    assert sanitized.stage2.semantics.disease is None
    assert sanitized.answer == sample.answer
    assert sample.stage2.semantics.crop == ("tomato",)
    assert "tomato" not in sanitized.question
