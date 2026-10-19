from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from agrimoe.data import AgriculturalSemantics, VisionLanguageSample
from scripts.w35_training_alignment import (
    MODE_WEIGHTS,
    align_target,
    contracted_sample,
    majority_train_surfaces,
    preserve_prompted_sample,
    supervised_content_length,
    token_loss_parts,
    weighted_objective,
)


@dataclass(frozen=True)
class FakeStage:
    semantics: AgriculturalSemantics


@pytest.mark.parametrize("mode", list(MODE_WEIGHTS))
def test_prompt_wrapper_preserves_all_contract_fields(mode):
    sample = VisionLanguageSample(
        FakeStage(AgriculturalSemantics(task_id=1)),
        "Q?",
        "A",
        answer_mode=mode,
        options=("yes", "no"),
        valid_letters=("A", "B"),
    )
    result = preserve_prompted_sample(sample, "Only answer.")
    assert result.answer_mode == mode
    assert result.options == sample.options and result.valid_letters == sample.valid_letters
    assert result.answer == sample.answer and result.stage2 is sample.stage2
    assert preserve_prompted_sample(result, "Only answer.") == result


def test_source_contract_reconstructed_once():
    stage = FakeStage(AgriculturalSemantics(task_id=1, task_description="identify"))
    sample = VisionLanguageSample(stage, "Old Q plus extra task instruction", "a")
    c = SimpleNamespace(
        question="Original Q?",
        answer_mode="choice",
        options=("yes", "no"),
        valid_letters=("A", "B"),
    )
    result = contracted_sample(sample, c)
    assert result.answer_mode == "choice" and result.answer == "A"
    assert result.options == c.options and result.valid_letters == c.valid_letters
    assert "Old Q" not in result.question
    assert result.question.count("Original Q?") == 1


def test_fit_only_surface_majority_and_no_oracle():
    assert majority_train_surfaces(("yes", "no"), ["Yes", "Yes", "yes", "No"]) == ("Yes", "No")
    assert majority_train_surfaces(("yes", "no"), ["yes", "Yes"]) == ("Yes", "no")
    assert align_target("YES", ("Yes", "No")) == "Yes"
    assert align_target("unknown", ("Yes", "No")) == "unknown"
    with pytest.raises(ValueError):
        majority_train_surfaces(("yes", "Yes"), [])


@pytest.mark.parametrize("mode", list(MODE_WEIGHTS))
def test_weights_reach_gradients_and_logging_matches_backward(mode):
    logits = torch.randn(1, 5, 8, requires_grad=True)
    parts = token_loss_parts(logits, torch.tensor([[-100, -100, 2, 3, 7]]), 7)
    assert torch.allclose(parts["gold_ce"], (2 * parts["content_ce"] + parts["eos_ce"]) / 3)
    loss, audit = weighted_objective(
        parts,
        mode=mode,
        stage2_loss=torch.tensor(0.2),
        moe_loss=torch.tensor(0.1),
        auxiliary_weight=0.5,
        ranking_loss=torch.tensor(0.3),
        gold_ce_weight=1.0,
        ranking_weight=0.2,
        has_candidates=True,
    )
    expected = MODE_WEIGHTS[mode] * (parts["gold_ce"] + 0.06 + 0.1 + 0.1)
    assert torch.allclose(loss, expected)
    assert audit["optimized_total"] == float(loss.detach())
    grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    base_grad = torch.autograd.grad(parts["gold_ce"], logits)[0]
    assert torch.allclose(grad, base_grad * MODE_WEIGHTS[mode], atol=1e-7)


@pytest.mark.parametrize("labels", [[-100, 7], [-100, 2, 3], [-100, 2, -100, 7]])
def test_malformed_loss_labels_fail(labels):
    with pytest.raises(ValueError):
        token_loss_parts(torch.zeros(1, len(labels), 8), torch.tensor([labels]), 7)


def test_native_generation_prefix_is_explicit_and_structured_never_truncated():
    assert supervised_content_length([1] * 129, "generation", 7) == 128
    assert supervised_content_length([1] * 128, "short", 7) == 128
    for mode in ["short", "choice", "numeric", "numeric_range"]:
        with pytest.raises(ValueError):
            supervised_content_length([1] * 129, mode, 7)
    for ids in [[], [1, 7], [7] * 130]:
        with pytest.raises(ValueError):
            supervised_content_length(ids, "generation", 7)
