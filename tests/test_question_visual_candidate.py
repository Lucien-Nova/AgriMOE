"""Tests for the standalone frozen-feature question/visual candidate scorer."""

from __future__ import annotations

import pytest
import torch

from agrimoe.models.heads.question_visual_candidate import QuestionVisualCandidateScorer


@pytest.fixture
def inputs() -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(17)
    visual_tokens = torch.randn(2, 4, 5, generator=generator)
    visual_mask = torch.tensor([[True, True, False, True], [True, False, True, True]])
    question_embeddings = torch.randn(2, 7, generator=generator)
    candidate_embeddings = torch.randn(2, 3, 7, generator=generator)
    candidate_mask = torch.tensor([[True, True, False], [True, False, True]])
    return (
        visual_tokens,
        visual_mask,
        question_embeddings,
        candidate_embeddings,
        candidate_mask,
    )


def test_question_only_is_invariant_to_visual_swaps(inputs: tuple[torch.Tensor, ...]) -> None:
    scorer = QuestionVisualCandidateScorer(
        visual_dim=5, text_dim=7, hidden_dim=11, use_visual=False
    )
    visual_tokens, visual_mask, question, candidates, candidate_mask = inputs
    swapped_tokens = torch.randn_like(visual_tokens)
    swapped_mask = ~visual_mask

    original = scorer(visual_tokens, visual_mask, question, candidates, candidate_mask)
    swapped = scorer(swapped_tokens, swapped_mask, question, candidates, candidate_mask)

    assert torch.equal(original, swapped)


def test_visual_logits_respond_to_visual_changes(inputs: tuple[torch.Tensor, ...]) -> None:
    scorer = QuestionVisualCandidateScorer(visual_dim=5, text_dim=7, hidden_dim=11)
    visual_tokens, visual_mask, question, candidates, candidate_mask = inputs
    changed_tokens = visual_tokens.clone()
    changed_tokens[:, 0, 0] += 3.0

    original = scorer(visual_tokens, visual_mask, question, candidates, candidate_mask)
    changed = scorer(changed_tokens, visual_mask, question, candidates, candidate_mask)

    assert not torch.allclose(original, changed)


def test_invalid_candidates_are_masked_as_negative_infinity(
    inputs: tuple[torch.Tensor, ...],
) -> None:
    scorer = QuestionVisualCandidateScorer(visual_dim=5, text_dim=7, hidden_dim=11)
    logits = scorer(*inputs)

    assert logits.dtype is torch.float32
    assert torch.isfinite(logits[inputs[-1]]).all()
    assert torch.isneginf(logits[~inputs[-1]]).all()


def test_batch_and_single_example_calls_match(inputs: tuple[torch.Tensor, ...]) -> None:
    scorer = QuestionVisualCandidateScorer(visual_dim=5, text_dim=7, hidden_dim=11)
    batch_logits = scorer(*inputs)

    for index in range(inputs[0].shape[0]):
        single_inputs = tuple(value[index : index + 1] for value in inputs)
        single_logits = scorer(*single_inputs)
        assert torch.equal(
            torch.isneginf(batch_logits[index : index + 1]), torch.isneginf(single_logits)
        )
        torch.testing.assert_close(
            batch_logits[index : index + 1], single_logits, rtol=1e-5, atol=1e-7
        )


def test_all_parameters_receive_finite_gradients(inputs: tuple[torch.Tensor, ...]) -> None:
    scorer = QuestionVisualCandidateScorer(visual_dim=5, text_dim=7, hidden_dim=11)
    logits = scorer(*inputs)
    loss = logits[inputs[-1]].square().mean()
    loss.backward()

    assert all(parameter.requires_grad for parameter in scorer.parameters())
    for name, parameter in scorer.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_visual_and_question_only_modes_have_identical_parameter_counts() -> None:
    visual = QuestionVisualCandidateScorer(visual_dim=256, text_dim=2048)
    question_only = QuestionVisualCandidateScorer(visual_dim=256, text_dim=2048, use_visual=False)

    assert sum(parameter.numel() for parameter in visual.parameters()) == 664_961
    assert sum(parameter.numel() for parameter in visual.parameters()) == sum(
        parameter.numel() for parameter in question_only.parameters()
    )


@pytest.mark.parametrize(
    ("argument", "replacement"),
    [
        ("visual_tokens", torch.randn(2, 4)),
        ("visual_mask", torch.ones(2, 4)),
        ("question_embeddings", torch.randn(2, 8)),
        ("candidate_embeddings", torch.randn(2, 3, 8)),
        ("candidate_mask", torch.ones(2, 4, dtype=torch.bool)),
    ],
)
def test_shape_and_dtype_rejection(
    inputs: tuple[torch.Tensor, ...], argument: str, replacement: torch.Tensor
) -> None:
    scorer = QuestionVisualCandidateScorer(visual_dim=5, text_dim=7, hidden_dim=11)
    values = list(inputs)
    position = {
        "visual_tokens": 0,
        "visual_mask": 1,
        "question_embeddings": 2,
        "candidate_embeddings": 3,
        "candidate_mask": 4,
    }[argument]
    values[position] = replacement

    with pytest.raises(ValueError):
        scorer(*values)


def test_batch_dimension_rejection(inputs: tuple[torch.Tensor, ...]) -> None:
    scorer = QuestionVisualCandidateScorer(visual_dim=5, text_dim=7, hidden_dim=11)
    values = list(inputs)
    values[2] = values[2][:1]

    with pytest.raises(ValueError, match="same batch"):
        scorer(*values)
