"""Unit tests for the W21 paired visual-utility objective."""

import torch

from scripts.train_uft_r2s_w21_visual_utility import visual_utility_margin


def test_visual_utility_margin_only_backpropagates_through_matched_branch() -> None:
    matched = torch.tensor([0.8, 1.4], requires_grad=True)
    no_visual = torch.tensor([0.7, 1.0], requires_grad=True)

    loss = visual_utility_margin(matched, no_visual, margin=0.01)
    loss.backward()

    assert loss.item() > 0.0
    assert matched.grad is not None
    assert no_visual.grad is None


def test_visual_utility_margin_is_zero_after_margin_is_met() -> None:
    matched = torch.tensor([0.6, 0.8])
    no_visual = torch.tensor([0.8, 1.0])

    loss = visual_utility_margin(matched, no_visual, margin=0.01)

    assert loss.item() == 0.0
