import pytest
import torch

from scripts.evaluate_w24_v7_whu_balanced_probe import inverse_frequency_class_weights


def test_inverse_frequency_weights_equalize_total_class_mass() -> None:
    targets = torch.tensor([0, 0, 0, 0, 1, 1, 2])
    weights = inverse_frequency_class_weights(targets, 3)
    counts = torch.bincount(targets, minlength=3)
    assert torch.allclose(weights * counts, torch.full((3,), len(targets) / 3))


def test_inverse_frequency_weights_reject_missing_train_class() -> None:
    with pytest.raises(ValueError, match="every registered class"):
        inverse_frequency_class_weights(torch.tensor([0, 0, 2]), 3)
