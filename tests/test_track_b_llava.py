from __future__ import annotations

import pytest
import torch

from agrimoe.trainers.track_b_llava import (
    llava_expanded_length,
    track_b_learning_rates,
)


def test_llava_expanded_length_replaces_one_placeholder_with_patches() -> None:
    input_ids = torch.tensor([1, 7, -200, 8, 2])

    assert llava_expanded_length(
        input_ids, image_token_index=-200, vision_token_count=576
    ) == 580


def test_llava_expanded_length_rejects_missing_or_duplicate_images() -> None:
    with pytest.raises(ValueError, match="one image token"):
        llava_expanded_length(
            torch.tensor([1, 2]), image_token_index=-200, vision_token_count=576
        )
    with pytest.raises(ValueError, match="one image token"):
        llava_expanded_length(
            torch.tensor([-200, -200]),
            image_token_index=-200,
            vision_token_count=576,
        )


def test_llava_scheduler_matches_frozen_phase_boundary() -> None:
    kwargs = {
        "warmup_updates": 38,
        "first_epoch_updates": 188,
        "warmup_bridge_learning_rate": 2e-5,
        "adaptation_learning_rate": 1e-5,
    }

    assert track_b_learning_rates(1, **kwargs) == (2e-5 / 38, 0.0)
    assert track_b_learning_rates(38, **kwargs) == (2e-5, 0.0)
    assert track_b_learning_rates(188, **kwargs) == (2e-5, 0.0)
    assert track_b_learning_rates(189, **kwargs) == (1e-5, 1e-5)
