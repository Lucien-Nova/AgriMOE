import torch

from scripts.train_select_uft_r2s_domain_sampling import (
    CANDIDATES,
    plant_mask,
    sampled_indices,
    sampling_weights,
)


def partition() -> dict:
    return {
        "count": 6,
        "sample_ids": (
            "r2s-plant:a",
            "r2s-plant:b",
            "r2s-cddm:c",
            "r2s-cddm:d",
            "r2s-plant:e",
            "r2s-cddm:f",
        ),
        "crop_targets": torch.tensor([0, 0, 1, 1, 2, 2]),
        "disease_targets": torch.tensor([0, 0, 1, 1, 2, 2]),
    }


def test_domain_sampling_weights_follow_frozen_policies() -> None:
    data = partition()
    eligible = torch.arange(data["count"])
    assert plant_mask(data).tolist() == [True, True, False, False, True, False]
    mixed = sampling_weights(CANDIDATES[0], data, eligible)
    plant = sampling_weights(CANDIDATES[1], data, eligible)
    weighted = sampling_weights(CANDIDATES[2], data, eligible)
    balanced = sampling_weights(CANDIDATES[3], data, eligible)
    assert torch.allclose(mixed, torch.full((6,), 1 / 6, dtype=torch.float64))
    assert plant[~plant_mask(data)].sum() == 0
    assert torch.isclose(weighted[plant_mask(data)].sum(), torch.tensor(2 / 3, dtype=torch.float64))
    assert balanced[~plant_mask(data)].sum() == 0
    assert torch.isclose(balanced.sum(), torch.tensor(1.0, dtype=torch.float64))


def test_sampled_indices_are_deterministic() -> None:
    weights = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    first = sampled_indices(weights, 20, 123)
    second = sampled_indices(weights, 20, 123)
    assert torch.equal(first, second)
