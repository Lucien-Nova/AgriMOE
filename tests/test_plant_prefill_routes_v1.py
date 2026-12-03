import pytest
import torch

from scripts.agrimoe_plant_prefill_routes_v1 import count_routes


def test_counts_keep_separate_candidates_and_actual_dispatches():
    indices = torch.tensor([[[0, 2], [1, 2], [3, 0]]])
    weights = torch.tensor([[[0.8, 0.2], [1.0, 0.0], [0.0, 1.0]]])
    assert count_routes(indices, weights).tolist() == [[2, 1, 2, 1], [2, 1, 1, 0]]


def test_count_routes_rejects_mixed_batch():
    with pytest.raises(ValueError, match="batch-one"):
        count_routes(torch.zeros((2, 1, 2), dtype=torch.long), torch.ones((2, 1, 2)))
