import pytest
import torch

from agrimoe.evaluation.retrieval import bidirectional_retrieval_metrics
from agrimoe.evaluation.track_v import exact_bidirectional_retrieval_metrics


def test_exact_track_v_retrieval_matches_reference_scorer() -> None:
    first = torch.tensor([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]])
    second = torch.tensor([[1.0, 0.0], [0.7, 0.3], [0.0, 1.0]])
    pair_ids = ["a", "b", "c"]
    reference = bidirectional_retrieval_metrics(
        first, second, pair_ids, pair_ids, (1, 2, 3)
    )
    observed = exact_bidirectional_retrieval_metrics(
        first, second, pair_ids, pair_ids, k_values=(1, 2, 3), chunk_size=2
    )
    mapping = {
        "first_to_second_r@1": "rgb_to_msi_r@1",
        "first_to_second_r@2": "rgb_to_msi_r@2",
        "first_to_second_r@3": "rgb_to_msi_r@3",
        "first_to_second_mrr": "rgb_to_msi_mrr",
        "second_to_first_r@1": "msi_to_rgb_r@1",
        "second_to_first_r@2": "msi_to_rgb_r@2",
        "second_to_first_r@3": "msi_to_rgb_r@3",
        "second_to_first_mrr": "msi_to_rgb_mrr",
        "mean_r@1": "mean_r@1",
        "mean_r@2": "mean_r@2",
        "mean_r@3": "mean_r@3",
        "mean_mrr": "mean_mrr",
    }
    for reference_name, observed_name in mapping.items():
        assert observed["metrics"][observed_name] == pytest.approx(
            reference["metrics"][reference_name]
        )


def test_exact_track_v_retrieval_rejects_missing_pair() -> None:
    with pytest.raises(ValueError, match="no positive pair"):
        exact_bidirectional_retrieval_metrics(
            torch.eye(2), torch.eye(2), ["a", "missing"], ["a", "b"]
        )
