import torch

from agrimoe.evaluation import bidirectional_recall_at_k


def test_bidirectional_retrieval_prefers_matching_pair_ids() -> None:
    features = torch.eye(4)
    pair_ids = ["a", "b", "c", "d"]
    metrics = bidirectional_recall_at_k(features, features, pair_ids, pair_ids, (1, 2))

    assert metrics["first_to_second_r@1"] == 1.0
    assert metrics["second_to_first_r@1"] == 1.0
    assert metrics["first_to_second_r@2"] == 1.0


def test_retrieval_uses_pair_ids_instead_of_diagonal_position() -> None:
    first = torch.eye(3)
    second = first[[2, 0, 1]]
    metrics = bidirectional_recall_at_k(
        first,
        second,
        ["a", "b", "c"],
        ["c", "a", "b"],
        (1,),
    )

    assert metrics["first_to_second_r@1"] == 1.0
    assert metrics["second_to_first_r@1"] == 1.0
