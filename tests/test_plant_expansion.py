import torch

from agrimoe.data import ConceptVocabulary
from scripts.train_select_uft_r2s_plant_expansion import (
    CANDIDATES,
    candidate_support,
    concatenate_partitions,
    expansion_partition,
)


def vocabulary() -> ConceptVocabulary:
    return ConceptVocabulary(
        version="test",
        categories={
            "crop": ("apple", "corn"),
            "organ": (),
            "symptom": (),
            "disease": ("rust", "blight"),
            "growth": (),
            "spatial": (),
            "spectral": (),
        },
    )


def test_expansion_partition_filters_unknown_and_out_of_vocabulary() -> None:
    records = [
        {"crop": "apple", "disease": "rust", "task_id": 1, "sample_id": "a", "pair_id": "p1", "image_sha256": "h1"},
        {"crop": "unknown", "disease": "rust", "task_id": 1, "sample_id": "b", "pair_id": "p2", "image_sha256": "h2"},
        {"crop": "apple", "disease": "new", "task_id": 1, "sample_id": "c", "pair_id": "p3", "image_sha256": "h3"},
    ]
    cache = {
        "records": records,
        "projected_visual": torch.randn(3, 2, 4),
        "visual_mask": torch.ones(3, 2, dtype=torch.bool),
    }
    partition, audit = expansion_partition(cache, vocabulary())
    assert partition["count"] == 1
    assert (partition["token_count"], partition["token_dim"]) == (2, 4)
    assert partition["crop_targets"].tolist() == [0]
    assert partition["disease_targets"].tolist() == [0]
    assert audit == {"source_count": 3, "accepted_count": 1, "rejected_unknown": 1, "rejected_out_of_vocabulary": 1}


def test_candidate_support_preserves_old_validation_exclusion() -> None:
    old_fit = torch.tensor([0, 2, 3])
    assert candidate_support(CANDIDATES[0], old_fit, 5, 8).tolist() == [0, 2, 3]
    assert candidate_support(CANDIDATES[1], old_fit, 5, 8).tolist() == [0, 2, 3, 5, 6, 7]


def test_concatenation_rejects_image_overlap() -> None:
    old = {
        "count": 1,
        "token_count": 2,
        "token_dim": 4,
        "projected_visual": torch.randn(1, 2, 4),
        "visual_mask": torch.ones(1, 2, dtype=torch.bool),
        "crop_targets": torch.tensor([0]),
        "disease_targets": torch.tensor([0]),
        "task_ids": torch.tensor([0]),
        "sample_ids": ("a",),
        "pair_ids": ("p1",),
        "image_sha256": ("same",),
    }
    new = {**old, "sample_ids": ("b",), "pair_ids": ("p2",)}
    try:
        concatenate_partitions(old, new)
    except ValueError as error:
        assert "overlaps" in str(error)
    else:
        raise AssertionError("image overlap must be rejected")
