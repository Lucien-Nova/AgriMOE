import torch

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    Stage2Collator,
    Stage2Sample,
    merge_temporal_stage2_samples,
    sinusoidal_temporal_embedding,
)


def test_stage2_collator_pads_tokens_and_preserves_missing_text() -> None:
    vocabulary = ConceptVocabulary.load("configs/concepts/agriculture_v1.json")
    samples = [
        Stage2Sample(
            sample_id="a",
            visual_tokens=torch.randn(5, 12),
            modality_ids=torch.tensor([0, 0, 1, 1, 2]),
            semantics=AgriculturalSemantics(task_id=0, crop=("wheat",)),
            text_embedding=torch.randn(8),
            pair_id="pair-a",
        ),
        Stage2Sample(
            sample_id="b",
            visual_tokens=torch.randn(3, 12),
            modality_ids=torch.tensor([0, 0, 0]),
            semantics=AgriculturalSemantics(task_description="Describe this crop"),
        ),
    ]
    batch = Stage2Collator(vocabulary)(samples)

    assert batch.visual_tokens.shape == (2, 5, 12)
    assert batch.visual_mask.tolist() == [
        [True, True, True, True, True],
        [True, True, True, False, False],
    ]
    assert batch.modality_ids[1].tolist() == [0, 0, 0, -1, -1]
    assert batch.text_mask.tolist() == [True, False]
    assert batch.text_embeddings.shape == (2, 8)
    assert batch.pair_ids == ("pair-a", None)


def test_temporal_embedding_is_deterministic_and_preserves_width() -> None:
    offsets = torch.tensor([0.0, 30.0, 90.0])

    first = sinusoidal_temporal_embedding(offsets, feature_dim=5)
    second = sinusoidal_temporal_embedding(offsets, feature_dim=5)

    assert first.shape == (3, 5)
    torch.testing.assert_close(first, second)
    assert not torch.equal(first[0], first[1])


def test_temporal_merge_retains_band_metadata_and_adds_time() -> None:
    semantics = AgriculturalSemantics(task_id=2, task_description="crop type")
    acquisitions = [
        Stage2Sample(
            sample_id=f"acquisition-{index}",
            visual_tokens=torch.zeros(2, 4),
            modality_ids=torch.ones(2, dtype=torch.long),
            semantics=semantics,
            text_embedding=torch.ones(3),
            token_type_ids=torch.tensor([0, 1]),
            token_wavelengths=torch.tensor([float("nan"), 0.842]),
        )
        for index in range(2)
    ]

    merged = merge_temporal_stage2_samples(
        acquisitions,
        torch.tensor([0.0, 30.0]),
        sample_id="temporal",
        pair_id="pair",
    )

    assert merged.visual_tokens.shape == (4, 4)
    assert merged.modality_ids.tolist() == [1, 1, 1, 1]
    assert merged.token_type_ids.tolist() == [0, 1, 0, 1]
    assert torch.isnan(merged.token_wavelengths[[0, 2]]).all()
    torch.testing.assert_close(
        merged.token_wavelengths[[1, 3]], torch.tensor([0.842, 0.842])
    )
    assert not torch.equal(merged.visual_tokens[:2], merged.visual_tokens[2:])
