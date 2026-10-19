import json

import pytest

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    SemanticCollator,
)


def test_versioned_vocabulary_round_trip_and_missing_masks(tmp_path) -> None:
    source = "configs/concepts/agriculture_v1.json"
    vocabulary = ConceptVocabulary.load(source)
    round_trip = tmp_path / "vocabulary.json"
    vocabulary.save(round_trip)

    assert ConceptVocabulary.load(round_trip) == vocabulary
    assert json.loads(round_trip.read_text())["version"] == "agriculture-v1"

    samples = [
        AgriculturalSemantics(
            task_id=2,
            task_description="Diagnose wheat leaf disease",
            crop=("wheat",),
            organ=("leaf",),
            disease=("powdery_mildew",),
        ),
        AgriculturalSemantics(task_description="Describe the image"),
    ]
    batch = SemanticCollator(vocabulary)(samples)
    assert batch.task_ids.tolist() == [2, -1]
    assert batch.task_mask.tolist() == [True, False]
    assert batch.concept_targets[0].sum().item() == 3
    assert batch.concept_mask[0].any()
    # Missing categories remain unknown rather than being converted to negative labels.
    assert not batch.concept_mask[1].any()


def test_unknown_reviewed_concept_fails_loudly() -> None:
    vocabulary = ConceptVocabulary.load("configs/concepts/agriculture_v1.json")
    semantics = AgriculturalSemantics(crop=("unknown_crop",))
    with pytest.raises(ValueError, match="unknown crop"):
        vocabulary.encode(semantics)


def test_semantics_from_mapping_normalizes_single_and_multiple_values() -> None:
    semantics = AgriculturalSemantics.from_mapping(
        {"task_id": 1, "crop": "rice", "spectral": ["water_content", "red_edge"]}
    )
    assert semantics.crop == ("rice",)
    assert semantics.spectral == ("water_content", "red_edge")
