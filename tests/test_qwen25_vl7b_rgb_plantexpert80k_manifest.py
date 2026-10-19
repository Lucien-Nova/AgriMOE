from __future__ import annotations

import pytest

from agrimoe.data.semantics import ConceptVocabulary
from scripts.prepare_qwen25_vl7b_rgb_plantexpert80k_manifest import adapt_record


def source_record() -> dict:
    return {
        "sample_id": "question-1",
        "question_id": "question-1",
        "content_sha256": "a" * 64,
        "image_path": __file__,
        "dataset": "PlantExpertVQA",
        "source_split": "train",
        "task_id": 3,
        "task": "disease_identification",
        "question": "What disease is visible?",
        "answer": "Apple scab.",
        "answer_mode": "generation",
        "visual_group_id": f"PlantExpertVQA:{'a' * 64}",
        "source_category": "Specific Disease Identification",
    }


def metadata() -> dict:
    return {
        "qa_id": "question-1",
        "crop": "Apple",
        "disease": "Early blight",
        "cognitive_level": "Level 1 (Foundational)",
    }


def vocabulary() -> ConceptVocabulary:
    return ConceptVocabulary.load("configs/concepts/agri_vqa_unified_v1.json")


def test_adapt_record_preserves_train_identity_and_reviewed_semantics() -> None:
    result = adapt_record(source_record(), metadata(), vocabulary())
    assert result["sample_id"] == "question-1"
    assert result["split"] == "train"
    assert result["answer_mode"] == "generation"
    assert result["semantics"].task_id == 3
    assert result["semantics"].crop == ("apple",)
    assert result["semantics"].disease == ("early_blight",)
    assert "Level 1 (Foundational)" in result["semantics"].task_description


def test_adapt_record_rejects_non_train_or_unknown_concepts() -> None:
    wrong_split = source_record() | {"source_split": "test"}
    with pytest.raises(PermissionError, match="non-Train"):
        adapt_record(wrong_split, metadata(), vocabulary())

    unknown = metadata() | {"disease": "not a registered disease"}
    with pytest.raises(ValueError, match="unknown disease concept"):
        adapt_record(source_record(), unknown, vocabulary())
