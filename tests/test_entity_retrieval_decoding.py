from agrimoe.models.language.entity_retrieval_decoding import (
    EntityAnswerRecord,
    TrainOnlyDiseaseAnswerIndex,
    extract_disease_prediction,
    extract_plant_prediction,
    question_conditioned_identification_answer,
    question_subtype,
)


def index() -> TrainOnlyDiseaseAnswerIndex:
    return TrainOnlyDiseaseAnswerIndex(
        [
            EntityAnswerRecord("b", "What disease is shown?", "This is rust.", "rust"),
            EntityAnswerRecord(
                "a",
                "What stage of rust is visible?",
                "This shows mid-stage rust.",
                "rust",
            ),
        ]
    )


def test_question_subtype_and_retrieval_are_deterministic() -> None:
    assert question_subtype("What stage of rust is visible here?") == "stage"
    assert index().retrieve("rust", "What stage of rust is visible here?") == (
        "This shows mid-stage rust."
    )


def test_extract_predicted_entities_from_frozen_rendering() -> None:
    assert extract_plant_prediction("pepper bell", ("pepper", "pepper_bell")) == (
        "pepper_bell"
    )
    assert extract_disease_prediction("Disease: leaf rust. text", ("leaf_rust",)) == (
        "leaf_rust"
    )


def test_decoder_changes_only_identification_tasks() -> None:
    unchanged, audit = question_conditioned_identification_answer(
        "visual_description",
        "A natural answer.",
        "Describe it.",
        ("apple",),
        ("rust",),
        index(),
    )
    assert unchanged == "A natural answer."
    assert audit["unchanged"]
    disease, audit = question_conditioned_identification_answer(
        "disease_identification",
        "Disease: rust. wrong explanation",
        "What stage of rust is visible?",
        ("apple",),
        ("rust",),
        index(),
    )
    assert disease == "Disease: rust. This shows mid-stage rust."
    assert audit["predicted_disease"] == "rust"
