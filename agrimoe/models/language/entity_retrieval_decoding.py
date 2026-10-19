"""Train-only question-conditioned decoding for predicted agricultural entities."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .entity_decoding import display_entity


def normalized_words(text: str) -> tuple[str, ...]:
    """Normalize text for deterministic lexical retrieval without learned scores."""

    return tuple(re.findall(r"[a-z0-9]+", text.lower().replace("_", " ")))


def question_subtype(question: str) -> str:
    """Map identification questions to Train-derived answer-form families."""

    normalized = " ".join(normalized_words(question))
    if "type of pathogen" in normalized or "what pathogen" in normalized:
        return "pathogen"
    if "what stage" in normalized or "stage of" in normalized:
        return "stage"
    if "natural aging" in normalized or "natural ageing" in normalized:
        return "aging"
    return "general"


@dataclass(frozen=True)
class EntityAnswerRecord:
    """Minimal Train-only information permitted for answer retrieval."""

    sample_id: str
    question: str
    answer: str
    disease: str


class TrainOnlyDiseaseAnswerIndex:
    """Retrieve a source-backed Train answer for one predicted disease."""

    def __init__(self, records: Iterable[EntityAnswerRecord]) -> None:
        grouped: dict[str, list[EntityAnswerRecord]] = defaultdict(list)
        for record in records:
            if record.disease and record.answer.strip():
                grouped[record.disease].append(record)
        self._records = {
            disease: tuple(sorted(values, key=lambda value: value.sample_id))
            for disease, values in grouped.items()
        }
        if not self._records:
            raise ValueError("disease answer index requires Train records")

    def retrieve(self, predicted_disease: str, question: str) -> str:
        candidates = self._records.get(predicted_disease, ())
        if not candidates:
            return f"This is {display_entity(predicted_disease)}."
        subtype = question_subtype(question)
        matched = tuple(
            record
            for record in candidates
            if question_subtype(record.question) == subtype
        )
        pool = matched or candidates
        query_words = set(normalized_words(question))

        def rank(record: EntityAnswerRecord) -> tuple[float, str]:
            record_words = set(normalized_words(record.question))
            union = query_words | record_words
            similarity = len(query_words & record_words) / max(1, len(union))
            return (-similarity, record.sample_id)

        return min(pool, key=rank).answer.strip()


def extract_plant_prediction(
    prediction: str, crop_terms: Sequence[str]
) -> str | None:
    """Extract the longest canonical crop mention from a W4 rendered answer."""

    normalized = " ".join(normalized_words(prediction))
    matches = []
    for term in crop_terms:
        surface = " ".join(normalized_words(display_entity(term)))
        if re.search(rf"(?<![a-z0-9]){re.escape(surface)}(?![a-z0-9])", normalized):
            matches.append((len(surface), term))
    return max(matches)[1] if matches else None


def extract_disease_prediction(
    prediction: str, disease_terms: Sequence[str]
) -> str | None:
    """Extract the canonical disease from the frozen W4 ``Disease:`` anchor."""

    match = re.match(r"\s*Disease:\s*([^\.\n]+)", prediction, flags=re.IGNORECASE)
    if not match:
        return None
    observed = " ".join(normalized_words(match.group(1)))
    return next(
        (
            term
            for term in disease_terms
            if " ".join(normalized_words(display_entity(term))) == observed
        ),
        None,
    )


def question_conditioned_identification_answer(
    task: str,
    natural_prediction: str,
    question: str,
    crop_terms: Sequence[str],
    disease_terms: Sequence[str],
    disease_index: TrainOnlyDiseaseAnswerIndex,
) -> tuple[str, Mapping[str, str | bool | None]]:
    """Decode only identification tasks from predicted entities and Train answers."""

    if task == "plant_identification":
        crop = extract_plant_prediction(natural_prediction, crop_terms)
        if crop is None:
            return natural_prediction, {"predicted_crop": None, "fallback": True}
        return display_entity(crop), {"predicted_crop": crop, "fallback": False}
    if task != "disease_identification":
        return natural_prediction, {"unchanged": True}
    disease = extract_disease_prediction(natural_prediction, disease_terms)
    if disease is None:
        return natural_prediction, {"predicted_disease": None, "fallback": True}
    retrieved = disease_index.retrieve(disease, question)
    anchor = f"Disease: {display_entity(disease)}."
    return f"{anchor} {retrieved}", {
        "predicted_disease": disease,
        "fallback": False,
        "question_subtype": question_subtype(question),
    }


__all__ = [
    "EntityAnswerRecord",
    "TrainOnlyDiseaseAnswerIndex",
    "extract_disease_prediction",
    "extract_plant_prediction",
    "normalized_words",
    "question_conditioned_identification_answer",
    "question_subtype",
]
