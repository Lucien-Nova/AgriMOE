"""Vision-language samples combining Stage 2 tokens with supervised answers."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .semantics import ConceptVocabulary
from .stage2 import Stage2Batch, Stage2Collator, Stage2Sample


@dataclass(frozen=True)
class VisionLanguageSample:
    stage2: Stage2Sample
    question: str
    answer: str
    answer_mode: str = "generation"
    options: tuple[str, ...] = ()
    valid_letters: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.question.strip() or not self.answer.strip():
            raise ValueError("vision-language question and answer must be non-empty")


@dataclass(frozen=True)
class VisionLanguageBatch:
    stage2: Stage2Batch
    questions: tuple[str, ...]
    answers: tuple[str, ...]
    answer_modes: tuple[str, ...] = ()
    options: tuple[tuple[str, ...], ...] = ()
    valid_letters: tuple[tuple[str, ...], ...] = ()

    def to(self, device: torch.device | str) -> VisionLanguageBatch:
        return VisionLanguageBatch(
            self.stage2.to(device),
            self.questions,
            self.answers,
            self.answer_modes,
            self.options,
            self.valid_letters,
        )


class VisionLanguageCollator:
    def __init__(self, vocabulary: ConceptVocabulary) -> None:
        self.stage2_collator = Stage2Collator(vocabulary)

    def __call__(self, samples: list[VisionLanguageSample]) -> VisionLanguageBatch:
        if not samples:
            raise ValueError("cannot collate an empty vision-language batch")
        return VisionLanguageBatch(
            stage2=self.stage2_collator([sample.stage2 for sample in samples]),
            questions=tuple(sample.question for sample in samples),
            answers=tuple(sample.answer for sample in samples),
            answer_modes=tuple(sample.answer_mode for sample in samples),
            options=tuple(sample.options for sample in samples),
            valid_letters=tuple(sample.valid_letters for sample in samples),
        )
