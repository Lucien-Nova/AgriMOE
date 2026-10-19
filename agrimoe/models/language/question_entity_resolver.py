"""Resolve agricultural vocabulary mentions into question-specific semantic roles."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

EntityCategory = Literal["crop", "disease"]
EntityRole = Literal["target", "comparison", "ambiguous", "absent"]

_WORD_PATTERN = re.compile(r"[a-z0-9]+")
_SAFE_TARGET_TASKS = {
    "causal_reasoning",
    "comprehensive_description",
    "specific_disease_identification",
}
_COMPARISON_ONLY_TASKS = {"detailed_verification"}
_CROP_CONTEXT_WORDS = {
    "crop",
    "crops",
    "fruit",
    "fruits",
    "leaf",
    "leaves",
    "plant",
    "plants",
    "seedling",
    "seedlings",
    "tree",
    "trees",
}
_COMPARISON_PATTERNS = (
    ("could_this_be", re.compile(r"\bcould\s+(?:this|it)\s+be\b")),
    ("instead", re.compile(r"\binstead\b")),
    ("differ_from", re.compile(r"\bdiffer(?:s|ed|ing)?\s+from\b")),
    ("differentiate", re.compile(r"\bdifferentiat(?:e|es|ed|ing)\b")),
    ("compare", re.compile(r"\bcompar(?:e|es|ed|ing|ison)\b")),
    ("rather_than", re.compile(r"\brather\s+than\b")),
    ("versus", re.compile(r"\b(?:versus|vs)\b")),
    (
        "health_alternative",
        re.compile(r"\bhealthy\s+or\s+(?:diseased|unhealthy)\b"),
    ),
)
_NEGATION_WORDS = {"not", "no", "without"}


@dataclass(frozen=True)
class EntityMention:
    """One longest non-overlapping vocabulary mention in the original question."""

    category: EntityCategory
    canonical_term: str
    surface: str
    start: int
    end: int
    role: EntityRole
    evidence: str

    def to_dict(self) -> dict[str, str | int]:
        """Return a stable JSON-compatible representation for audit artifacts."""

        return {
            "category": self.category,
            "canonical_term": self.canonical_term,
            "surface": self.surface,
            "start": self.start,
            "end": self.end,
            "role": self.role,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class QuestionEntityResolution:
    """Task-aware role assignments for every retained question mention."""

    task: str
    comparison_cues: tuple[str, ...]
    mentions: tuple[EntityMention, ...]

    def mentions_for(self, category: EntityCategory) -> tuple[EntityMention, ...]:
        """Return mentions for one semantic category without changing their order."""

        return tuple(mention for mention in self.mentions if mention.category == category)

    def role_for(self, category: EntityCategory) -> EntityRole:
        """Summarize one category while keeping missing evidence explicit."""

        roles = {mention.role for mention in self.mentions_for(category)}
        if not roles:
            return "absent"
        if len(roles) == 1:
            return roles.pop()
        return "ambiguous"

    def to_dict(self) -> dict[str, object]:
        """Return the complete resolver decision for reproducible audits."""

        return {
            "task": self.task,
            "comparison_cues": list(self.comparison_cues),
            "category_roles": {
                category: self.role_for(category) for category in ("crop", "disease")
            },
            "mentions": [mention.to_dict() for mention in self.mentions],
        }


@dataclass(frozen=True)
class _QuestionToken:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class _VocabularyEntry:
    category: EntityCategory
    canonical_term: str
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class _RawMention:
    category: EntityCategory
    canonical_term: str
    token_start: int
    token_end: int
    char_start: int
    char_end: int


def normalize_task(task: str) -> str:
    """Normalize official category names and unified task keys identically."""

    normalized = re.sub(r"[^a-z0-9]+", "_", str(task).strip().lower()).strip("_")
    return normalized.replace("_and_", "_")


class QuestionEntityRoleResolver:
    """Conservatively classify crop and disease mentions without answer access."""

    def __init__(self, *, crops: Iterable[str], diseases: Iterable[str]) -> None:
        entries = []
        observed: set[tuple[EntityCategory, str]] = set()
        for category, terms in (("crop", crops), ("disease", diseases)):
            for canonical_term in terms:
                canonical = str(canonical_term).strip()
                key = (category, canonical)
                if not canonical or key in observed:
                    raise ValueError(f"invalid or duplicate {category} term: {canonical!r}")
                tokens = tuple(_WORD_PATTERN.findall(canonical.replace("_", " ").lower()))
                if not tokens:
                    raise ValueError(f"{category} term has no searchable tokens: {canonical!r}")
                entries.append(_VocabularyEntry(category, canonical, tokens))
                observed.add(key)
        if not entries:
            raise ValueError("question entity resolver requires a non-empty vocabulary")
        # Longer phrases win before generic suffixes such as "blight" or "rust".
        self._entries = tuple(
            sorted(
                entries,
                key=lambda item: (-len(item.tokens), item.category, item.canonical_term),
            )
        )

    def resolve(self, question: str, task: str) -> QuestionEntityResolution:
        """Resolve visible question text using only the frozen task and vocabulary."""

        original = unicodedata.normalize("NFKC", str(question or ""))
        lowered = original.casefold()
        tokens = tuple(
            _QuestionToken(match.group(), match.start(), match.end())
            for match in _WORD_PATTERN.finditer(lowered)
        )
        raw_mentions = self._longest_non_overlapping_mentions(tokens)
        comparison_cues = self._comparison_cues(lowered, raw_mentions)
        normalized_task = normalize_task(task)
        mentions = []
        for category in ("crop", "disease"):
            category_mentions = tuple(
                mention for mention in raw_mentions if mention.category == category
            )
            role, evidence = self._category_role(
                normalized_task,
                category,
                category_mentions,
                tokens,
                comparison_cues,
            )
            for mention in category_mentions:
                mentions.append(
                    EntityMention(
                        category=mention.category,
                        canonical_term=mention.canonical_term,
                        surface=original[mention.char_start : mention.char_end],
                        start=mention.char_start,
                        end=mention.char_end,
                        role=role,
                        evidence=evidence,
                    )
                )
        mentions.sort(key=lambda mention: (mention.start, mention.end, mention.category))
        return QuestionEntityResolution(
            task=normalized_task,
            comparison_cues=comparison_cues,
            mentions=tuple(mentions),
        )

    def _longest_non_overlapping_mentions(
        self, tokens: tuple[_QuestionToken, ...]
    ) -> tuple[_RawMention, ...]:
        candidates = []
        token_text = tuple(token.text for token in tokens)
        for entry in self._entries:
            width = len(entry.tokens)
            for start in range(0, len(tokens) - width + 1):
                if token_text[start : start + width] != entry.tokens:
                    continue
                candidates.append(
                    _RawMention(
                        category=entry.category,
                        canonical_term=entry.canonical_term,
                        token_start=start,
                        token_end=start + width,
                        char_start=tokens[start].start,
                        char_end=tokens[start + width - 1].end,
                    )
                )
        candidates.sort(
            key=lambda mention: (
                -(mention.token_end - mention.token_start),
                mention.token_start,
                mention.category,
                mention.canonical_term,
            )
        )
        occupied: set[int] = set()
        retained = []
        for mention in candidates:
            span = set(range(mention.token_start, mention.token_end))
            if span & occupied:
                continue
            retained.append(mention)
            occupied.update(span)
        return tuple(sorted(retained, key=lambda mention: mention.token_start))

    def _comparison_cues(
        self, lowered: str, mentions: tuple[_RawMention, ...]
    ) -> tuple[str, ...]:
        cues = [name for name, pattern in _COMPARISON_PATTERNS if pattern.search(lowered)]
        # An explicit conjunction between two recognized entities is an alternative set,
        # even when no fixed English comparison phrase surrounds it.
        for left, right in zip(mentions, mentions[1:]):
            if left.token_end > right.token_start:
                continue
            between = lowered[left.char_end : right.char_start]
            if re.search(r"\b(?:or|versus|vs)\b", between):
                cues.append("entity_alternative")
                break
        return tuple(dict.fromkeys(cues))

    def _category_role(
        self,
        task: str,
        category: EntityCategory,
        mentions: tuple[_RawMention, ...],
        tokens: tuple[_QuestionToken, ...],
        comparison_cues: tuple[str, ...],
    ) -> tuple[EntityRole, str]:
        if not mentions:
            return "absent", "no_vocabulary_mention"
        if comparison_cues or task in _COMPARISON_ONLY_TASKS:
            return "comparison", "comparison_or_verification_context"
        if any(self._is_negated(mention, tokens) for mention in mentions):
            return "comparison", "local_negation"
        if len({mention.canonical_term for mention in mentions}) != 1:
            return "ambiguous", "multiple_distinct_entities"
        if task not in _SAFE_TARGET_TASKS:
            return "ambiguous", "task_not_target_safe"
        if category == "crop" and not self._has_crop_context(mentions[0], tokens):
            return "ambiguous", "crop_context_not_explicit"
        return "target", "unique_explicit_entity_in_target_safe_task"

    @staticmethod
    def _is_negated(
        mention: _RawMention, tokens: tuple[_QuestionToken, ...]
    ) -> bool:
        preceding = [
            token.text for token in tokens[max(0, mention.token_start - 3) : mention.token_start]
        ]
        if any(word in _NEGATION_WORDS for word in preceding):
            return True
        return len(preceding) >= 2 and preceding[-2:] == ["absence", "of"]

    @staticmethod
    def _has_crop_context(
        mention: _RawMention, tokens: tuple[_QuestionToken, ...]
    ) -> bool:
        following = tokens[mention.token_end : mention.token_end + 2]
        if any(token.text in _CROP_CONTEXT_WORDS for token in following):
            return True
        preceding = tokens[max(0, mention.token_start - 2) : mention.token_start]
        return any(token.text in {"in", "of", "on"} for token in preceding)
