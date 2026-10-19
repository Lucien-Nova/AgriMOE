"""Answer-mode contracts for task-aware multimodal decoding."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AnswerModeSpec:
    """Immutable decoding contract selected from a sample's answer mode."""

    name: str
    decoder: str
    output_constraint: str
    candidate_scoring: bool


_SPECS = {
    "choice": AnswerModeSpec(
        "choice", "constrained_first_token", "single_valid_letter", True
    ),
    "multi_choice": AnswerModeSpec(
        "multi_choice", "structured_generation", "ordered_valid_letters", False
    ),
    "bbox": AnswerModeSpec("bbox", "structured_generation", "four_coordinates", False),
    "numeric": AnswerModeSpec("numeric", "structured_generation", "numeric_value", False),
    "numeric_range": AnswerModeSpec(
        "numeric_range", "structured_generation", "numeric_interval", False
    ),
    "short": AnswerModeSpec("short", "greedy_generation", "short_text", False),
    "generation": AnswerModeSpec("generation", "greedy_generation", "free_text", False),
}
ANSWER_MODE_NAMES = tuple(_SPECS)
ANSWER_MODE_TO_ID = {name: index for index, name in enumerate(ANSWER_MODE_NAMES)}


def answer_mode_id(answer_mode: str) -> int:
    """Return the stable Bridge-MoE routing ID for one decoding contract."""

    answer_mode_spec(answer_mode, validate_candidates=False)
    return ANSWER_MODE_TO_ID[answer_mode]


def answer_mode_spec(
    answer_mode: str,
    *,
    options: tuple[str, ...] = (),
    valid_letters: tuple[str, ...] = (),
    validate_candidates: bool = True,
) -> AnswerModeSpec:
    """Return the decoding contract for one answer mode.

    Choice tasks must provide an explicit, non-empty legal-letter set.  Keeping this
    validation at the routing boundary prevents a constrained decoder from silently
    falling back to unconstrained generation when its candidate space is malformed.
    """

    try:
        spec = _SPECS[answer_mode]
    except (KeyError, TypeError) as error:
        raise ValueError(f"unsupported answer mode: {answer_mode!r}") from error

    if validate_candidates and spec.name in {"choice", "multi_choice"}:
        if not options or not valid_letters or len(options) != len(valid_letters):
            raise ValueError(
                f"{spec.name} requires equally sized non-empty options and valid_letters"
            )
        if len(set(valid_letters)) != len(valid_letters):
            raise ValueError(f"{spec.name} valid_letters must be unique")
    return spec


__all__ = [
    "ANSWER_MODE_NAMES",
    "ANSWER_MODE_TO_ID",
    "AnswerModeSpec",
    "answer_mode_id",
    "answer_mode_spec",
]
