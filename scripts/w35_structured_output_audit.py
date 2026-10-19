"""Reference-independent structured decoder inputs for historical-Train monitoring."""

from __future__ import annotations

from types import SimpleNamespace

from scripts.evaluate_w35_label_blind_development import inference_batch

VARIANTS = ("canonical_native", "aligned_native", "aligned_choice_constrained")
TOKEN_LIMITS = {"short": 32, "choice": 4, "numeric": 16, "numeric_range": 16}


def public_candidates(*, dataset: str, task_id: int, answer_mode: str,
                      valid_letters: tuple[str, ...], dictionaries: dict,
                      variant: str) -> tuple[str, ...]:
    """No reference argument and no training-record candidate filtering."""
    if variant not in VARIANTS or answer_mode not in TOKEN_LIMITS:
        raise ValueError("Unregistered structured output contract")
    if answer_mode == "choice":
        if variant != "aligned_choice_constrained":
            return ()
        if (not valid_letters or len(set(valid_letters)) != len(valid_letters)
                or any(len(v) != 1 or not v.isalpha() or v != v.upper() for v in valid_letters)):
            raise ValueError("Invalid public choice letters")
        return tuple(valid_letters)
    key = f"{dataset}::{int(task_id)}::{answer_mode}"
    if key not in dictionaries:
        return ()
    field = "canonical" if variant == "canonical_native" else "aligned"
    return tuple(dictionaries[key][field])


def blind_structured_batch(sample, collator):
    """Reuse a prebuilt formal user prompt, never inspect sample.answer."""
    if sample.answer_mode not in TOKEN_LIMITS:
        raise ValueError("This audit excludes generation-mode tasks")
    prompt = SimpleNamespace(
        user=sample.question, answer_mode=sample.answer_mode,
        options=tuple(sample.options), valid_letters=tuple(sample.valid_letters),
    )
    batch = inference_batch(sample, prompt, collator)
    if any(batch.answers) or batch.stage2.concept_mask.any():
        raise ValueError("Reference/concept boundary violated")
    return batch
