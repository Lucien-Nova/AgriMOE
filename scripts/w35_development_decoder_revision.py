"""Reference-free exploratory decoding corrections; not a change to frozen W35."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from agrimoe.evaluation.formal_vlm import parse_prediction

Strategy = Literal["trim_only", "trim_train_covered"]
STRATEGIES = ("trim_only", "trim_train_covered")
TARGET_MODES = ("short", "numeric", "numeric_range")
ROLE_BOUNDARY = re.compile(
    r"\n\s*(?:human|user|assistant)\s*(?::|\n)|<\|im_end\|>|<\|im_start\|>", re.I,
)
FUSED_BINARY_ROLE = re.compile(r"^(yes|no)(?:user|human|assistant)(?=\s|:)", re.I)


def trim_dialogue_tail(text: str) -> str:
    """Remove explicit subsequent-turn boundaries, not prose or biological labels."""
    value = text.strip()
    fused = FUSED_BINARY_ROLE.match(value)
    if fused:
        return fused.group(1)
    boundary = ROLE_BOUNDARY.search(value)
    return value[:boundary.start()].strip() if boundary else value


def revise_prediction(
    *, generated: str, fallback: str, answer_mode: str,
    candidates: Sequence[str] = (), strategy: Strategy,
) -> str:
    if strategy not in STRATEGIES:
        raise ValueError("Unregistered decoding strategy")
    if answer_mode not in TARGET_MODES:
        return fallback
    clean = trim_dialogue_tail(generated)
    parsed = parse_prediction(clean, answer_mode=answer_mode)
    if not clean or not parsed:
        return fallback
    if candidates:
        if strategy == "trim_only":
            return fallback
        for candidate in candidates:
            if parsed == parse_prediction(candidate, answer_mode=answer_mode):
                return candidate
        return fallback
    return clean
