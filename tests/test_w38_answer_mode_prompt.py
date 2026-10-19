from __future__ import annotations

from types import SimpleNamespace

from agrimoe.data import VisionLanguageSample
from scripts.train_uft_r2s_w38_structured_rescue_answer_mode_fix import (
    restore_source_answer_contract,
)


def test_prompt_wrapper_preserves_answer_mode_and_options() -> None:
    prompted = VisionLanguageSample("stage2", "question with instruction", "gold")
    source = SimpleNamespace(
        answer_mode="numeric_range",
        options=("1-2", "3-4"),
        valid_letters=("A", "B"),
    )

    restored = restore_source_answer_contract(prompted, source)

    assert restored.answer_mode == "numeric_range"
    assert restored.options == ("1-2", "3-4")
    assert restored.valid_letters == ("A", "B")
