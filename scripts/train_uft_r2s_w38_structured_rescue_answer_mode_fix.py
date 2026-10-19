#!/usr/bin/env python3
"""Train the W38 structured-answer rescue with answer-mode preservation fixed."""

from __future__ import annotations

from agrimoe.data import VisionLanguageSample
from scripts import train_uft_r2s_w29_unified_batch1 as w29
from scripts import train_uft_r2s_w37_structured_rescue as w37


class AnswerModePromptedDataset(w29.w24.PromptedDataset):
    """Append the task instruction without dropping the source answer mode."""

    def __getitem__(self, position: int) -> VisionLanguageSample:
        prompted = super().__getitem__(position)
        source = self.samples[self.indices[position]]
        return restore_source_answer_contract(prompted, source)


def restore_source_answer_contract(
    prompted: VisionLanguageSample, source: VisionLanguageSample
) -> VisionLanguageSample:
    """Restore metadata that the legacy prompt wrapper did not propagate."""

    return VisionLanguageSample(
        prompted.stage2,
        prompted.question,
        prompted.answer,
        answer_mode=source.answer_mode,
        options=source.options,
        valid_letters=source.valid_letters,
    )


def main() -> None:
    """Patch W29/W37 seams and retain the exact Train-only audit machinery."""

    w29.EXPECTED_STATUS = "W38_STRUCTURED_RESCUE_ANSWER_MODE_FIX_PREREGISTERED"
    w29.RESULT_STATUS = {
        "smoke": "W38_STRUCTURED_RESCUE_ANSWER_MODE_FIX_SMOKE_PASSED",
        "primary": "W38_STRUCTURED_RESCUE_ANSWER_MODE_FIX_TRAINING_COMPLETED_DEVELOPMENT_PENDING",
    }
    w29.validate_boundary = w37.validate_w37_boundary
    w29.w24_v5.load_structured_training_data = (
        w37.load_answer_mode_training_data
    )
    w29.w24.PromptedDataset = AnswerModePromptedDataset
    w29.build_model = w37.build_w35_checkpoint_model
    w29.response_loss = w37.structured_rescue_response_loss
    w29.main()


if __name__ == "__main__":
    main()
