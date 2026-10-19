#!/usr/bin/env python3
"""Evaluate the frozen W31 conservative-rescue checkpoint on Development."""

from scripts import evaluate_uft_r2s_w30_development_raw as evaluator
from scripts import train_uft_r2s_w30_structured_rescue as engine

engine.EXPECTED_STATUS = "W31_EXECUTABLE_PREREGISTERED"
evaluator.EXPECTED_STATUS = "W31_RAW_DEVELOPMENT_PREREGISTERED"
evaluator.EXPECTED_TRAINING_RESULT_STATUS = (
    "W31_PRIMARY_TRAINING_COMPLETED_DEVELOPMENT_PENDING"
)
evaluator.RESULT_STATUS = "W31_RAW_DEVELOPMENT_COMPLETED"
evaluator.RAW_LABEL = "w31_raw_frozen_decoder_rescue"


if __name__ == "__main__":
    evaluator.main()
