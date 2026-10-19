#!/usr/bin/env python3
"""Run the W31 conservative rescue using the audited W30 training engine."""

from scripts import train_uft_r2s_w30_structured_rescue as engine

engine.EXPECTED_STATUS = "W31_EXECUTABLE_PREREGISTERED"
engine.RESULT_STATUS = {
    "smoke": "W31_FROZEN_DECODER_SMOKE_PASSED",
    "primary": "W31_PRIMARY_TRAINING_COMPLETED_DEVELOPMENT_PENDING",
}


if __name__ == "__main__":
    engine.main()
