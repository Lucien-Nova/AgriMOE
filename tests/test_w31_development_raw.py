from __future__ import annotations

from scripts import evaluate_uft_r2s_w31_development_raw as wrapper  # noqa: F401
from scripts import evaluate_uft_r2s_w30_development_raw as evaluator
from scripts import train_uft_r2s_w30_structured_rescue as engine


def test_w31_wrapper_freezes_w31_identity() -> None:
    assert engine.EXPECTED_STATUS == "W31_EXECUTABLE_PREREGISTERED"
    assert evaluator.EXPECTED_STATUS == "W31_RAW_DEVELOPMENT_PREREGISTERED"
    assert (
        evaluator.EXPECTED_TRAINING_RESULT_STATUS
        == "W31_PRIMARY_TRAINING_COMPLETED_DEVELOPMENT_PENDING"
    )
    assert evaluator.RESULT_STATUS == "W31_RAW_DEVELOPMENT_COMPLETED"
    assert evaluator.RAW_LABEL == "w31_raw_frozen_decoder_rescue"
