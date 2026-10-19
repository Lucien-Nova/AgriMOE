from __future__ import annotations

import importlib

from scripts import evaluate_uft_r2s_w32_all_train_candidates_development as wrapper
from scripts import evaluate_uft_r2s_w29_development_raw as evaluator


def test_w32_wrapper_uses_complete_train_candidate_identity() -> None:
    importlib.reload(wrapper)
    assert evaluator.EXPECTED_STATUS == (
        "W32_ALL_TRAIN_CANDIDATE_DEVELOPMENT_PREREGISTERED"
    )
    assert evaluator.RESULT_STATUS == (
        "W32_ALL_TRAIN_CANDIDATE_DEVELOPMENT_COMPLETED"
    )
    assert evaluator.RAW_LABEL == "w32_raw_all_train_candidates"
    assert wrapper.all_train_candidate_groups.__doc__
