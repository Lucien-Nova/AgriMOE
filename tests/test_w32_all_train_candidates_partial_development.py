from __future__ import annotations

import importlib

from scripts import (
    evaluate_uft_r2s_w32_all_train_candidates_partial_development as wrapper,
)
from scripts import evaluate_uft_r2s_w29_development_raw as evaluator


def test_w32v2_wrapper_preserves_partial_coverage_audit() -> None:
    importlib.reload(wrapper)
    assert evaluator.EXPECTED_STATUS == (
        "W32V2_ALL_TRAIN_CANDIDATE_PARTIAL_DEVELOPMENT_PREREGISTERED"
    )
    assert evaluator.RESULT_STATUS == (
        "W32V2_ALL_TRAIN_CANDIDATE_PARTIAL_DEVELOPMENT_COMPLETED"
    )
    assert evaluator.RAW_LABEL == "w32v2_raw_all_train_candidates_partial"
    assert wrapper.all_train_candidate_groups_partial.__doc__
