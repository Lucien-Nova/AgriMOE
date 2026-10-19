#!/usr/bin/env python3
"""Evaluate W29 with candidate likelihood over every frozen Train candidate group."""

from __future__ import annotations

from typing import Any

from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidate_v7
from scripts import evaluate_uft_r2s_w29_development_raw as evaluator


def all_train_candidate_groups(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return all source-complete groups, including groups larger than the v7 cap."""

    candidate_v7.validate_candidate_audit(result)
    groups: dict[str, dict[str, Any]] = {}
    for group in result["candidate_audit"]["groups"]:
        if (
            group["development_coverage"] != 1.0
            or group["development_missing_reference_hashes"]
        ):
            raise ValueError("Train candidate group lacks complete Development coverage")
        candidates = group["train_candidates"]
        if not candidates or len(candidates) != int(group["train_candidate_count"]):
            raise ValueError("Train candidate group has an invalid frozen manifest")
        key = str(group["key"])
        if key in groups:
            raise ValueError(f"duplicate Train candidate group: {key}")
        groups[key] = group
    if not groups:
        raise ValueError("candidate manifest has no complete Train groups")
    return groups


evaluator.EXPECTED_STATUS = "W32_ALL_TRAIN_CANDIDATE_DEVELOPMENT_PREREGISTERED"
evaluator.EXPECTED_TRAINING_RESULT_STATUS = (
    "W29_PRIMARY_TRAINING_COMPLETED_DEVELOPMENT_PENDING"
)
evaluator.RESULT_STATUS = "W32_ALL_TRAIN_CANDIDATE_DEVELOPMENT_COMPLETED"
evaluator.RAW_LABEL = "w32_raw_all_train_candidates"


def main() -> None:
    """Run the wrapper without mutating shared evaluator state at import time."""

    original_eligible_groups = evaluator.candidate_v7.eligible_candidate_groups
    evaluator.candidate_v7.eligible_candidate_groups = all_train_candidate_groups
    try:
        evaluator.main()
    finally:
        evaluator.candidate_v7.eligible_candidate_groups = original_eligible_groups


if __name__ == "__main__":
    main()
