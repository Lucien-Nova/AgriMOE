"""Fixed alpha=1 score subtraction on reference-free, source-ordered cached outputs."""

from __future__ import annotations

import copy
import math
from collections import Counter

PUBLIC_FIELDS = {
    "sample_id",
    "dataset",
    "task_category",
    "task_id",
    "answer_mode",
    "options",
    "valid_letters",
    "max_new_tokens",
    "prediction",
    "candidates",
    "candidate_scores",
    "decoder_variant",
}
IDENTITY_FIELDS = PUBLIC_FIELDS - {"prediction", "candidate_scores"}
VARIANTS = ["matched", "matched_minus_donor"]


def argmax(scores: list) -> int:
    if not scores or any(type(v) not in (int, float) or not math.isfinite(v) for v in scores):
        raise ValueError("Finite nonempty numeric scores required")
    return max(range(len(scores)), key=lambda index: scores[index])


def validate_public(row: dict) -> None:
    if set(row) != PUBLIC_FIELDS:
        raise ValueError("Expected exact reference-free source output schema")
    if not isinstance(row["prediction"], str) or row["decoder_variant"] != "aligned_native":
        raise ValueError("Unexpected source decoder or prediction schema")
    candidates, scores = row["candidates"], row["candidate_scores"]
    if (
        not isinstance(candidates, list)
        or any(not isinstance(v, str) or not v for v in candidates)
        or len(candidates) != len(set(candidates))
    ):
        raise ValueError("Candidate surfaces must be unique nonempty strings")
    if row["answer_mode"] == "generation" and candidates:
        raise ValueError("Open generation must not gain candidate restrictions")
    if candidates:
        if not isinstance(scores, list) or len(scores) != len(candidates):
            raise ValueError("Candidate/score count mismatch")
        if row["prediction"] != candidates[argmax(scores)]:
            raise ValueError("Source candidate prediction differs from first-index argmax")
    elif scores is not None:
        raise ValueError("Unconstrained generation must have null candidate scores")


def transform_pair(matched: dict, donor: dict) -> tuple[dict, dict]:
    """No alpha, answer, donor selection, task filter or metric is accepted here."""
    validate_public(matched)
    validate_public(donor)
    if any(
        type(matched[k]) is not type(donor[k]) or matched[k] != donor[k] for k in IDENTITY_FIELDS
    ):
        raise ValueError("Matched/donor public identity or candidate order differs")
    result = copy.deepcopy(matched)
    candidates = matched["candidates"]
    detail = {
        "sample_id": matched["sample_id"],
        "dataset": matched["dataset"],
        "task_category": matched["task_category"],
        "answer_mode": matched["answer_mode"],
        "has_candidates": bool(candidates),
        "prediction_changed": False,
    }
    if not candidates:
        detail["reason"] = "Unconstrained path retains original matched generation verbatim"
        return result, detail
    scores = [
        float(left) - float(right)
        for left, right in zip(matched["candidate_scores"], donor["candidate_scores"])
    ]
    winner = argmax(scores)
    result["prediction"] = candidates[winner]
    result["candidate_scores"] = scores
    result["decoder_variant"] = "aligned_native_matched_minus_donor"
    order = sorted(scores, reverse=True)
    detail.update(
        candidates=copy.deepcopy(candidates),
        matched_scores=copy.deepcopy(matched["candidate_scores"]),
        donor_scores=copy.deepcopy(donor["candidate_scores"]),
        difference_scores=scores,
        matched_winner_index=argmax(matched["candidate_scores"]),
        donor_winner_index=argmax(donor["candidate_scores"]),
        difference_winner_index=winner,
        difference_top_margin=order[0] - order[1] if len(order) > 1 else None,
        difference_top_tie_count=sum(v == scores[winner] for v in scores),
        prediction_changed=result["prediction"] != matched["prediction"],
    )
    return result, detail


def transform_cohort(matched: list[dict], donor: list[dict], *, expected_count: int):
    if (
        len(matched) != expected_count
        or len(donor) != expected_count
        or len({row["sample_id"] for row in matched}) != expected_count
    ):
        raise ValueError("Complete unique fixed cohort required; no subset selection")
    transformed, details = [], []
    for left, right in zip(matched, donor):
        row, detail = transform_pair(left, right)
        transformed.append(row)
        details.append(detail)
    return {"matched": copy.deepcopy(matched), "matched_minus_donor": transformed}, details


def public_summary(details: list[dict]) -> dict:
    candidates = [row for row in details if row["has_candidates"]]
    return {
        "sample_count": len(details),
        "candidate_request_count": len(candidates),
        "unchanged_unconstrained_request_count": len(details) - len(candidates),
        "candidate_counts_by_mode": dict(Counter(row["answer_mode"] for row in candidates)),
        "prediction_changed_count": sum(row["prediction_changed"] for row in details),
        "top_tie_count": sum(row["difference_top_tie_count"] > 1 for row in candidates),
        "top_margin_le_1e_4_count": sum(
            row["difference_top_margin"] is not None and row["difference_top_margin"] <= 1e-4
            for row in candidates
        ),
    }


def diagnostic_screen(difference: dict) -> dict:
    modes = difference["answer_mode"]
    criteria = {
        "macro_strictly_better": difference["macro_dataset_task"] > 0,
        "short_not_lower": modes["short"] >= 0,
        "generation_not_lower": modes["generation"] >= 0,
        "no_mode_drop_over_002": all(v >= -0.02 for v in modes.values()),
        "no_dataset_drop_over_003": all(v >= -0.03 for v in difference["dataset"].values()),
    }
    return {
        "criteria": criteria,
        "favorable_diagnostic_signal": all(criteria.values()),
        "automatic_promotion": False,
        "automatic_training": False,
    }
