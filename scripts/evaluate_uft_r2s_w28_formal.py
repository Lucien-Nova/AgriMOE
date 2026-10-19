#!/usr/bin/env python3
"""Frozen W28 decoder core for future unconsumed formal manifests."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from scripts import evaluate_uft_r2s_w24_development_choice_v6 as choice_v6
from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidate_v7
from scripts import evaluate_uft_r2s_w28_cross_fitted_prior_calibration as w28

EXPECTED_DEVELOPMENT_STATUS = w28.RESULT_STATUS


def validate_development_gate(
    result: dict[str, Any], candidate_groups: dict[str, dict[str, Any]]
) -> dict[str, str]:
    policy = result.get("policy_audit", {})
    checks = result.get("decision_checks", {})
    selector = result.get("final_selector", {})
    weight_grid = {
        str(value) for value in result.get("calibration", {}).get("weight_grid", ())
    }
    if (
        result.get("status") != EXPECTED_DEVELOPMENT_STATUS
        or result.get("paper_gate_passed") is not True
        or int(result.get("sample_count", -1)) != 1018
        or not checks
        or not all(checks.values())
        or int(policy.get("model_forwards", -1)) != 0
        or int(policy.get("parameter_updates", -1)) != 0
        or int(policy.get("retained_or_test_forwards", -1)) != 0
        or int(policy.get("formal_test_forwards", -1)) != 0
        or set(selector) != set(candidate_groups)
        or not weight_grid
        or any(str(value) not in weight_grid for value in selector.values())
    ):
        raise ValueError("W28 formal decoder lacks a frozen passing Development gate")
    normalized = {str(key): str(value) for key, value in selector.items()}
    for label in normalized.values():
        w28.parse_weight(label)
    return normalized


def candidate_counts(group: dict[str, Any]) -> tuple[int, ...]:
    entries = group.get("train_candidates", ())
    counts = tuple(int(entry["count"]) for entry in entries)
    if not counts or any(count <= 0 for count in counts):
        raise ValueError("W28 formal candidate group has invalid Train counts")
    return counts


@contextmanager
def decoder_adapter_scope(
    bridge: torch.nn.Module, adapter: torch.nn.Module, *, enabled: bool
) -> Iterator[None]:
    current = getattr(bridge, "decoder_visual_summary_adapter", None)
    if current is not adapter:
        raise RuntimeError("W28 formal bridge does not own the frozen W25 adapter")
    bridge.decoder_visual_summary_adapter = adapter if enabled else None
    try:
        yield
    finally:
        bridge.decoder_visual_summary_adapter = adapter


def adjusted_candidate_scores(
    raw_scores: Sequence[float], counts: Sequence[int], weight_label: str
) -> list[float] | None:
    weight = w28.parse_weight(weight_label)
    if math.isinf(weight):
        return None
    return candidate_v7.prior_adjusted_scores(raw_scores, counts, weight=weight)


def decode_stage2_batch(
    *,
    bridge: torch.nn.Module,
    adapter: torch.nn.Module,
    stage2_batch: Any,
    sources: Sequence[Any],
    prompts: Sequence[Any],
    decoder: str,
    group_key: str | None,
    candidate_groups: dict[str, dict[str, Any]],
    selector: dict[str, str],
) -> tuple[
    dict[str, Any],
    list[str],
    list[list[float]] | None,
    list[list[float]] | None,
    str | None,
    bool,
]:
    use_w25 = decoder == "train_candidate_likelihood"
    with decoder_adapter_scope(bridge, adapter, enabled=use_w25):
        output = bridge(stage2_batch)
        raw_rows: list[list[float]] | None = None
        adjusted_rows: list[list[float]] | None = None
        weight_label: str | None = None
        if decoder == "constrained_first_token":
            candidates = tuple(source.valid_letters for source in sources)
            raw_rows = bridge.score_candidate_first_tokens(stage2_batch, candidates)
            predictions = [
                choice_v6.select_candidate(values, scores)
                for values, scores in zip(candidates, raw_rows)
            ]
        elif decoder == "train_candidate_likelihood":
            if group_key is None or group_key not in candidate_groups:
                raise RuntimeError("W28 candidate decoder lacks a frozen group")
            if group_key not in selector:
                raise RuntimeError("W28 candidate decoder lacks a frozen selector")
            entries = candidate_groups[group_key]["train_candidates"]
            candidates_one = tuple(str(entry["answer"]) for entry in entries)
            counts = candidate_counts(candidate_groups[group_key])
            candidates = tuple(candidates_one for _ in sources)
            raw_rows = bridge.score_candidate_answers(stage2_batch, candidates)
            weight_label = selector[group_key]
            adjusted_rows = [
                adjusted_candidate_scores(scores, counts, weight_label)
                for scores in raw_rows
            ]
            if weight_label == "majority":
                majority = candidates_one[
                    max(range(len(counts)), key=lambda index: counts[index])
                ]
                predictions = [majority for _ in sources]
            else:
                if any(scores is None for scores in adjusted_rows):
                    raise RuntimeError("finite W28 prior unexpectedly lacks scores")
                predictions = [
                    choice_v6.select_candidate(candidates_one, scores)
                    for scores in adjusted_rows
                    if scores is not None
                ]
        elif decoder == "greedy_generation":
            budgets = {int(prompt.max_new_tokens) for prompt in prompts}
            if len(budgets) != 1:
                raise RuntimeError("W28 formal generation budget changed within segment")
            predictions = bridge.generate(stage2_batch, max_new_tokens=budgets.pop())
        else:
            raise ValueError(f"unknown W28 formal decoder: {decoder}")
    if getattr(bridge, "decoder_visual_summary_adapter", None) is not adapter:
        raise RuntimeError("W28 formal decoder did not restore the W25 adapter")
    return (
        output,
        predictions,
        raw_rows,
        adjusted_rows,
        weight_label,
        use_w25,
    )


__all__ = [
    "EXPECTED_DEVELOPMENT_STATUS",
    "adjusted_candidate_scores",
    "candidate_counts",
    "decode_stage2_batch",
    "decoder_adapter_scope",
    "validate_development_gate",
]
