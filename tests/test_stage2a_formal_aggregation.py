from __future__ import annotations

import hashlib
import math

import pytest
import torch

from scripts.aggregate_stage2a_formal_seeds import (
    MODES,
    POST_REGISTRATION_MARKER,
    _protocol_matches_locked_sha,
    _validate_attention,
    assert_finite_json,
    evaluate_gate,
    find_log_failures,
    select_median_seed,
)


def passing_scores() -> dict[str, dict[int, float]]:
    seeds = (20260802, 20260803, 20260804)
    values = {
        "fixed": (0.50, 0.51, 0.52),
        "task": (0.54, 0.55, 0.56),
        "concept": (0.57, 0.58, 0.59),
        "no-task": (0.60, 0.66, 0.61),
        "no-concept": (0.56, 0.57, 0.58),
        "full": (0.65, 0.64, 0.67),
    }
    return {
        mode: dict(zip(seeds, values[mode]))
        for mode in MODES
    }


def test_formal_gate_uses_all_three_registered_comparisons() -> None:
    scores = passing_scores()
    separations = {20260802: 0.1, 20260803: 0.2, 20260804: 0.3}

    checks, deltas = evaluate_gate(scores, separations, artifacts_complete=True)

    assert all(checks.values())
    assert deltas["fixed"]["mean"] > 0
    assert deltas["no-task"]["mean"] > 0
    assert deltas["no-concept"]["mean"] > 0


def test_formal_gate_rejects_a_nonpositive_no_task_mean() -> None:
    scores = passing_scores()
    scores["no-task"] = {20260802: 0.70, 20260803: 0.70, 20260804: 0.70}
    separations = {20260802: 0.1, 20260803: 0.2, 20260804: 0.3}

    checks, _ = evaluate_gate(scores, separations, artifacts_complete=True)

    assert not checks["full_minus_no_task_mean_positive"]


def test_median_seed_selection_does_not_select_best_seed() -> None:
    full_scores = {20260802: 0.73, 20260803: 0.69, 20260804: 0.72}

    assert select_median_seed(full_scores) == 20260804


def test_log_scan_does_not_confuse_info_with_infinity() -> None:
    assert find_log_failures("2026 INFO vlm loss=0.2") == []
    assert find_log_failures("2026 INFO vlm loss=Inf") == ["Inf"]
    assert find_log_failures("Traceback (most recent call last):")


def test_nonfinite_json_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite scalar"):
        assert_finite_json({"metric": math.nan})


def test_rgb_attention_allows_only_the_wavelength_nan_mask(tmp_path) -> None:
    payload = {
        "cross_attention": torch.ones(1),
        "modality_attention": torch.ones(1),
        "band_attention": torch.ones(1),
        "token_wavelengths": torch.full((1,), float("nan")),
        "query_type_mask": torch.ones(1, dtype=torch.long),
        "sample_ids": ("rgb-1",),
    }
    path = tmp_path / "attention.pt"
    torch.save(payload, path)

    assert len(_validate_attention(path, rgb_only=True)) == 64

    payload["cross_attention"] = torch.full((1,), float("nan"))
    torch.save(payload, path)
    with pytest.raises(ValueError, match="non-finite tensor"):
        _validate_attention(path, rgb_only=True)


def test_protocol_hash_preserves_the_frozen_prefix_after_results(tmp_path) -> None:
    frozen = b"pre-registered protocol\n"
    expected_sha256 = hashlib.sha256(frozen).hexdigest()
    path = tmp_path / "protocol.md"
    path.write_bytes(frozen + POST_REGISTRATION_MARKER + b"\nformal results\n")

    assert _protocol_matches_locked_sha(path, expected_sha256)

    path.write_bytes(b"changed protocol\n" + POST_REGISTRATION_MARKER + b"\nformal results\n")
    assert not _protocol_matches_locked_sha(path, expected_sha256)
