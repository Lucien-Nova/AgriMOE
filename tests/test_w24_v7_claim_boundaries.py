from __future__ import annotations

import copy

import pytest

from scripts import audit_uft_r2s_w24_v7_claim_boundaries as claims


def test_seen_dataset_is_never_zero_shot() -> None:
    result = claims.claim_boundary("EarthVQA", {"EarthVQA"}, overlap_excluded=True)
    assert result["classification"] == "domain_trained_supervised_held_out"
    assert result["zero_shot_allowed"] is False


def test_unseen_dataset_requires_overlap_exclusion() -> None:
    unavailable = claims.claim_boundary("AgMMU", {"CDDM"}, overlap_excluded=False)
    eligible = claims.claim_boundary("AgMMU", {"CDDM"}, overlap_excluded=True)
    assert unavailable["zero_shot_allowed"] is False
    assert eligible["classification"] == "cross_dataset_zero_shot_after_domain_training"
    assert eligible["zero_shot_allowed"] is True


def test_prior_checkpoint_metric_is_not_transferable_to_v7() -> None:
    result = claims.prior_consumption_audit(
        {"consumed": True, "checkpoint_sha256": "old"},
        current_checkpoint_sha256="v7",
    )
    assert result["checkpoint_differs_from_v7"] is True
    assert result["prior_metric_transferable_to_v7"] is False
    assert result["v7_repeat_authorized"] is False


def fixtures() -> tuple[dict, dict, dict, dict]:
    training = {"training": {"datasets": sorted(claims.EXPECTED_TRAINING_DATASETS)}}
    datasets = {
        key: {
            "manifest": {"path": key, "sha256": key, "sample_count": 1},
            "role": {
                "classification": "supervised_held_out"
                if key in {"plantexpertvqa", "earthvqa_val"}
                else "dataset_held_out_after_overlap_exclusion",
                "zero_shot_claim": False
                if key in {"plantexpertvqa", "earthvqa_val"}
                else "bounded W24 dataset-held-out",
            },
        }
        for key in (
            "plantexpertvqa",
            "earthvqa_val",
            "agromind_as",
            "agromind_co",
            "agromind_oc",
            "agromind_pdd",
            "agromind_pl",
        )
    }
    registry = {
        "status": "W24_V7_REMAINING_FORMAL_DATASETS_FROZEN",
        "shared": {"checkpoint_sha256": "v7"},
        "datasets": datasets,
    }
    marker = {"consumed": True, "checkpoint_sha256": "old"}
    return training, registry, marker, copy.deepcopy(marker)


def test_complete_audit_separates_supervised_and_cross_dataset_claims() -> None:
    result = claims.build_audit(*fixtures())
    assert result["status"] == claims.RESULT_STATUS
    assert all(result["checks"].values())
    assert result["benchmarks"]["earthvqa_official_val"]["zero_shot_allowed"] is False
    assert result["benchmarks"]["agromind_frozen_subsets"]["zero_shot_allowed"] is True


def test_audit_rejects_a_changed_training_dataset_set() -> None:
    training, registry, cddm, agmmu = fixtures()
    training["training"]["datasets"].append("AgroMind")
    with pytest.raises(ValueError, match="training dataset boundary changed"):
        claims.build_audit(training, registry, cddm, agmmu)
