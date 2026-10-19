from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from scripts import audit_uft_r2s_w24_train_only_candidates_v7 as candidate_v7


def sample(sample_id: str, answer: str) -> SimpleNamespace:
    return SimpleNamespace(stage2=SimpleNamespace(sample_id=sample_id), answer=answer)


def item(dataset: str, task_id: int, answer_mode: str) -> dict:
    return {
        "dataset": dataset,
        "task_id": task_id,
        "answer_mode": answer_mode,
    }


def test_candidate_audit_uses_train_answers_and_hashes_development_misses() -> None:
    samples = {
        "train": [sample("train-0", "0"), sample("train-1", "1")],
        "development": [sample("dev-0", "1"), sample("dev-1", "2")],
    }
    metadata = {
        partition: [item("EarthVQA", 3, "numeric") for _ in selected]
        for partition, selected in samples.items()
    }

    result = candidate_v7.audit_candidate_spaces(
        samples,
        metadata,
        maximum_candidates=8,
        minimum_development_coverage=0.5,
    )

    group = result["groups"][0]
    assert [entry["answer"] for entry in group["train_candidates"]] == ["0", "1"]
    assert "2" not in str(group["train_candidates"])
    assert group["development_covered_count"] == 1
    assert group["development_coverage"] == 0.5
    assert group["eligible_for_candidate_decoding"] is True
    missing = group["development_missing_reference_hashes"][0]
    assert set(missing) == {"answer_sha256", "count"}
    assert missing["answer_sha256"] == hashlib.sha256(b"2").hexdigest()


def test_candidate_audit_rejects_split_overlap_and_misalignment() -> None:
    samples = {
        "train": [sample("shared", "yes")],
        "development": [sample("shared", "no")],
    }
    metadata = {
        partition: [item("EarthVQA", 1, "short")]
        for partition in samples
    }
    with pytest.raises(ValueError, match="sample IDs overlap"):
        candidate_v7.audit_candidate_spaces(
            samples,
            metadata,
            maximum_candidates=8,
            minimum_development_coverage=1.0,
        )

    samples["development"] = []
    with pytest.raises(ValueError, match="samples and metadata are misaligned"):
        candidate_v7.audit_candidate_spaces(
            samples,
            metadata,
            maximum_candidates=8,
            minimum_development_coverage=1.0,
        )


def test_candidate_audit_eligibility_requires_frozen_coverage_and_size() -> None:
    samples = {
        "train": [sample("train-a", "yes"), sample("train-b", "no")],
        "development": [sample("dev-a", "yes"), sample("dev-b", "maybe")],
    }
    metadata = {
        partition: [item("EarthVQA", 1, "short") for _ in selected]
        for partition, selected in samples.items()
    }

    low_coverage = candidate_v7.audit_candidate_spaces(
        samples,
        metadata,
        maximum_candidates=2,
        minimum_development_coverage=1.0,
    )
    assert low_coverage["groups"][0]["eligible_for_candidate_decoding"] is False

    too_many = candidate_v7.audit_candidate_spaces(
        samples,
        metadata,
        maximum_candidates=1,
        minimum_development_coverage=0.5,
    )
    assert too_many["groups"][0]["eligible_for_candidate_decoding"] is False


def test_artifact_identity_ignores_metadata_but_requires_path_and_sha() -> None:
    frozen = {"path": "index.json", "sha256": "frozen"}
    described = {**frozen, "partitions": ["train", "development"]}

    assert candidate_v7.same_artifact_identity(frozen, described)
    assert not candidate_v7.same_artifact_identity(
        frozen, {**described, "sha256": "changed"}
    )
    assert not candidate_v7.same_artifact_identity(
        frozen, {**described, "path": "other.json"}
    )
