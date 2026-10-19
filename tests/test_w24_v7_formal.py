from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts import evaluate_uft_r2s_w24_v7_formal as formal_v7


def source(
    dataset: str,
    category: str,
    mode: str,
    *,
    letters: tuple[str, ...] = (),
) -> SimpleNamespace:
    return SimpleNamespace(
        dataset=dataset,
        task_category=category,
        answer_mode=mode,
        valid_letters=letters,
        question="Question?",
        options=tuple(f"option {letter}" for letter in letters),
        image_labels=(),
        image_paths=(),
    )


def test_source_task_id_reuses_frozen_unified_mappings() -> None:
    assert formal_v7.source_task_id(
        source("EarthVQA", "Basic Counting", "numeric_range")
    ) == 7
    assert formal_v7.source_task_id(
        source("EarthVQA", "Reasoning-based Counting", "numeric")
    ) == 9
    assert formal_v7.source_task_id(
        source("PlantExpertVQA", "Plant Species Identification", "short")
    ) == 1
    assert formal_v7.source_task_id(
        source("PlantExpertVQA", "General Health Assessment", "short")
    ) == 2
    assert formal_v7.source_task_id(source("AgroMind", "AS", "short")) is None


def test_decoder_plan_uses_choice_then_train_candidates_then_generation() -> None:
    groups = {
        "EarthVQA::7::numeric_range": {"train_candidates": []},
    }
    assert formal_v7.decoder_plan(
        source("AgMMU", "species", "choice", letters=("A", "B")), groups
    ) == ("constrained_first_token", None)
    assert formal_v7.decoder_plan(
        source("EarthVQA", "Basic Counting", "numeric_range"), groups
    ) == ("train_candidate_likelihood", "EarthVQA::7::numeric_range")
    assert formal_v7.decoder_plan(
        source("EarthVQA", "Comprehensive Analysis", "short"), groups
    ) == ("greedy_generation", None)
    with pytest.raises(ValueError, match="lacks valid letters"):
        formal_v7.decoder_plan(source("AgMMU", "species", "choice"), groups)


def test_decoder_segments_are_deterministic_and_preserve_source_positions() -> None:
    groups = {
        "EarthVQA::7::numeric_range": {"train_candidates": []},
    }
    sources = [
        source("EarthVQA", "Basic Counting", "numeric_range"),
        source("AgMMU", "species", "choice", letters=("A", "B")),
        source("AgroMind", "AS", "short"),
        source("EarthVQA", "Basic Counting", "numeric_range"),
    ]
    assert formal_v7.decoder_segments(sources, groups) == [
        (("constrained_first_token", None, None), [1]),
        (("greedy_generation", None, 32), [2]),
        (
            ("train_candidate_likelihood", "EarthVQA::7::numeric_range", None),
            [0, 3],
        ),
    ]


def test_decoder_segments_separate_mixed_generation_budgets() -> None:
    sources = [
        source("AgroMind", "PL", "numeric"),
        source("AgroMind", "PL", "short"),
        source("AgroMind", "PL", "generation"),
        source("AgroMind", "PL", "numeric_range"),
    ]
    assert formal_v7.decoder_segments(sources, {}) == [
        (("greedy_generation", None, 16), [0, 3]),
        (("greedy_generation", None, 32), [1]),
        (("greedy_generation", None, 96), [2]),
    ]


class FakeBridge:
    def __call__(self, batch: object) -> dict[str, object]:
        return {"batch": batch}

    def score_candidate_first_tokens(
        self, batch: object, candidates: tuple[tuple[str, ...], ...]
    ) -> list[list[float]]:
        assert candidates == (("A", "B"),)
        return [[-2.0, -1.0]]

    def score_candidate_answers(
        self, batch: object, candidates: tuple[tuple[str, ...], ...]
    ) -> list[list[float]]:
        assert candidates == (("low", "high"),)
        return [[-0.5, -1.5]]

    def generate(self, batch: object, *, max_new_tokens: int) -> list[str]:
        assert max_new_tokens == 64
        return ["generated"]


@pytest.mark.parametrize(
    ("decoder", "group", "sample", "expected", "has_scores"),
    [
        (
            "constrained_first_token",
            None,
            source("AgMMU", "species", "choice", letters=("A", "B")),
            "B",
            True,
        ),
        (
            "train_candidate_likelihood",
            "EarthVQA::7::numeric_range",
            source("EarthVQA", "Basic Counting", "numeric_range"),
            "low",
            True,
        ),
        (
            "greedy_generation",
            None,
            source("AgroMind", "AS", "generation"),
            "generated",
            False,
        ),
    ],
)
def test_decode_stage2_batch_covers_each_frozen_decoder(
    decoder: str,
    group: str | None,
    sample: SimpleNamespace,
    expected: str,
    has_scores: bool,
) -> None:
    output, predictions, scores = formal_v7.decode_stage2_batch(
        bridge=FakeBridge(),
        stage2_batch=object(),
        sources=[sample],
        prompts=[SimpleNamespace(max_new_tokens=64)],
        decoder=decoder,
        group_key=group,
        candidate_groups={
            "EarthVQA::7::numeric_range": {
                "train_candidates": [{"answer": "low"}, {"answer": "high"}]
            }
        },
    )
    assert "batch" in output
    assert predictions == [expected]
    assert (scores is not None) is has_scores


def test_formal_identity_binds_decoder_sequence_and_v7_artifacts() -> None:
    identity = formal_v7.formal_identity(
        protocol_sha256="protocol",
        dataset="earthvqa_val",
        manifest_sha256="manifest",
        checkpoint_sha256="checkpoint",
        development_result_sha256="development",
        candidate_audit_sha256="candidates",
        sample_ids=["one", "two"],
        decoder_rows=["one\ttrain", "two\tgenerate"],
        batch_size=4,
        marker_sha256="marker",
    )
    assert identity["development_result_sha256"] == "development"
    assert identity["candidate_audit_sha256"] == "candidates"
    assert identity["decoder_sequence_sha256"]


def test_validate_development_gate_requires_pass_and_zero_formal_forward() -> None:
    result = {
        "format_version": 1,
        "status": "W24_V7_DEVELOPMENT_TRAIN_CANDIDATE_COMPLETED",
        "structured_gate_passed": True,
        "sample_count": 1018,
        "decision_checks": {"all": True},
        "policy_audit": {
            "formal_test_forwards": 0,
            "retained_or_test_forwards": 0,
            "parameter_updates": 0,
        },
    }
    formal_v7.validate_development_gate(result)

    result["policy_audit"]["formal_test_forwards"] = 1
    with pytest.raises(ValueError, match="crossed the formal/Test boundary"):
        formal_v7.validate_development_gate(result)
