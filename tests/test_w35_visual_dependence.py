import copy
from dataclasses import replace

import pytest
import torch

from agrimoe.data import AgriculturalSemantics, ConceptVocabulary, Stage2Collator, Stage2Sample
from agrimoe.data.semantics import CONCEPT_FIELDS
from scripts.w35_complete_monitor_audit import blind_monitor_batch
from scripts.w35_monitor_case_inference import predict_public_variants
from scripts.w35_structured_output_audit import VARIANTS
from scripts.w35_visual_dependence import (
    assert_visual_only_change,
    build_donor_plan,
    describe_visual_record,
    paired_visual_summary,
    predict_aligned_native,
    visual_intervention_batch,
    visual_pair_distance,
)


class PublicSample:
    def __init__(self, sid, value, group=None):
        self.stage2 = Stage2Sample(
            sample_id=sid, visual_tokens=torch.full((2, 3), float(value)),
            modality_ids=torch.zeros(2, dtype=torch.long),
            semantics=AgriculturalSemantics(task_id=1, task_description="public task"),
            text_embedding=torch.tensor([float(value), 2.0]), pair_id=group or sid,
            token_type_ids=torch.zeros(2, dtype=torch.long),
            token_wavelengths=torch.full((2,), float("nan")),
        )
        self.question, self.answer_mode = "Target public question", "short"
        self.options, self.valid_letters = (), ()

    @property
    def answer(self):
        raise AssertionError("Reference accessed")


def record(sid, value, group=None):
    sample = PublicSample(sid, value, group)
    return {"sample": sample, "metadata": {"dataset": "dataset", "task_category": "task",
                                          "task_id": 1, "answer_mode": "short"}}


def descriptor(sid, value, group=None):
    r = record(sid, value, group)
    return describe_visual_record(r, group_id=r["sample"].stage2.pair_id)


def test_descriptors_and_donors_never_read_reference():
    targets = [descriptor("t1", 1), descriptor("t2", 2)]
    donors = [descriptor("d1", 3), descriptor("d2", 4), descriptor("d3", 5)]
    plan = build_donor_plan(targets, donors, seed=1)
    assert [row["target_sample_id"] for row in plan] == ["t1", "t2"]
    assert len({row["donor_sample_id"] for row in plan}) == 2
    assert all(row["target_visual_sha256"] != row["donor_visual_sha256"] for row in plan)
    shuffled = build_donor_plan(targets[::-1], donors[::-1], seed=1)
    assert {row["target_sample_id"]: row for row in plan} == {
        row["target_sample_id"]: row for row in shuffled}


@pytest.mark.parametrize("kind", ["same_group", "same_tensor", "wrong_task", "wrong_layout"])
def test_invalid_donor_never_silently_drops_a_target(kind):
    target, donor = descriptor("t", 1), descriptor("d", 2)
    key = {"same_group": "group_id", "same_tensor": "visual_sha256",
           "wrong_task": "task_id", "wrong_layout": "visual_layout_sha256"}[kind]
    donor[key] = target[key] if kind.startswith("same") else 9 if kind == "wrong_task" else "f" * 64
    with pytest.raises(ValueError, match="No distinct"):
        build_donor_plan([target], [donor], seed=1)


def test_insufficient_distinct_images_fail_even_with_different_sample_ids():
    targets = [descriptor("t1", 1), descriptor("t2", 2)]
    donors = [descriptor("d1", 3, "shared"), descriptor("d2", 4, "shared")]
    with pytest.raises(ValueError, match="Insufficient"):
        build_donor_plan(targets, donors, seed=1)


def test_donor_image_capacity_is_shared_across_answer_modes():
    targets = [descriptor("t1", 1), descriptor("t2", 2)]
    donors = [descriptor("d1", 3, "shared"), descriptor("d2", 4, "shared")]
    targets[1]["answer_mode"] = donors[1]["answer_mode"] = "numeric"
    with pytest.raises(ValueError, match="Insufficient"):
        build_donor_plan(targets, donors, seed=1)
    alternative = descriptor("d3", 5, "other")
    alternative["answer_mode"] = "numeric"
    plan = build_donor_plan(targets, donors + [alternative], seed=1)
    assert len({entry["donor_group_id"] for entry in plan}) == 2


def test_matching_can_reassign_donors_under_exclusion_constraints():
    targets = [descriptor("t1", 1, "g1"), descriptor("t2", 2, "g2")]
    donors = [descriptor("d1", 3, "g1"), descriptor("d2", 4, "g3")]
    for seed in range(10):
        plan = build_donor_plan(targets, donors, seed=seed)
        assert {r["target_sample_id"]: r["donor_sample_id"] for r in plan} == {
            "t1": "d2", "t2": "d1"}


@pytest.mark.parametrize("kind", ["answer", "duplicate", "digest"])
def test_descriptor_drift_is_rejected(kind):
    targets, donors = [descriptor("t", 1)], [descriptor("d", 2)]
    if kind == "answer":
        donors[0]["answer"] = "must not be admitted"
    elif kind == "duplicate":
        donors.append(donors[0])
    else:
        donors[0]["visual_sha256"] = "broken"
    with pytest.raises(ValueError):
        build_donor_plan(targets, donors, seed=1)


def collator():
    vocabulary = ConceptVocabulary(version="test", categories={key: () for key in CONCEPT_FIELDS})
    return Stage2Collator(vocabulary)


def test_only_visual_tokens_change_not_question_text_or_metadata():
    target, donor = PublicSample("t", 1), PublicSample("d", 2)
    donor.question = "Donor question must not replace the target question"
    original = blind_monitor_batch(target, collator())
    changed = visual_intervention_batch(target, donor, collator(),
                                        target_group_id="t", donor_group_id="d")
    assert_visual_only_change(original, changed)
    assert changed.questions == (target.question,)
    assert torch.equal(changed.stage2.text_embeddings, original.stage2.text_embeddings)
    assert torch.equal(changed.stage2.visual_tokens[0], donor.stage2.visual_tokens)
    assert changed.stage2.sample_ids == ("t",)
    assert changed.stage2.pair_ids == ("t",)
    assert changed.answers == ("",)
    assert torch.equal(target.stage2.visual_tokens, torch.ones(2, 3))
    distance = visual_pair_distance(original, changed)
    assert distance["relative_l2"] == pytest.approx(1.0)
    assert distance["global_cosine"] == pytest.approx(1.0)
    assert distance["mean_token_cosine"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Nonvisual"):
        assert_visual_only_change(original, replace(changed, questions=("changed",)))
    with pytest.raises(ValueError, match="Nonvisual Stage2"):
        assert_visual_only_change(original, replace(changed, stage2=replace(
            changed.stage2, text_embeddings=changed.stage2.text_embeddings + 1)))
    with pytest.raises(ValueError, match="did not change"):
        assert_visual_only_change(original, original)


def test_distance_refuses_degenerate_visual_input():
    target, donor = PublicSample("t", 0), PublicSample("d", 2)
    matched = blind_monitor_batch(target, collator())
    changed = visual_intervention_batch(target, donor, collator(),
                                        target_group_id="t", donor_group_id="d")
    with pytest.raises(ValueError, match="zero-norm"):
        visual_pair_distance(matched, changed)


@pytest.mark.parametrize("kind", ["modality", "type", "wavelength", "dtype", "group"])
def test_intervention_refuses_other_visual_metadata_changes(kind):
    target, donor = PublicSample("t", 1), PublicSample("d", 2)
    if kind == "modality":
        donor.stage2 = replace(donor.stage2, modality_ids=torch.ones(2, dtype=torch.long))
    elif kind == "type":
        donor.stage2 = replace(donor.stage2, token_type_ids=torch.ones(2, dtype=torch.long))
    elif kind == "wavelength":
        donor.stage2 = replace(donor.stage2, token_wavelengths=torch.ones(2))
    elif kind == "dtype":
        donor.stage2 = replace(donor.stage2, visual_tokens=donor.stage2.visual_tokens.double())
    with pytest.raises(ValueError):
        visual_intervention_batch(target, donor, collator(), target_group_id="t",
                                  donor_group_id="t" if kind == "group" else "d")


class FakeModel:
    def generate(self, batch, max_new_tokens):
        assert not any(batch.answers)
        return ["generated"]

    def score_candidate_answers(self, batch, candidates):
        assert not any(batch.answers)
        return [[float(i) for i in range(len(candidates[0]))]]


@pytest.mark.parametrize("mode", ["short", "generation", "choice"])
def test_single_variant_has_exact_source_aligned_prediction(mode):
    sample = PublicSample("t", 1)
    sample.answer_mode = mode
    batch = blind_monitor_batch(sample, collator())
    plan = {"answer_mode": mode, "max_new_tokens": {"short": 32, "generation": 96,
                                                    "choice": 4}[mode],
            "candidates": {variant: [] for variant in VARIANTS}}
    if mode == "short":
        plan["candidates"] = {"canonical_native": ["no", "yes"],
                              "aligned_native": ["No", "Yes"],
                              "aligned_choice_constrained": ["No", "Yes"]}
    expected, _ = predict_public_variants(FakeModel(), batch, plan)
    actual, calls = predict_aligned_native(FakeModel(), batch, plan)
    assert actual == expected["aligned_native"]
    assert calls == {"generation_calls": int(mode != "short"),
                     "candidate_score_calls": int(mode == "short")}
    with pytest.raises(ValueError):
        predict_aligned_native(FakeModel(), batch, {**plan, "reference": "poison"})


def row(sid, prediction, scores=None):
    return {"sample_id": sid, "dataset": "dataset", "task_category": "task", "task_id": 1,
            "answer_mode": "generation" if scores is None else "short", "prediction": prediction,
            "candidates": [] if scores is None else ["No", "Yes"], "candidate_scores": scores}


def test_paired_summary_is_label_free_and_keeps_denominators():
    matched = [row("1", "No", [2., 1.]), row("2", "same")]
    altered = [row("1", "Yes", [0., 2.]), row("2", "same")]
    result = paired_visual_summary(matched, altered)
    overall = result["overall"]
    assert overall["sample_count"] == 2
    assert overall["raw_prediction_changed_rate"] == 0.5
    assert overall["candidate_sample_count"] == 1
    assert overall["candidate_winner_changed_rate"] == 1.0
    assert overall["mean_sample_absolute_candidate_score_change"] == 1.5
    assert overall["mean_top_two_margin_change"] == 1.0
    assert result["by_answer_mode"]["generation"]["candidate_winner_changed_rate"] is None


@pytest.mark.parametrize("kind", ["missing", "id", "candidates", "nan", "duplicate"])
def test_paired_summary_refuses_unpaired_or_corrupt_inputs(kind):
    matched = [row("1", "No", [2., 1.]), row("2", "same")]
    altered = copy.deepcopy(matched)
    if kind == "missing":
        altered.pop()
    elif kind == "id":
        altered[0]["sample_id"] = "wrong"
    elif kind == "candidates":
        altered[0]["candidates"].reverse()
    elif kind == "nan":
        altered[0]["candidate_scores"][0] = float("nan")
    else:
        matched[1] = matched[0]
        altered = matched
    with pytest.raises(ValueError):
        paired_visual_summary(matched, altered)
