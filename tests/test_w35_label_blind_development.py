import json
from types import SimpleNamespace

import pytest
import torch

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    Stage2Collator,
    Stage2Sample,
    VisionLanguageSample,
)
from agrimoe.data.semantics import CONCEPT_FIELDS
from scripts.evaluate_w35_label_blind_development import (
    ROOT,
    inference_batch,
    load_progress,
    replay_positions,
    validate_config,
)


def test_inference_boundary_strips_answers_and_all_annotation_concepts():
    sample = VisionLanguageSample(
        Stage2Sample("fixture", torch.ones(1, 256), torch.zeros(1, dtype=torch.long),
                     AgriculturalSemantics(task_id=1, task_description="plant identification",
                                           crop=("tomato",), disease=("blight",))),
        "What crop?", "tomato", "short",
    )
    prompt = SimpleNamespace(user="What crop? Answer briefly.", answer_mode="short",
                             options=(), valid_letters=())
    categories = {field: () for field in CONCEPT_FIELDS}
    categories.update(crop=("tomato",), disease=("blight",))
    collator = Stage2Collator(ConceptVocabulary("fixture", categories))
    blind = inference_batch(sample, prompt, collator)
    assert blind.answers == ("",)
    assert not blind.stage2.concept_mask.any()
    assert not blind.stage2.concept_targets.any()
    assert blind.stage2.task_ids.tolist() == [1]
    assert torch.equal(blind.stage2.visual_tokens[0], sample.stage2.visual_tokens)
    assert sample.answer == "tomato" and sample.stage2.semantics.crop == ("tomato",)
    replay = inference_batch(sample, prompt, collator, clear_concepts=False)
    assert replay.answers == ("",) and replay.stage2.concept_targets.sum() == 2


def test_replay_selection_is_fixed_by_identity_not_prediction_or_score():
    rows = [
        {"sample_id": name, "dataset": "d", "task_category": task, "answer_mode": "short"}
        for name, task in (("z", "a"), ("b", "b"), ("a", "a"))
    ]
    assert replay_positions(rows) == [2, 1]


def test_frozen_replay_covers_all_26_dataset_task_mode_buckets():
    report = json.loads((
        ROOT / "outputs/uft_r2s_w35_answer_mode_development_eval_v1/result.json"
    ).read_text())
    rows = report["generation_predictions"]
    selected = replay_positions(rows)
    assert len(selected) == 26
    assert {rows[i]["dataset"] for i in selected} == {row["dataset"] for row in rows}
    assert len({(r["dataset"], r["task_category"]) for r in rows}) == 24


def test_progress_requires_exact_prefix_and_reference_contract(tmp_path):
    path = tmp_path / "progress.jsonl"
    expected = [{"sample_id": "a", "reference": "yes", "prompt_sha256": "h"}]
    assert load_progress(path, expected) == []
    path.write_text(json.dumps({**expected[0], "prediction": "no"}) + "\n")
    assert len(load_progress(path, expected)) == 1
    with pytest.raises(ValueError):
        load_progress(path, [{**expected[0], "reference": "no"}])
    with pytest.raises(ValueError):
        load_progress(path, [])


def test_policy_forbids_training_test_selector_and_cohort_reduction():
    config = {
        "status": "W35_FROZEN_LABEL_BLIND_DEVELOPMENT_REGISTERED",
        "test_allowed": False, "holdout_allowed": False, "w36_allowed": False,
        "parameter_updates": 0, "sample_count": 4867, "candidate_sample_count": 1018,
        "replay_sample_count": 26, "batch_size": 1, "seed": 20260830,
        "input_concepts": "unavailable", "reference_passed_to_model": False,
        "decoder": "generation_plus_train_only_candidate_likelihood_no_prior",
    }
    validate_config(config)
    for key, value in (("test_allowed", True), ("holdout_allowed", True), ("w36_allowed", True),
                       ("parameter_updates", 1), ("sample_count", 100),
                       ("input_concepts", "oracle"), ("reference_passed_to_model", True)):
        with pytest.raises((ValueError, PermissionError)):
            validate_config({**config, key: value})
