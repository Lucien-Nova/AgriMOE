import copy
from types import SimpleNamespace

import pytest
import torch

from scripts.w35_monitor_case_inference import (
    predict_public_variants,
    validate_delta_header,
    validate_plan_rebinding,
)
from scripts.w35_structured_output_audit import VARIANTS


class Model:
    def __init__(self):
        self.generated, self.scored = 0, 0

    def generate(self, batch, max_new_tokens):
        assert batch.answers == ("",)
        self.generated += 1
        return ["native answer"]

    def score_candidate_answers(self, batch, candidates):
        assert batch.answers == ("",)
        self.scored += 1
        return [[-2.0, -1.0]]


def batch(mode):
    return SimpleNamespace(answers=("",), answer_modes=(mode,),
                           stage2=SimpleNamespace(concept_mask=torch.zeros(1, dtype=torch.bool)))


def plan(mode="short"):
    return {"answer_mode": mode, "max_new_tokens": 32 if mode == "short" else 96,
            "candidates": {v: [] for v in VARIANTS}}


def test_generation_is_shared_and_all_variants_reported():
    model = Model()
    output, calls = predict_public_variants(model, batch("generation"), plan("generation"))
    assert set(output) == set(VARIANTS)
    assert all(v["prediction"] == "native answer" for v in output.values())
    assert calls == {"generation_calls": 1, "candidate_score_calls": 0}
    assert model.generated == 1


def test_identical_candidates_score_once_with_no_reference_selection():
    p = plan()
    p["candidates"][VARIANTS[0]] = ["no", "yes"]
    p["candidates"][VARIANTS[1]] = ["no", "yes"]
    model = Model()
    output, calls = predict_public_variants(model, batch("short"), p)
    assert output[VARIANTS[0]]["prediction"] == output[VARIANTS[1]]["prediction"] == "yes"
    assert output[VARIANTS[2]]["prediction"] == "native answer"
    assert calls == {"generation_calls": 1, "candidate_score_calls": 1}


@pytest.mark.parametrize("kind", ["reference", "batch_answer", "concept", "limit", "mode"])
def test_input_boundary_violations_rejected(kind):
    p, b = plan(), batch("short")
    if kind == "reference":
        p["reference"] = "gold"
    elif kind == "batch_answer":
        b.answers = ("gold",)
    elif kind == "concept":
        b.stage2.concept_mask[0] = True
    elif kind == "limit":
        p["max_new_tokens"] = 96
    else:
        b.answer_modes = ("generation",)
    model = Model()
    with pytest.raises(ValueError):
        predict_public_variants(model, b, p)
    assert model.generated == model.scored == 0


def test_delta_requires_exact_arm_step_config_and_parent():
    case, parent = {"name": "original_adapter_lr", "optimizer_updates": 10}, {"sha256": "parent"}
    delta = {"format_version": 1, "config_sha256": "training", "parent": parent,
             "arm": case["name"], "optimizer_updates": 10, "model_state": {"x": [1]}}
    validate_delta_header(delta, case, "training", parent)
    for key in ("arm", "optimizer_updates", "config_sha256", "parent"):
        wrong = copy.deepcopy(delta)
        wrong[key] = "wrong"
        with pytest.raises(ValueError):
            validate_delta_header(wrong, case, "training", parent)


def test_rebinding_allows_only_resource_metadata_changes():
    old = {"train_phase": {"lr": 1e-6}, "seed": 1, "output": "old", "cuda_memory_fraction": .6}
    new = {**old, "output": "new", "cuda_memory_fraction": .45}
    validate_plan_rebinding(old, new)
    with pytest.raises(ValueError):
        validate_plan_rebinding(old, {**new, "seed": 2})
    with pytest.raises(ValueError):
        validate_plan_rebinding(old, {**new, "train_phase": {"lr": 2e-6}})
