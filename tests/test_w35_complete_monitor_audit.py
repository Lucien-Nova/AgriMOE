import copy
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from agrimoe.data import AgriculturalSemantics
from agrimoe.evaluation.formal_vlm import build_formal_prompt
from scripts.w35_complete_monitor_audit import (
    TOKEN_LIMITS,
    blind_monitor_batch,
    common_step_cases,
    public_monitor_plan,
)
from scripts.w35_lr_control import ARMS


@dataclass(frozen=True)
class Stage:
    sample_id: str = "sample"
    semantics: object = None


class PoisonedSample:
    stage2 = Stage(semantics=AgriculturalSemantics(task_id=8, task_description="public"))
    question = "Public question"
    answer_mode = "generation"
    options = ()
    valid_letters = ()

    @property
    def answer(self):
        raise AssertionError("Reference was read while constructing inference")


@pytest.mark.parametrize("mode", list(TOKEN_LIMITS))
def test_all_modes_are_reference_blind(mode):
    sample = PoisonedSample()
    sample.answer_mode = mode
    if mode == "choice":
        sample.options, sample.valid_letters = ("Rice", "Corn"), ("A", "B")
    meta = {"dataset": "public", "task_category": "task_8", "task_id": 8}
    plan = public_monitor_plan(sample, meta, {})
    assert plan["max_new_tokens"] == TOKEN_LIMITS[mode]
    formal = build_formal_prompt(sample.question, answer_mode=mode,
                                 options=sample.options, valid_letters=sample.valid_letters)
    assert formal.max_new_tokens == plan["max_new_tokens"]
    assert "reference" not in plan
    if mode == "generation":
        assert all(not v for v in plan["candidates"].values())

    def collator(samples):
        assert samples[0].semantics.task_id == 8
        return SimpleNamespace(concept_mask=torch.zeros(1, dtype=torch.bool))
    batch = blind_monitor_batch(sample, collator)
    assert batch.answers == ("",) and batch.questions == ("Public question",)


def result(output):
    return {"status": "TRAIN_LR_ONLY_CONTROLLED_COMPLETED", "config_sha256": "config",
            "development_forwards": 0, "test_forwards": 0, "automatic_model_replacement": False,
            "arms": {arm: {
                "optimizer_updates": 20 if index == 0 else 10,
                "checks": {"frozen_parameters_unchanged": True},
                "snapshots": [{"step": step,
                               "path": str(output / f"{arm}_step_{step:04d}_delta.pt"),
                               "sha256": "a" * 64} for step in (0, 10)],
            } for index, arm in enumerate(ARMS)}}


def test_common_step_not_last_step_or_best_step(tmp_path):
    training = result(tmp_path)
    cases = common_step_cases(training, "config", tmp_path)
    assert [v["optimizer_updates"] for v in cases] == [0, 10, 10]
    assert [v["name"] for v in cases] == ["parent", *ARMS]


@pytest.mark.parametrize("drift", ["state", "config", "test", "missing", "duplicate",
                                   "path", "digest", "short_arm", "frozen"])
def test_bad_training_or_snapshot_binding_rejected(tmp_path, drift):
    training = copy.deepcopy(result(tmp_path))
    arm = training["arms"][ARMS[0]]
    if drift == "state":
        training["status"] = "RUNNING"
    elif drift == "config":
        training["config_sha256"] = "other"
    elif drift == "test":
        training["test_forwards"] = 1
    elif drift == "missing":
        arm["snapshots"].pop()
    elif drift == "duplicate":
        arm["snapshots"].append(arm["snapshots"][-1])
    elif drift == "path":
        arm["snapshots"][-1]["path"] = str(tmp_path / 'last_delta.pt')
    elif drift == "digest":
        arm["snapshots"][-1]["sha256"] = "not-a-sha"
    elif drift == "short_arm":
        arm["optimizer_updates"] = 9
    else:
        arm["checks"]["frozen_parameters_unchanged"] = False
    with pytest.raises(ValueError):
        common_step_cases(training, "config", tmp_path)
