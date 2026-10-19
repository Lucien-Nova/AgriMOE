from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts.run_agrimoe_development_continuation import (
    FIXED_BUDGET,
    accumulation_denominator,
    compare_replay,
    restore_repair_state,
    validate_policy,
)


def checkpoint_fixture():
    model = nn.Linear(2, 3)
    model.moe_controller = SimpleNamespace(
        set_training_progress=lambda value: setattr(model, "restored_progress", value)
    )
    payload = {
        "trainable_model": {key: value.clone() for key, value in model.state_dict().items()},
        "config_sha256": "source-hash",
        "optimizer_updates": 188,
        "semantic_progress": 1.0,
        "generation_padding": "left",
        "input_concepts": "unavailable",
    }
    return model, payload


def test_repair_restore_preserves_tensors_and_runtime_state():
    model, payload = checkpoint_fixture()
    with torch.no_grad():
        model.weight.zero_()
    restore_repair_state(model, payload, {"weight", "bias"}, "source-hash")
    assert torch.equal(model.weight, payload["trainable_model"]["weight"])
    assert model.restored_progress == 1.0
    assert model._language_inputs.__func__.__name__ == "repaired_language_inputs"
    assert not model.training


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("config_sha256", "wrong-hash"),
        ("optimizer_updates", 189),
        ("semantic_progress", 0.0),
        ("generation_padding", "right"),
        ("input_concepts", "oracle"),
    ],
)
def test_repair_restore_rejects_metadata_drift(field, value):
    model, payload = checkpoint_fixture()
    payload[field] = value
    with pytest.raises(ValueError, match="metadata"):
        restore_repair_state(model, payload, {"weight", "bias"}, "source-hash")


@pytest.mark.parametrize("corruption", ["missing", "shape", "dtype", "nan"])
def test_repair_restore_rejects_invalid_tensors(corruption):
    model, payload = checkpoint_fixture()
    if corruption == "missing":
        del payload["trainable_model"]["weight"]
    elif corruption == "shape":
        payload["trainable_model"]["weight"] = torch.zeros(1)
    elif corruption == "dtype":
        payload["trainable_model"]["weight"] = model.weight.double()
    else:
        payload["trainable_model"]["weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="tensor"):
        restore_repair_state(model, payload, {"weight", "bias"}, "source-hash")


def test_replay_requires_exact_predictions_and_unchanged_identity():
    rows = [{"question_id": "sample", "reference": "crop", "prediction": "crop"}]
    assert compare_replay(rows, deepcopy(rows))["status"] == "PASS"
    changed = deepcopy(rows)
    changed[0]["prediction"] = "different"
    assert compare_replay(rows, changed)["status"] == "FAIL"
    changed[0]["reference"] = "different"
    with pytest.raises(ValueError, match="sample/reference/ordering"):
        compare_replay(rows, changed)
    with pytest.raises(ValueError, match="count"):
        compare_replay(rows, [])


def test_partial_final_accumulation_matches_v1():
    assert accumulation_denominator(1, 6000) == 32
    assert accumulation_denominator(5984, 6000) == 32
    assert accumulation_denominator(5985, 6000) == 16
    assert accumulation_denominator(6000, 6000) == 16
    with pytest.raises(ValueError, match="outside"):
        accumulation_denominator(6001, 6000)


def test_policy_rejects_test_and_budget_or_decoding_expansion():
    source = {
        "test_allowed": False,
        "holdout_allowed": False,
        "learning_rates": {"bridge": 5e-6, "lora": 5e-6, "moe": 1e-5},
        "seed": 20260911,
    }
    config = {
        **source,
        "budget": dict(FIXED_BUDGET),
        "optimizer_policy": "restart_adamw_no_v1_optimizer_state",
        "generation": {"batch_size": 4, "max_new_tokens": 96, "min_new_tokens": 2},
    }
    validate_policy(config, source)
    for field, value, error in (
        ("test_allowed", True, PermissionError),
        ("holdout_allowed", True, PermissionError),
        ("budget", {**FIXED_BUDGET, "epochs": 2}, ValueError),
        ("learning_rates", {"bridge": 1e-4}, ValueError),
        ("seed", 20260912, ValueError),
        ("optimizer_policy", "resume", ValueError),
        ("generation", {**config["generation"], "min_new_tokens": 1}, ValueError),
    ):
        with pytest.raises(error):
            validate_policy({**config, field: value}, source)
