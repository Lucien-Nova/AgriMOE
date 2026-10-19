import hashlib

import pytest
import torch

from scripts.w35_delta_tensor_audit import validate_delta_tensors


def fixture():
    state = {"bridge.a": torch.ones(2), "bridge.b": torch.ones(3), "lora.a": torch.ones(4)}
    names = {"bridge": ["bridge.a", "bridge.b"], "lora": ["lora.a"]}
    phase = {"roles": list(names), "trainable_tensors": {"bridge": 2, "lora": 1},
             "trainable_parameters": {"bridge": 5, "lora": 4},
             "trainable_names_sha256": {
                 role: hashlib.sha256("\n".join(v).encode()).hexdigest()
                 for role, v in names.items()}}
    return state, phase


def role(name):
    return name.split('.')[0]


def test_counts_come_from_registered_training_not_a_fixed_tensor_number():
    state, phase = fixture()
    report = validate_delta_tensors(state, phase, role)
    assert report["tensor_count"] == 3 and report["parameter_count"] == 9


@pytest.mark.parametrize("drift", ["missing", "unknown_role", "name", "shape", "dtype", "nan"])
def test_tensor_identity_or_value_drift_rejected(drift):
    state, phase = fixture()
    if drift == "missing":
        state.pop("bridge.b")
    elif drift == "unknown_role":
        state["router.a"] = torch.ones(1)
    elif drift == "name":
        state["bridge.c"] = state.pop("bridge.b")
    elif drift == "shape":
        state["bridge.a"] = torch.ones(5)
    elif drift == "dtype":
        state["bridge.a"] = state["bridge.a"].to(torch.bfloat16)
    else:
        state["bridge.a"][0] = float('nan')
    with pytest.raises(ValueError):
        validate_delta_tensors(state, phase, role)
