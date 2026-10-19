import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn

SPEC = importlib.util.spec_from_file_location(
    "agrimoe_task_adapter_bank_v1",
    Path(__file__).resolve().parents[1] / "scripts" / "agrimoe_task_adapter_bank_v1.py",
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
TaskAdapterBank = MODULE.TaskAdapterBank
bank_for_task = MODULE.bank_for_task


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = nn.Linear(2, 2)
        self.base = nn.Linear(2, 1)
        self.register_buffer("count", torch.tensor(7, dtype=torch.int64))
        self.register_buffer("outside", torch.tensor([42.0]))


def fixture():
    model = TinyModel().eval()
    parent = {
        "adapter.weight": torch.full((2, 2), 2.0, requires_grad=True),
        "adapter.bias": torch.full((2,), 3.0),
        "count": torch.tensor(11, dtype=torch.int64),
    }
    adapted = {name: value.detach().clone() + 5 for name, value in parent.items()}
    return model, parent, adapted


def assert_state(model, expected):
    for name, value in expected.items():
        assert torch.equal(model.state_dict()[name], value), name


@pytest.mark.parametrize("task", range(6))
@pytest.mark.parametrize("dtype", [None, torch.int8, torch.int16, torch.int32, torch.int64,
                                  torch.uint8])
def test_scalar_task_routing(task, dtype):
    value = task if dtype is None else torch.tensor(task, dtype=dtype)
    assert bank_for_task(value) == ("parent" if task == 1 else "adapted")


@pytest.mark.parametrize("task", [True, False, -1, 6, 1.0, "1", None, [1], (1,),
                                  {"task_id": 1}, torch.tensor(True), torch.tensor(1.0),
                                  torch.tensor([1]), torch.tensor([0, 1]),
                                  torch.tensor(1 + 0j), torch.tensor(float("nan")),
                                  torch.empty((), dtype=torch.int64, device="meta")])
def test_invalid_metadata(task):
    model, parent, adapted = fixture()
    bank = TaskAdapterBank(model, parent, adapted)
    before = deepcopy(model.state_dict())
    with pytest.raises(ValueError):
        bank_for_task(task)
    with pytest.raises(ValueError):
        bank.activate(task)
    assert_state(model, before)


def test_switches_actual_parameters_and_buffers_without_touching_base():
    model, parent, adapted = fixture()
    before = deepcopy(model.state_dict())
    identities = {name: id(p) for name, p in model.named_parameters()}
    bank = TaskAdapterBank(model, parent, adapted)
    assert_state(model, before)
    for task in (1, 0, 2, 3, 4, 5, 1):
        assert bank.activate(task) == bank_for_task(task)
        expected = parent if task == 1 else adapted
        assert_state(model, expected)
        for name in before.keys() - expected.keys():
            assert torch.equal(model.state_dict()[name], before[name])
        x = torch.ones(1, 2)
        assert torch.equal(model.adapter(x), x @ expected["adapter.weight"].T
                           + expected["adapter.bias"])
    assert identities == {name: id(p) for name, p in model.named_parameters()}
    assert all(p.requires_grad and p.grad is None for p in model.parameters())


def test_snapshots_are_detached_cpu_clones_and_do_not_alias_inputs_or_model():
    model, parent, adapted = fixture()
    original_parent, original_adapted = deepcopy(parent), deepcopy(adapted)
    bank = TaskAdapterBank(model, parent, adapted)
    with torch.no_grad():
        for state in (parent, adapted):
            for value in state.values():
                value.fill_(99)
        for parameter in model.parameters():
            parameter.fill_(77)
    parent.clear()
    bank.activate(1)
    assert_state(model, original_parent)
    with torch.no_grad():
        model.adapter.weight.zero_()
    bank.activate(0)
    assert_state(model, original_adapted)
    bank.activate(1)
    assert_state(model, original_parent)
    for state in bank._banks.values():
        for value in state.values():
            assert value.device.type == "cpu"
            assert not value.requires_grad and value.grad_fn is None


@pytest.mark.parametrize("fault", ["empty", "keys", "unknown", "nonstring", "nontensor",
                                   "bank_shape", "bank_dtype", "model_shape", "model_dtype",
                                   "nan", "inf", "adapted_nan", "mapping"])
def test_invalid_bank_schema_never_mutates_model(fault):
    model, parent, adapted = fixture()
    before = deepcopy(model.state_dict())
    if fault == "empty":
        parent, adapted = {}, {}
    elif fault == "keys":
        adapted.pop("count")
    elif fault == "unknown":
        parent["unknown"] = adapted["unknown"] = torch.ones(1)
    elif fault == "nonstring":
        parent[3] = adapted[3] = torch.ones(1)
    elif fault == "nontensor":
        parent["count"] = 11
    elif fault == "bank_shape":
        adapted["count"] = torch.ones(2, dtype=torch.int64)
    elif fault == "bank_dtype":
        adapted["count"] = torch.tensor(11.0)
    elif fault == "model_shape":
        parent["count"] = adapted["count"] = torch.ones(2, dtype=torch.int64)
    elif fault == "model_dtype":
        parent["count"] = adapted["count"] = torch.tensor(11.0)
    elif fault in ("nan", "inf"):
        parent["adapter.bias"][0] = float(fault)
    elif fault == "adapted_nan":
        adapted["adapter.bias"][0] = float("nan")
    elif fault == "mapping":
        adapted = "untrusted/path.pt"
    with pytest.raises(ValueError):
        TaskAdapterBank(model, parent, adapted)
    assert_state(model, before)


@pytest.mark.parametrize("fault", ["shape", "dtype", "missing"])
def test_activate_revalidates_all_keys_before_any_copy(fault):
    model, parent, adapted = fixture()
    bank = TaskAdapterBank(model, parent, adapted)
    # The final owned key is invalid, after two otherwise valid copy targets.
    if fault == "shape":
        model.count = torch.zeros(2, dtype=torch.int64)
    elif fault == "dtype":
        model.count = torch.tensor(0.0)
    else:
        del model.count
    before = deepcopy(model.state_dict())
    with pytest.raises(ValueError):
        bank.activate(1)
    assert_state(model, before)


def test_training_is_prohibited_at_construction_and_activation():
    model, parent, adapted = fixture()
    model.train()
    before = deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="inference only"):
        TaskAdapterBank(model, parent, adapted)
    model.eval()
    bank = TaskAdapterBank(model, parent, adapted)
    for module in (model, model.adapter):
        module.train()
        with pytest.raises(ValueError, match="inference only"):
            bank.activate(1)
        assert_state(model, before)
        model.eval()
