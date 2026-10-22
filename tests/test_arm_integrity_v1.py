from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts.agrimoe_arm_integrity_v1 import capture_arm_integrity, assert_arm_integrity
from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.bridge = nn.Linear(2, 2)
        self.base = nn.Linear(2, 2)
        self.register_buffer('frozen_buffer', torch.ones(2))
        self.auxiliary_weight = 0.0
        self.use_vision_boundaries = False
        self.max_answer_tokens = 256
        self.max_sequence_tokens = 512
        self.moe_controller = SimpleNamespace(router_locked=True, layers=[])
        self.eval().requires_grad_(False)


def activated():
    model = Model()
    names = ['bridge.weight', 'bridge.bias']
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in names)
    return model, names


def test_capture_after_activation_accepts_real_optimizer_step():
    model = Model()
    frozen_runtime = runtime_contract(model)
    names = ['bridge.weight', 'bridge.bias']
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in names)
    # Reproduce the v1 mismatch without loading any private data or model weights.
    assert frozen_runtime['any_requires_grad'] is False
    assert runtime_contract(model)['any_requires_grad'] is True
    assert frozen_runtime != runtime_contract(model)
    before = capture_arm_integrity(model, names)
    optimizer = torch.optim.AdamW(model.bridge.parameters(), lr=0.01)
    initial = model.bridge.weight.detach().clone()
    model.bridge(torch.ones(1, 2)).square().mean().backward()
    optimizer.step()
    assert not torch.equal(initial, model.bridge.weight)
    assert assert_arm_integrity(model, before) == before


@pytest.mark.parametrize('target', ['base.weight', 'frozen_buffer'])
def test_reject_frozen_parameter_or_buffer_mutation(target):
    model, names = activated()
    before = capture_arm_integrity(model, names)
    with torch.no_grad():
        model.state_dict()[target].add_(1)
    with pytest.raises(ValueError, match='Frozen model tensors changed'):
        assert_arm_integrity(model, before)


@pytest.mark.parametrize('mutation', ['extra_grad', 'missing_grad', 'train', 'runtime'])
def test_reject_trainability_mode_or_runtime_mutation(mutation):
    model, names = activated()
    before = capture_arm_integrity(model, names)
    if mutation == 'extra_grad': model.base.weight.requires_grad_(True)
    if mutation == 'missing_grad': model.bridge.bias.requires_grad_(False)
    if mutation == 'train': model.base.train()
    if mutation == 'runtime': model.max_answer_tokens = 128
    with pytest.raises(ValueError): assert_arm_integrity(model, before)


@pytest.mark.parametrize('names', [[], ['absent'], ['bridge.weight', 'bridge.weight']])
def test_reject_invalid_whitelist(names):
    model, _ = activated()
    with pytest.raises(ValueError): capture_arm_integrity(model, names)
