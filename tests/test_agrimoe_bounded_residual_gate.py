from types import SimpleNamespace
import pytest
import torch
from torch import nn
from scripts.agrimoe_bounded_residual_gate import (
    install_bounded_residual_gates,
    gate_values,
    inherited_parameters,
)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_expert = nn.Linear(2, 2, bias=False)
        self.delta = nn.Parameter(torch.ones(2))
        self.context = SimpleNamespace(
            task_ids=torch.tensor([0, 1]), task_mask=torch.tensor([True, True])
        )

    def forward(self, value):
        return self.shared_expert(value) + self.delta


def fixture():
    model = nn.Module()
    model.layer = Block()
    model.moe_controller = SimpleNamespace(layers=[model.layer])
    return model


def test_only_bounded_gate_trainable_and_inherited_weights_unchanged():
    model = fixture()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    gates = install_bounded_residual_gates(model, "public_task")
    assert sum(p.numel() for p in gates) == 6
    assert [n for n, p in model.named_parameters() if p.requires_grad] == [
        "layer.residual_gate_logits"
    ]
    output = model.layer(torch.ones(2, 1, 2))
    output.sum().backward()
    assert model.layer.residual_gate_logits.grad is not None
    assert all(
        p.grad is None and torch.equal(p, before[n]) for n, p in inherited_parameters(model).items()
    )
    assert torch.all((gate_values(model.layer, 2) > 0) & (gate_values(model.layer, 2) < 1))


def test_gate_endpoints_recover_shared_or_original_residual():
    model = fixture()
    value = torch.ones(2, 1, 2)
    full = model.layer(value).detach()
    shared = model.layer.shared_expert(value).detach()
    install_bounded_residual_gates(model, "global")
    with torch.no_grad():
        model.layer.residual_gate_logits.fill_(-80)
        assert torch.allclose(model.layer(value), shared)
        model.layer.residual_gate_logits.fill_(80)
        assert torch.allclose(model.layer(value), full)
    with pytest.raises(ValueError, match="already installed"):
        install_bounded_residual_gates(model, "global")


def test_invalid_public_task_is_not_silently_selected():
    model = fixture()
    install_bounded_residual_gates(model, "public_task")
    model.layer.context.task_ids = torch.tensor([0, 7])
    with pytest.raises(ValueError, match="outside registered"):
        gate_values(model.layer, 2)
    model.layer.context.task_mask = torch.tensor([True, False])
    assert gate_values(model.layer, 2)[1].item() == pytest.approx(0.95)


def test_shared_ffn_is_computed_once_and_hook_is_removed():
    model = fixture()
    calls = []
    handle = model.layer.shared_expert.register_forward_hook(lambda *args: calls.append(True))
    install_bounded_residual_gates(model, "global")
    model.layer(torch.ones(2, 1, 2))
    assert len(calls) == 1
    assert len(model.layer.shared_expert._forward_hooks) == 1
    handle.remove()
