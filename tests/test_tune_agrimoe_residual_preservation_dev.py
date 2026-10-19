import pytest
from scripts import tune_agrimoe_residual_preservation_dev as runner


def test_gate_science_is_fixed_and_not_manual_task_exception(monkeypatch):
    monkeypatch.setattr(runner, "checked", lambda spec: pytest.fail("Artifact read before schema"))
    with pytest.raises(PermissionError):
        runner.validate({"initial_gate": 0.5})
    assert runner.BUDGET["micro_batch"] * runner.BUDGET["accumulation"] == 128
    assert runner.BUDGET["updates_per_arm"] == 32
    assert runner.BUDGET["train_exposures_per_arm"] == 4096
    assert runner.ARMS == ("global", "public_task")


def test_gate_step_changes_only_new_logits_on_tiny_cpu_block():
    import torch
    from torch import nn
    from types import SimpleNamespace
    from scripts.agrimoe_bounded_residual_gate import (
        install_bounded_residual_gates,
        inherited_parameters,
    )

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_expert = nn.Linear(2, 2, bias=False)
            self.residual = nn.Parameter(torch.ones(2))

        def forward(self, x):
            return self.shared_expert(x) + self.residual

    model = nn.Module()
    model.layer = Block()
    model.moe_controller = SimpleNamespace(layers=[model.layer])
    gates = install_bounded_residual_gates(model, "global")
    before = {n: p.detach().clone() for n, p in inherited_parameters(model).items()}
    opt = torch.optim.AdamW(gates, lr=0.2, weight_decay=0)
    model.layer(torch.ones(2, 1, 2)).square().mean().backward()
    result = runner.train_step(model, opt, gates)
    assert result["gate_update_norm"] > 0
    assert all(torch.equal(p, before[n]) for n, p in inherited_parameters(model).items())
