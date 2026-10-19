import torch

from agrimoe.models.moe.label_free_gate import LabelFreePosteriorGate


def test_label_free_gate_is_zero_initialized_but_trainable_at_boundary() -> None:
    gate = LabelFreePosteriorGate(crop_classes=3, disease_classes=4, num_tasks=2)
    crop = torch.full((2, 3), 1 / 3)
    disease = torch.full((2, 4), 1 / 4)
    task_ids = torch.tensor([0, 1])
    task_mask = torch.ones(2, dtype=torch.bool)

    values = gate(crop, disease, task_ids, task_mask)
    values.sum().backward()

    torch.testing.assert_close(values, torch.zeros_like(values))
    assert gate.network[-1].bias.grad is not None
    assert torch.isfinite(gate.network[-1].bias.grad).all()
    assert float(gate.network[-1].bias.grad.abs().sum()) > 0
