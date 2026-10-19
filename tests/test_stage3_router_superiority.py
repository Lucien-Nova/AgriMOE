import pytest
import torch

from scripts.calibrate_stage3_sickle_router_superiority import routing_superiority_loss


def test_superiority_loss_penalizes_semantic_routes_worse_than_random() -> None:
    semantic = torch.tensor([0.8, 1.4], requires_grad=True)
    random = torch.tensor([1.0, 1.0], requires_grad=True)

    loss = routing_superiority_loss(semantic, random, margin=0.02)
    loss.backward()

    assert loss > 0
    assert semantic.grad.tolist() == [0.0, 0.5]
    assert random.grad is None


def test_superiority_loss_rejects_negative_margin() -> None:
    with pytest.raises(ValueError, match="margin"):
        routing_superiority_loss(torch.ones(1), torch.ones(1), margin=-0.1)
