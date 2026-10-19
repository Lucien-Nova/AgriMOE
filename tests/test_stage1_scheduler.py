import pytest
import torch

from scripts.train_stage1 import cosine_scheduler


def test_cosine_scheduler_uses_absolute_floor_per_parameter_group() -> None:
    first = torch.nn.Parameter(torch.ones(()))
    second = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.AdamW(
        [
            {"params": [first], "lr": 1e-4},
            {"params": [second], "lr": 1e-5},
        ]
    )
    scheduler = cosine_scheduler(
        optimizer,
        total_steps=10,
        warmup_ratio=0.2,
        minimum_learning_rate=1e-6,
    )

    for _ in range(10):
        optimizer.step()
        scheduler.step()

    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-6)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(1e-6)
