from __future__ import annotations

import torch

from scripts.evaluate_uft_r2s_w22r_task_selective_gain import transformed_task_gate


def test_transformed_task_gate_realizes_requested_effective_gain() -> None:
    original = torch.tensor(
        [
            [-0.3, 0.2, 0.7],
            [0.1, -0.4, 0.5],
        ],
        dtype=torch.float32,
    )
    requested = torch.tensor([1.0, 4.0])
    transformed = transformed_task_gate(
        original,
        global_gain=4.0,
        task_gains=requested,
    )
    realized = 4.0 * torch.sigmoid(transformed)
    expected = requested[:, None] * torch.sigmoid(original)
    assert torch.allclose(realized, expected, atol=1e-6, rtol=1e-6)
