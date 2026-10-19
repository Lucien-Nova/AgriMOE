from __future__ import annotations

import torch
from torch import nn

from scripts.audit_uft_r2s_w22p_multiplicative_residual_gain import (
    residual_gain,
    scaled_checkpoint,
)


class _Wrapper(nn.Module):
    """Minimal wrapper exposing the W22P output-projection contract."""

    def __init__(self) -> None:
        super().__init__()
        self.output_projection = nn.Linear(2, 2, bias=False)


def test_residual_gain_is_reversible() -> None:
    wrapper = _Wrapper()
    original = wrapper.output_projection.weight.detach().clone()
    with residual_gain([wrapper], 4.0):
        assert torch.equal(wrapper.output_projection.weight, original * 4.0)
    assert torch.equal(wrapper.output_projection.weight, original)


def test_scaled_checkpoint_does_not_mutate_source() -> None:
    source = {
        "adapter_state": {
            "0.output_projection.weight": torch.ones(2, 2),
            "0.visual_projection.weight": torch.full((2, 2), 3.0),
        }
    }
    transformed, count = scaled_checkpoint(source, 2.0)
    assert count == 1
    assert torch.equal(
        transformed["adapter_state"]["0.output_projection.weight"],
        torch.full((2, 2), 2.0),
    )
    assert torch.equal(
        transformed["adapter_state"]["0.visual_projection.weight"],
        torch.full((2, 2), 3.0),
    )
    assert torch.equal(source["adapter_state"]["0.output_projection.weight"], torch.ones(2, 2))
