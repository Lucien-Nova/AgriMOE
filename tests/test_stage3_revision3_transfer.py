from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from agrimoe.models.language.modality_isolated_bridge import RGBResidualTokenAdapter
from agrimoe.models.language.revision3_transfer import (
    Revision3CheckpointState,
    build_frozen_revision3_rgb_adapter,
    load_revision3_bridge,
    load_revision3_checkpoint_state,
)


class TinyBridge(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trainable = nn.Linear(3, 2)
        self.frozen = nn.Linear(2, 2)
        self.frozen.requires_grad_(False)


def make_checkpoint(path: Path) -> None:
    bridge = TinyBridge()
    adapter = RGBResidualTokenAdapter(4, 2)
    state = {
        **{
            f"bridge.{name}": tensor.detach().clone()
            for name, tensor in bridge.state_dict().items()
            if name.startswith("trainable.")
        },
        **{
            f"visual_tokenizer.rgb_adapter.{name}": tensor.detach().clone()
            for name, tensor in adapter.state_dict().items()
        },
    }
    torch.save({"trainable_model": state, "next_epoch": 5}, path)


def test_revision3_checkpoint_loads_exact_trainable_bridge_state(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    make_checkpoint(checkpoint_path)
    checkpoint = load_revision3_checkpoint_state(checkpoint_path)
    bridge = TinyBridge()

    audit = load_revision3_bridge(bridge, checkpoint)

    assert audit["exact_trainable_tensor_set"]
    assert audit["loaded_bridge_tensor_count"] == 2


def test_revision3_checkpoint_rejects_unknown_namespace(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    make_checkpoint(checkpoint_path)
    payload = torch.load(checkpoint_path, weights_only=False)
    payload["trainable_model"]["unexpected.weight"] = torch.ones(1)
    torch.save(payload, checkpoint_path)

    with pytest.raises(ValueError, match="unknown Revision 3"):
        load_revision3_checkpoint_state(checkpoint_path)


def test_frozen_adapter_changes_rgb_but_bypasses_spectral_tokens() -> None:
    adapter = RGBResidualTokenAdapter(4, 2)
    nn.init.constant_(adapter.up.weight, 0.5)
    nn.init.constant_(adapter.up.bias, 0.25)
    checkpoint = Revision3CheckpointState(
        bridge_state={"unused": torch.ones(1)},
        rgb_adapter_state={name: tensor.clone() for name, tensor in adapter.state_dict().items()},
        audit={},
    )
    loaded = build_frozen_revision3_rgb_adapter(
        checkpoint, feature_dim=4, bottleneck_dim=2
    )
    tokens = torch.randn(1, 3, 4)
    rgb_mask = torch.tensor([[True, False, False]])

    adapted = loaded(tokens, rgb_mask)

    assert not torch.equal(adapted[:, :1], tokens[:, :1])
    assert torch.equal(adapted[:, 1:], tokens[:, 1:])
    assert not any(parameter.requires_grad for parameter in loaded.parameters())
