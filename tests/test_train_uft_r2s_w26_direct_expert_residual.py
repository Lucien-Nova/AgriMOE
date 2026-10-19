from types import SimpleNamespace

import pytest
import torch
from torch import nn

from agrimoe.models.language.decoder_rich_expert_residual import (
    AtomicExpertFeatureConcatenator,
    DirectRichExpertDecoderResidual,
)
from scripts.train_uft_r2s_w26_direct_expert_residual import (
    adapter_state,
    direct_parameter_map,
    install_adapter,
    load_adapter_state,
    parent_parameter_versions,
)


class TinyMoE(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=False)
        self.context = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.linear(hidden_states)


class FrozenW22R(nn.Module):
    def __init__(self, base_ffn: TinyMoE) -> None:
        super().__init__()
        self.base_ffn = base_ffn
        self.gate = nn.Parameter(torch.ones(()))

    @property
    def context(self):
        return self.base_ffn.context

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.base_ffn(hidden_states) * self.gate


class TinyLayer(nn.Module):
    def __init__(self, mlp: nn.Module) -> None:
        super().__init__()
        self.mlp = mlp


class TinyLanguageModel(nn.Module):
    def __init__(self, layers: list[TinyLayer], hidden_size: int) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(layers)
        self.config = SimpleNamespace(hidden_size=hidden_size)


class TinyBridge(nn.Module):
    def __init__(self, hidden_size: int = 8) -> None:
        super().__init__()
        moe_layers = [TinyMoE(hidden_size) for _ in range(2)]
        layers = [TinyLayer(FrozenW22R(layer)) for layer in moe_layers]
        self.language_model = TinyLanguageModel(layers, hidden_size)
        self.moe_controller = SimpleNamespace(
            layer_indices=(0, 1), layers=moe_layers
        )
        self.decoder_expert_feature_adapter = None

    def enable_decoder_expert_feature_adapter(self, adapter: nn.Module) -> None:
        self.decoder_expert_feature_adapter = adapter


def architecture() -> dict[str, int]:
    return {
        "rank": 4,
        "num_tasks": 13,
        "decoder_layers": 2,
        "feature_total_dim": 1024,
        "trainable_parameter_tensors": 24,
        "trainable_parameter_count": 8458,
    }


def test_install_wraps_w22r_and_exposes_only_direct_parameters() -> None:
    model = TinyBridge()
    inherited = [layer.mlp for layer in model.language_model.model.layers]

    handle = install_adapter(model, architecture(), torch.device("cpu"))

    assert isinstance(
        model.decoder_expert_feature_adapter, AtomicExpertFeatureConcatenator
    )
    for position, layer in enumerate(model.language_model.model.layers):
        assert isinstance(layer.mlp, DirectRichExpertDecoderResidual)
        assert layer.mlp.base_ffn is inherited[position]
    expected_ids = {
        id(parameter) for parameter in direct_parameter_map(handle).values()
    }
    trainable_ids = {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }
    assert trainable_ids == expected_ids
    assert all(
        not parameter.requires_grad
        for layer in inherited
        for parameter in layer.parameters()
    )


def test_state_round_trip_shape_guard_and_parent_version_isolation() -> None:
    source_model = TinyBridge()
    target_model = TinyBridge()
    source = install_adapter(source_model, architecture(), torch.device("cpu"))
    target = install_adapter(target_model, architecture(), torch.device("cpu"))
    with torch.no_grad():
        for parameter in direct_parameter_map(source).values():
            parameter.normal_()
    state = adapter_state(source)

    load_adapter_state(target, state)
    for name, parameter in direct_parameter_map(source).items():
        assert torch.equal(parameter, direct_parameter_map(target)[name])

    before = parent_parameter_versions(target_model)
    with torch.no_grad():
        next(target.parameters()).add_(1)
    assert parent_parameter_versions(target_model) == before

    inherited = target_model.language_model.model.layers[0].mlp.base_ffn.gate
    with torch.no_grad():
        inherited.add_(1)
    assert parent_parameter_versions(target_model) != before

    state["layers.0.output_projection.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="shapes differ"):
        load_adapter_state(target, state)


def test_install_fails_if_w22r_lineage_is_missing() -> None:
    model = TinyBridge()
    model.language_model.model.layers[0].mlp = model.moe_controller.layers[0]

    with pytest.raises(RuntimeError, match="frozen W22R"):
        install_adapter(model, architecture(), torch.device("cpu"))
