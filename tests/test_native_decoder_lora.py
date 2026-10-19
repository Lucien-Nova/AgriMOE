from types import SimpleNamespace

import pytest
from torch import nn

from agrimoe.models.language.native_decoder_lora import (
    ATTENTION,
    FEED_FORWARD,
    NativeDecoderLoRAConfig,
    audit_targets,
)


def model_fixture():
    model = nn.Module()
    model.config = SimpleNamespace(use_cache=True)
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.mlp = nn.Module()
    for target in ATTENTION + FEED_FORWARD:
        group, name = target.split(".")
        setattr(getattr(layer, group), name, nn.Linear(8, 16))
    model.model.language_model.layers = nn.ModuleList([layer])
    model.model.visual = nn.Module()
    model.model.visual.mlp = nn.Module()
    model.model.visual.mlp.gate_proj = nn.Linear(8, 16)
    return model


def test_ffn_targets_are_language_only_even_when_vision_has_same_suffixes():
    config = NativeDecoderLoRAConfig(rank=4, alpha=8)
    audit = audit_targets(model_fixture(), config)
    assert audit["target_count"] == 7
    assert audit["expected_trainable_parameters"] == 7 * 4 * (8 + 16)
    assert all(".visual." not in name for name in audit["target_names"])


def test_attention_only_remains_a_registered_scope():
    audit = audit_targets(model_fixture(), NativeDecoderLoRAConfig(include_ffn=False))
    assert audit["target_count"] == 4


def test_missing_language_module_fails_closed():
    model = model_fixture()
    del model.model.language_model.layers[0].mlp.down_proj
    with pytest.raises(ValueError, match="mismatch"):
        audit_targets(model, NativeDecoderLoRAConfig())


@pytest.mark.parametrize(
    "kwargs", [{"rank": 0}, {"rank": True}, {"alpha": 0}, {"dropout": 1}, {"include_ffn": "false"}]
)
def test_invalid_hyperparameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        NativeDecoderLoRAConfig(**kwargs)
