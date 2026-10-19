import pytest
from torch import nn

from agrimoe.models.language.native_bf16_streaming import streaming_device_map


def fixture(peft=False):
    model = nn.Module()
    base = model
    if peft:
        model.peft_config = {}
        model.base_model = nn.Module()
        model.base_model.model = nn.Module()
        base = model.base_model.model
    base.model = nn.Module()
    base.model.visual = nn.Module()
    base.model.visual.patch_embed = nn.Linear(2, 2)
    base.model.visual.rotary_pos_emb = nn.Module()
    base.model.visual.blocks = nn.ModuleList([nn.Linear(2, 2)])
    base.model.visual.merger = nn.Linear(2, 2)
    base.model.language_model = nn.Linear(2, 2)
    base.lm_head = nn.Linear(2, 2)
    return model


@pytest.mark.parametrize("peft", [False, True])
def test_parameter_storage_map_is_complete_and_gpu_anchor_is_resident(peft):
    model = fixture(peft)
    mapping = streaming_device_map(model)
    prefix = "base_model.model." if peft else ""
    assert mapping[prefix + "model.visual.patch_embed"] == "cuda:0"
    assert mapping[prefix + "model.language_model"] == "cpu"
    assert set(mapping.values()) == {"cpu", "cuda:0"}


def test_uncovered_native_module_fails_closed():
    model = fixture()
    model.other = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="Unmapped"):
        streaming_device_map(model)


def test_unmapped_buffer_is_rejected_too():
    import torch

    model = fixture()
    model.register_buffer("outside_map", torch.zeros(2))
    with pytest.raises(ValueError, match="Unmapped"):
        streaming_device_map(model)
