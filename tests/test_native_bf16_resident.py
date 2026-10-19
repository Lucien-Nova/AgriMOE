from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.native_bf16_resident import load_native_bf16_resident


def test_pilot_loader_is_reused_with_frozen_pixel_and_device_contract(monkeypatch):
    from agrimoe.models.formal_vlm import qwen

    seen = {}

    class Model:
        config = SimpleNamespace(use_cache=False)
        parameter = SimpleNamespace(device=torch.device("cuda:0"), requires_grad=True)

        def requires_grad_(self, value):
            self.parameter.requires_grad = value
            return self

        def eval(self):
            return self

        def named_parameters(self):
            return [("weight", self.parameter)]

        def named_buffers(self):
            return []

        def parameters(self):
            return [self.parameter]

    def loader(root, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(model=Model(), device=torch.device("cuda:0"))

    monkeypatch.setattr(qwen, "Qwen25VLFormalAdapter", loader)
    adapter = load_native_bf16_resident(Path("/model"), Path("/adapter"))
    assert seen == {
        "adapter_path": Path("/adapter"),
        "device": "cuda:0",
        "min_pixels": 224 * 224,
        "max_pixels": 224 * 224,
    }
    assert adapter.model.config.use_cache
    assert not adapter.model.parameter.requires_grad
    adapter.model.parameter.device = torch.device("cpu")
    monkeypatch.setattr(qwen, "Qwen25VLFormalAdapter", lambda *a, **kw: adapter)
    with pytest.raises(RuntimeError, match="Nonresident"):
        load_native_bf16_resident(Path("/model"))
