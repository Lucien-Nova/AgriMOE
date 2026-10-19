from __future__ import annotations

import sys
from types import ModuleType
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
# The unit test exercises only the cache-state transition and deliberately
# avoids importing the heavyweight RSGPT runtime dependencies.
sys.modules.setdefault("run_rsgpt_track_b_adaptation", ModuleType("run_rsgpt_track_b_adaptation"))

from run_rsgpt_track_b_calibration_r7 import configure_cached_generation  # noqa: E402


class FakeLlama(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.config = SimpleNamespace(use_cache=False)
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False


class FakeRSGPT(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.llm_model = FakeLlama()


def test_cached_generation_disables_training_only_state() -> None:
    model = FakeRSGPT()

    configure_cached_generation(model)

    assert not model.training
    assert not model.llm_model.training
    assert not model.llm_model.gradient_checkpointing
    assert model.llm_model.config.use_cache
    assert all(not parameter.requires_grad for parameter in model.parameters())
