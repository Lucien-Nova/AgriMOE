from types import SimpleNamespace

import pytest
import torch
from torch import nn

from agrimoe.models.language.cached_visual_prefix_residual_v1 import (
    CachedVisualPrefixResidual,
    install_cached_visual_prefix_residual,
)
from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
from scripts.agrimoe_accumulated_step_v1 import AccumulatedStepAudit


def test_initial_identity_mask_and_zero_input_after_learning():
    adapter = CachedVisualPrefixResidual(4, 6)
    prefix = torch.randn(2, 3, 6)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    mean = torch.randn(2, 4)
    assert torch.equal(adapter(prefix, mask, mean), prefix)
    with torch.no_grad():
        adapter.projection.weight.normal_()
    assert torch.equal(adapter(prefix, mask, torch.zeros(2, 4)), prefix)
    result = adapter(prefix, mask, mean)
    assert torch.equal(result[~mask], prefix[~mask])
    assert not torch.equal(result[mask], prefix[mask])


def test_actual_bridge_interface_shared_by_training_and_generation():
    bridge = object.__new__(QwenVisionLanguageBridge)
    nn.Module.__init__(bridge)
    bridge.visual_to_language = nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 6))
    bridge.stage2_model = nn.Identity()
    bridge.language_model = SimpleNamespace(config=SimpleNamespace(hidden_size=6))
    bridge.predicted_concept_residual = None
    bridge.predicted_concept_prefix = None
    bridge._suppress_visual_prefix = False
    bridge.cached_visual_prefix_residual = None
    predictions = {
        "projected_queries": torch.randn(1, 3, 4),
        "query_mask": torch.ones(1, 3, dtype=torch.bool),
        "input_visual_mean": torch.randn(1, 4),
    }
    old, mask = bridge._prepare_visual_prefix(predictions)
    install_cached_visual_prefix_residual(bridge, 4)
    new, newmask = bridge._prepare_visual_prefix(predictions)
    assert torch.equal(old, new) and torch.equal(mask, newmask)
    new.sum().backward()
    assert bridge.cached_visual_prefix_residual.projection.weight.grad is not None
    with bridge.without_visual_prefix():
        empty, empty_mask = bridge._prepare_visual_prefix(predictions)
    assert empty.shape == (1, 0, 6) and empty_mask.shape == (1, 0)
    with pytest.raises(RuntimeError):
        install_cached_visual_prefix_residual(bridge, 4)


@pytest.mark.parametrize("fault", ["shape", "mask", "nan"])
def test_bad_residual_inputs_refused(fault):
    adapter = CachedVisualPrefixResidual(4, 6)
    x = torch.ones(1, 2, 6)
    m = torch.ones(1, 2, dtype=torch.bool)
    v = torch.ones(1, 4)
    if fault == "shape":
        v = torch.ones(1, 3)
    elif fault == "mask":
        m = m.long()
    else:
        v[0, 0] = float("nan")
    with pytest.raises(ValueError):
        adapter(x, m, v)


def models():
    model = nn.ModuleDict({"active": nn.Linear(1, 1, bias=False), "frozen": nn.Linear(1, 1)})
    model.requires_grad_(False)
    model["active"].weight.requires_grad_(True)
    with torch.no_grad():
        model["active"].weight.fill_(0.5)
    return model


def test_persistent_adamw_matches_reference_across_updates():
    model = models()
    reference = models()
    reference.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model["active"].parameters(), lr=1e-3, weight_decay=0.01)
    other = torch.optim.AdamW(reference["active"].parameters(), lr=1e-3, weight_decay=0.01)
    stepper = AccumulatedStepAudit(model, optimizer, ["active.weight"])
    for update in range(3):
        values = [torch.tensor([[1.0 + i * 0.1]]) for i in range(4)]

        def losses():
            for value in values:
                yield model["active"](value).square().mean()

        report = stepper.step(losses)
        other.zero_grad(set_to_none=True)
        for value in values:
            (reference["active"](value).square().mean() / 4).backward()
        torch.nn.utils.clip_grad_norm_(reference["active"].parameters(), 1.0)
        other.step()
        torch.testing.assert_close(
            model["active"].weight, reference["active"].weight, rtol=1e-7, atol=1e-9
        )
        assert (
            report["step"] == update + 1
            and report["optimizer_parameter_steps"]["active.weight"] == update + 1
        )
        assert report["grad_norm_after_clip"] <= 1.000001
    optimizer.state.clear()
    with pytest.raises(ValueError, match="changed/reset"):
        stepper.step(losses)


@pytest.mark.parametrize(
    "fault", ["nonfinite", "missing_micro", "extra_micro", "frozen_change", "whitelist"]
)
def test_stepper_rejects_invalid_update(fault):
    model = models()
    optimizer = torch.optim.AdamW(model["active"].parameters(), lr=1e-3)
    stepper = AccumulatedStepAudit(model, optimizer, ["active.weight"])
    if fault == "frozen_change":
        with torch.no_grad():
            model["frozen"].weight.add_(1.0)
    if fault == "whitelist":
        model["frozen"].weight.requires_grad_(True)

    def losses():
        for _ in range(3 if fault == "missing_micro" else 5 if fault == "extra_micro" else 4):
            yield model["active"](torch.ones(1, 1)).square().mean() * (
                float("nan") if fault == "nonfinite" else 1.0
            )

    with pytest.raises(ValueError):
        stepper.step(losses)
    assert not optimizer.state


def test_optin_stage2_adds_masked_mean_without_changing_parent_fields():
    class ParentStage(nn.Module):
        def forward(self, batch):
            return {
                "predictions": {
                    "projected_queries": torch.zeros(1, 2, 4),
                    "query_mask": torch.ones(1, 2, dtype=torch.bool),
                }
            }

    bridge = object.__new__(QwenVisionLanguageBridge)
    nn.Module.__init__(bridge)
    bridge.stage2_model = ParentStage()
    bridge.visual_to_language = nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 6))
    bridge.language_model = SimpleNamespace(config=SimpleNamespace(hidden_size=6))
    bridge.predicted_concept_residual = bridge.predicted_concept_prefix = None
    bridge._suppress_visual_prefix = False
    batch = SimpleNamespace(
        visual_tokens=torch.tensor([[[1.0, 2.0, 3.0, 4.0], [float("nan")] * 4]]),
        visual_mask=torch.tensor([[True, False]]),
    )
    original = bridge.stage2_model(batch)
    assert "input_visual_mean" not in original["predictions"]
    install_cached_visual_prefix_residual(bridge, 4)
    result = bridge.stage2_model(batch)
    assert torch.equal(
        result["predictions"]["input_visual_mean"], torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    )
    assert torch.equal(
        result["predictions"]["projected_queries"], original["predictions"]["projected_queries"]
    )
