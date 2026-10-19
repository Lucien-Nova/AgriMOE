from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts.native_streaming_frozen_guard import FrozenStreamingGuard, stored_parameters


def dispatched_fixture(*, inference_placeholder=False, sequential=False):
    model = nn.Module()
    model.layer = nn.Linear(2, 2, bias=False).requires_grad_(False)
    original = model.layer.weight.detach().clone()
    if inference_placeholder:
        with torch.inference_mode():
            placeholder = nn.Parameter(
                torch.empty_like(original, device="meta"), requires_grad=False
            )
    else:
        placeholder = nn.Parameter(torch.empty_like(original, device="meta"), requires_grad=False)
    model.layer.weight = placeholder
    hook = SimpleNamespace(offload=True, weights_map={"weight": original})
    model.layer._hf_hook = SimpleNamespace(hooks=(hook,)) if sequential else hook
    model.eval()
    return model, original


@pytest.mark.parametrize("inference_placeholder", [False, True])
@pytest.mark.parametrize("sequential", [False, True])
def test_meta_inference_placeholders_are_resolved_to_stored_weights(
    inference_placeholder, sequential
):
    model, weight = dispatched_fixture(
        inference_placeholder=inference_placeholder, sequential=sequential
    )
    guard = FrozenStreamingGuard(model)
    assert stored_parameters(model)["layer.weight"] is weight
    assert guard.check(full=True) == guard.sha256
    with torch.inference_mode():
        model.layer.weight = nn.Parameter(
            torch.empty_like(weight, device="meta"), requires_grad=False
        )
    assert guard.check(full=True) == guard.sha256


def test_in_place_stored_weight_change_rejected():
    model, weight = dispatched_fixture()
    guard = FrozenStreamingGuard(model)
    weight.add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        guard.check()


def test_unversioned_stored_weight_is_checked_by_bytes():
    with torch.inference_mode():
        model = nn.Linear(2, 2, bias=False).requires_grad_(False).eval()
        guard = FrozenStreamingGuard(model)
        assert guard.unversioned
        model.weight.add_(1)
        with pytest.raises(RuntimeError, match="bytes changed"):
            guard.check()


def test_full_byte_check_detects_data_mutation_that_bypasses_versions():
    model, weight = dispatched_fixture()
    guard = FrozenStreamingGuard(model)
    weight.data.add_(1)
    guard.check()
    with pytest.raises(RuntimeError, match="bytes changed"):
        guard.check(full=True)


def test_unresolved_meta_trainable_and_training_models_fail_closed():
    with pytest.raises(RuntimeError, match="Trainable"):
        FrozenStreamingGuard(nn.Linear(2, 2).eval())
    with pytest.raises(RuntimeError, match="evaluation mode"):
        FrozenStreamingGuard(nn.Linear(2, 2).requires_grad_(False))
    model, _ = dispatched_fixture()
    del model.layer._hf_hook
    with pytest.raises(RuntimeError, match="Unresolved"):
        FrozenStreamingGuard(model)
