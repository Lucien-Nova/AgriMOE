import math

import pytest
import torch

from scripts import w35_role_clip_v2 as clip


def fixture_model():
    model = torch.nn.ParameterDict(
        {r: torch.nn.Parameter(torch.tensor([1.0, 2.0])) for r in clip.ROLES}
    )
    model["frozen"] = torch.nn.Parameter(torch.tensor([3.0]), requires_grad=False)
    return model


def set_grad(model):
    for i, (r, p) in enumerate(model.items()):
        if p.requires_grad:
            p.grad = torch.tensor([i + 1.0, 0.1])


def test_shared_budget_and_global_reference():
    model = fixture_model()
    set_grad(model)
    other = fixture_model()
    set_grad(other)
    expected = torch.nn.utils.clip_grad_norm_(
        [p for p in other.parameters() if p.requires_grad], 1.0
    )
    actual, audit = clip.clip(model, lambda n: n, "global_clip", torch)
    assert torch.equal(actual, expected)
    for r in clip.ROLES:
        assert torch.equal(model[r].grad, other[r].grad)
    assert audit["total_after"] <= 1.00001


def test_role_norms_have_unit_combined_upper_bound():
    model = fixture_model()
    set_grad(model)
    _, audit = clip.clip(model, lambda n: n, "role_clip", torch)
    assert all(v <= 1 / math.sqrt(5) + 1e-6 for v in audit["after"].values())
    assert audit["total_after"] <= 1.00001
    assert model["frozen"].grad is None


def test_nonfinite_rejected_before_mutation():
    model = fixture_model()
    set_grad(model)
    model["lora"].grad[0] = float("nan")
    before = model["bridge"].grad.clone()
    with pytest.raises(FloatingPointError):
        clip.clip(model, lambda n: n, "role_clip", torch)
    assert torch.equal(before, model["bridge"].grad)


def test_missing_and_zero_gradients_distinguished():
    model = fixture_model()
    set_grad(model)
    model["lora"].grad = None
    model["residual"].grad.zero_()
    _, a = clip.clip(model, lambda n: n, "role_clip", torch)
    assert a["missing_grad_tensors"]["lora"] == 1
    assert a["zero_grad_tensors"]["residual"] == 1
    assert a["zero_grad_tensors"]["lora"] == 0


def test_unknown_role_fails():
    model = fixture_model()
    set_grad(model)
    with pytest.raises(ValueError):
        clip.clip(model, lambda n: "unknown", "role_clip", torch)


def test_optimizer_exact_coverage_required():
    model = fixture_model()
    groups = [{"name": r, "params": [model[r]]} for r in clip.ROLES]
    opt = torch.optim.AdamW(groups)
    clip.verify_optimizer_coverage(model, opt, lambda n: n)
    opt.param_groups[0]["params"].append(model["frozen"])
    with pytest.raises(ValueError):
        clip.verify_optimizer_coverage(model, opt, lambda n: n)


def test_frozen_data_write_and_parameter_replacement_detected():
    model = fixture_model()
    before = clip.value_guard(model, torch)
    model["frozen"].data.add_(1)
    with pytest.raises(RuntimeError, match="frozen_value"):
        clip.assert_value_guard(model, before, torch)
    model["frozen"].data.sub_(1)
    clip.assert_value_guard(model, before, torch)
    model["frozen"] = torch.nn.Parameter(model["frozen"].clone(), requires_grad=False)
    with pytest.raises(RuntimeError, match="parameters"):
        clip.assert_value_guard(model, before, torch)


def test_update_norm_and_cosine_measured_from_real_delta():
    model = fixture_model()
    set_grad(model)
    before = clip.parameter_snapshot(model)
    opt = torch.optim.AdamW(
        [{"name": r, "params": [model[r]], "lr": 1e-3} for r in clip.ROLES], weight_decay=0
    )
    opt.step()
    summary = clip.update_geometry(model, before, lambda n: n, torch)
    assert all(v["delta_l2"] > 0 for v in summary.values())
    vec = clip.update_vectors(model, before)
    assert all(
        abs(v - 1) < 1e-10
        for v in clip.paired_update_cosines(vec, vec, lambda n: n, torch).values()
    )
    assert all(v["steps"] == [1] for v in clip.adam_summary(opt, torch).values())


def test_adam_constant_scaling_need_not_increase_parameter_update():
    a = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    b = torch.nn.Parameter(a.detach().clone())
    opts = [torch.optim.AdamW([p], lr=1e-3, weight_decay=0) for p in (a, b)]
    for i in range(3):
        for p, o, scale in zip((a, b), opts, (1.0, 0.1)):
            p.grad = torch.tensor([i + 1.0, 2.0]) * scale
            o.step()
    assert torch.allclose(a, b, atol=1e-7, rtol=0)


def test_fixed_schedule_and_actual_lr():
    ids = [str(i) for i in range(320)]
    assert clip.exposure_schedule(ids, "global_clip") == clip.exposure_schedule(ids, "role_clip")
    assert clip.exposure_schedule(ids, "role_clip")["optimizer_update_budget"] == 80
    from scripts.w35_lr_control import ORIGINAL, RECENT

    phase = {
        "name": "x",
        "train_roles": list(clip.ROLES),
        "top_decoder_layer_count": 0,
        "learning_rates": dict(RECENT),
    }
    assert clip.phase_for_profile(phase, "role_clip")["learning_rates"] == ORIGINAL


def test_clip_does_not_advance_rng():
    model = fixture_model()
    set_grad(model)
    state = torch.get_rng_state().clone()
    clip.clip(model, lambda n: n, "role_clip", torch)
    assert torch.equal(state, torch.get_rng_state())


def test_plain_python_controller_lock_and_noise_are_guarded():
    from types import SimpleNamespace

    model = fixture_model()
    model.moe_controller = SimpleNamespace(
        router_locked=True, layers=[SimpleNamespace(router=SimpleNamespace(active_noise=0.0))]
    )
    before = clip.value_guard(model, torch)
    assert before["router_flags"]["__moe_controller.router_locked"] is True
    model.moe_controller.router_locked = False
    with pytest.raises(RuntimeError, match="router_flags"):
        clip.assert_value_guard(model, before, torch)
    model.moe_controller.router_locked = True
    model.moe_controller.layers[0].router.active_noise = 0.1
    with pytest.raises(RuntimeError, match="router_flags"):
        clip.assert_value_guard(model, before, torch)
