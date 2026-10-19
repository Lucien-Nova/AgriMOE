from types import SimpleNamespace

import pytest
import torch

from scripts.w35_gradient_diagnostics import (
    choice_contract,
    component_geometry,
    cosine,
    diagnostic_indices,
    gradient_vector,
)


def record(mode="choice", sid="one"):
    return {"sample": SimpleNamespace(
        stage2=SimpleNamespace(sample_id=sid), answer_mode=mode,
        valid_letters=("A", "B"), options=("Rice", "Corn"), answer="B",
        question="Q?\n\nOptions:\nA. Rice\nB. Corn\n\n"
        "Answer with only one uppercase option letter.",
    ), "candidates": ("A", "B")}


def test_choice_contract_preserves_target_option_and_order():
    r = record()
    assert choice_contract(r)["target_option_index"] == 1
    r["candidates"] = ("B", "A")
    with pytest.raises(ValueError):
        choice_contract(r)


@pytest.mark.parametrize("failure", ["target", "duplicate", "order", "letters"])
def test_choice_contract_fails_closed(failure):
    r = record()
    if failure == "target":
        r["sample"].answer = "Corn"
    elif failure == "duplicate":
        r["sample"].question += "\nOptions:\nA. Rice\nB. Corn"
    elif failure == "order":
        r["sample"].options = ("Corn", "Rice")
    else:
        r["sample"].valid_letters = ("A", "A")
    with pytest.raises(ValueError):
        choice_contract(r)


def test_selection_uses_only_fit_choice_and_fixed_probes():
    fit = [record("short", "s"), record("choice", "c"), record("generation", "g")]
    parts = {"fit": fit, "fit_probe": [fit[0]], "monitor": [record("choice", "forbidden")]}
    assert diagnostic_indices(parts) == [0, 1]


def test_gradients_leave_parameters_and_grad_untouched():
    p = torch.nn.Parameter(torch.tensor([1., 2.]))
    q = torch.nn.Parameter(torch.tensor([3.]))
    initial = p.detach().clone()
    loss = p.square().sum()
    g = gradient_vector(loss, [p, q], retain_graph=True)
    assert torch.equal(g, torch.tensor([2., 4., 0.]))
    assert torch.equal(initial, p) and p.grad is None and q.grad is None
    assert torch.equal(gradient_vector(loss * 0., [p, q], retain_graph=False), torch.zeros(3))
    constant_grad = gradient_vector(torch.tensor(1.), [p, q], retain_graph=False)
    assert torch.equal(constant_grad, torch.zeros(3))


def test_geometry_sign_and_zero_vector_are_explicit():
    g = torch.tensor([1., 0.])
    result = component_geometry(g, -2 * g, torch.zeros(2))
    assert result["gold_vs_ranking_cosine"] == -1.
    assert result["gold_vs_auxiliary_cosine"] is None
    assert result["gold_dot_total"] == -1.
    assert cosine(g, g) == 1.
    with pytest.raises(FloatingPointError):
        cosine(g, torch.tensor([float("nan"), 0.]))
