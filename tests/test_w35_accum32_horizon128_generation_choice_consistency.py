import pytest
import torch

from scripts import w35_accum32_horizon128_generation_choice_consistency as treatment


def fake_source(monkeypatch, total=2.0):
    monkeypatch.setattr(
        treatment.objective,
        "weighted_objective",
        lambda *args, **kwargs: (torch.tensor(total), {"optimized_total": total}),
    )


@pytest.mark.parametrize("mode", ["generation", "choice"])
def test_registered_modes_add_parent_consistency(monkeypatch, mode):
    fake_source(monkeypatch)
    total, audit = treatment.weighted_objective(
        mode=mode,
        parent_token_kl=torch.tensor(0.25),
    )
    assert total.item() == pytest.approx(2.25)
    assert audit["parent_token_kl"] == pytest.approx(0.25)
    assert audit["parent_consistency_enabled_modes"] == ["choice", "generation"]


def test_other_modes_remain_unchanged(monkeypatch):
    fake_source(monkeypatch)
    total, audit = treatment.weighted_objective(mode="short", parent_token_kl=None)
    assert total.item() == 2.0
    assert audit["parent_consistency_contribution"] == 0.0


@pytest.mark.parametrize(
    "mode,value,error",
    [
        ("generation", None, ValueError),
        ("choice", None, ValueError),
        ("short", torch.tensor(0.1), ValueError),
        ("choice", torch.tensor(float("nan")), FloatingPointError),
    ],
)
def test_consistency_contract_rejects_scope_or_numeric_drift(
    monkeypatch, mode, value, error
):
    fake_source(monkeypatch)
    with pytest.raises(error):
        treatment.weighted_objective(mode=mode, parent_token_kl=value)


def test_constants_reuse_the_registered_generation_recipe():
    assert treatment.CONSISTENCY_MODES == {"generation", "choice"}
    assert treatment.DISTILLATION_TOP_K == 32
    assert treatment.CONSISTENCY_WEIGHT == 1.0
    assert treatment.MODE_WEIGHTS["choice"] == 1.5
