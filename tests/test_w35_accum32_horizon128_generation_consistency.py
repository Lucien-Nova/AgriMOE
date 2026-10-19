import pytest
import torch

from scripts import w35_accum32_horizon128_generation_consistency as treatment


def fake_source(monkeypatch, total=2.0):
    monkeypatch.setattr(
        treatment.source,
        "weighted_objective",
        lambda *args, **kwargs: (torch.tensor(total), {"optimized_total": total}),
    )


def test_generation_adds_registered_parent_consistency(monkeypatch):
    fake_source(monkeypatch)
    total, audit = treatment.weighted_objective(
        mode="generation", parent_token_kl=torch.tensor(0.25)
    )
    assert total.item() == pytest.approx(2.25)
    assert audit["parent_token_kl"] == pytest.approx(0.25)
    assert audit["parent_consistency_weight"] == 1.0
    assert audit["optimized_total_before_consistency"] == 2.0


def test_structured_mode_is_bitwise_unchanged(monkeypatch):
    fake_source(monkeypatch)
    total, audit = treatment.weighted_objective(mode="short", parent_token_kl=None)
    assert total.item() == 2.0
    assert audit["parent_consistency_contribution"] == 0.0


@pytest.mark.parametrize(
    "mode,value,error",
    [
        ("generation", None, ValueError),
        ("short", torch.tensor(0.1), ValueError),
        ("generation", torch.tensor(float("nan")), FloatingPointError),
    ],
)
def test_consistency_contract_rejects_scope_or_numeric_drift(monkeypatch, mode, value, error):
    fake_source(monkeypatch)
    with pytest.raises(error):
        treatment.weighted_objective(mode=mode, parent_token_kl=value)


def test_constants_match_prior_registered_distillation_recipe():
    assert treatment.DISTILLATION_TOP_K == 32
    assert treatment.CONSISTENCY_WEIGHT == 1.0
    assert treatment.MODE_WEIGHTS["generation"] == 1.5
