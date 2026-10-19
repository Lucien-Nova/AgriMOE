import pytest
import torch

from scripts import w35_accum32_horizon128_generation4_choice1_consistency as treatment


def fake_source(monkeypatch, total=2.0):
    monkeypatch.setattr(
        treatment.objective,
        "weighted_objective",
        lambda *args, **kwargs: (torch.tensor(total), {"optimized_total": total}),
    )


@pytest.mark.parametrize(
    "mode,expected_total,expected_weight",
    [("generation", 3.0, 4.0), ("choice", 2.25, 1.0)],
)
def test_registered_modes_use_distinct_weights(
    monkeypatch, mode, expected_total, expected_weight
):
    fake_source(monkeypatch)
    total, audit = treatment.weighted_objective(
        mode=mode,
        parent_token_kl=torch.tensor(0.25),
    )
    assert total.item() == pytest.approx(expected_total)
    assert audit["parent_token_kl"] == pytest.approx(0.25)
    assert audit["parent_consistency_weight"] == expected_weight
    assert audit["parent_consistency_weights"] == {"generation": 4.0, "choice": 1.0}


def test_other_modes_remain_unchanged(monkeypatch):
    fake_source(monkeypatch)
    total, audit = treatment.weighted_objective(mode="short", parent_token_kl=None)
    assert total.item() == 2.0
    assert audit["parent_consistency_contribution"] == 0.0
    assert audit["parent_consistency_weight"] == 0.0


@pytest.mark.parametrize(
    "mode,value,error",
    [
        ("generation", None, ValueError),
        ("choice", None, ValueError),
        ("short", torch.tensor(0.1), ValueError),
        ("generation", torch.tensor(float("nan")), FloatingPointError),
    ],
)
def test_consistency_contract_rejects_scope_or_numeric_drift(
    monkeypatch, mode, value, error
):
    fake_source(monkeypatch)
    with pytest.raises(error):
        treatment.weighted_objective(mode=mode, parent_token_kl=value)


def test_constants_freeze_the_single_registered_treatment():
    assert treatment.CONSISTENCY_MODES == {"generation", "choice"}
    assert treatment.CONSISTENCY_WEIGHTS == {"generation": 4.0, "choice": 1.0}
    assert treatment.DISTILLATION_TOP_K == 32
    assert treatment.MODE_WEIGHTS["generation"] == 1.5
