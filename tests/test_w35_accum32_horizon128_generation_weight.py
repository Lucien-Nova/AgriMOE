import copy

import pytest
import torch

from scripts import w35_accum32_horizon128_generation_weight as treatment
from scripts.w35_lr_control import ORIGINAL, RECENT


def phase():
    return {
        "name": "adapter_only_small_fit",
        "train_roles": list(RECENT),
        "top_decoder_layer_count": 0,
        "learning_rates": dict(RECENT),
    }


def test_only_generation_mode_weight_changes():
    assert treatment.SOURCE_MODE_WEIGHTS == {
        "generation": 1.0,
        "short": 1.5,
        "choice": 1.5,
        "numeric": 1.25,
        "numeric_range": 1.25,
    }
    assert treatment.MODE_WEIGHTS == {
        **treatment.SOURCE_MODE_WEIGHTS,
        "generation": 1.5,
    }


def test_phase_and_horizon_are_inherited_exactly():
    source = phase()
    before = copy.deepcopy(source)
    result = treatment.phase_for_arm(source, treatment.ARMS[0])
    assert source == before
    assert result["learning_rates"] == ORIGINAL
    assert treatment.ACCUMULATION == {treatment.ARMS[0]: 32}
    assert treatment.EXPOSURE_CAP == 128
    assert treatment.CHECK_EXPOSURES == (64, 128)


def test_objective_reweights_generation_only(monkeypatch):
    def source_objective(*args, mode, **kwargs):
        weight = treatment.SOURCE_MODE_WEIGHTS[mode]
        total = torch.tensor(2.0 * weight, requires_grad=True)
        return total, {"mode_weight": weight, "optimized_total": float(total.detach())}

    monkeypatch.setattr(treatment.objective, "weighted_objective", source_objective)
    generation, generation_audit = treatment.weighted_objective(mode="generation")
    short, short_audit = treatment.weighted_objective(mode="short")
    assert generation.item() == pytest.approx(3.0)
    assert generation_audit["source_mode_weight"] == 1.0
    assert generation_audit["mode_weight"] == 1.5
    assert short.item() == pytest.approx(3.0)
    assert short_audit["source_mode_weight"] == short_audit["mode_weight"] == 1.5


def test_pack_and_schedule_retain_exact_source_payload():
    records = {"fit": [object()], "monitor": [object()], "fit_probe": [object()]}
    source = {"config_sha256": "source", "context": object(), "arms": {"format_aligned": records}}
    result = treatment.single_train_pack(source, "source", "new")
    assert result["arms"][treatment.ARMS[0]] is records
    ids = [f"sample-{index}" for index in range(128)]
    assert treatment.exposure_schedule(ids, treatment.ARMS[0])["optimizer_update_budget"] == 4
    with pytest.raises(ValueError):
        treatment.exposure_schedule(ids, "wrong")
