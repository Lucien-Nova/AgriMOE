import pytest

from scripts.diagnose_stage3_sickle_expert_pairs import pair_loss_deltas


def test_pair_loss_deltas_use_deterministic_baseline() -> None:
    baseline = {"crop_msi": {"loss": 1.0}, "transplant_msi": {"loss": 2.0}}
    pairs = {
        "0+2": {"crop_msi": {"loss": 0.7}, "transplant_msi": {"loss": 2.1}}
    }

    deltas = pair_loss_deltas(baseline, pairs)

    assert deltas["0+2"]["crop_msi"] == pytest.approx(-0.3)
    assert deltas["0+2"]["transplant_msi"] == pytest.approx(0.1)
