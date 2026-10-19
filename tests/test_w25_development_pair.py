import numpy as np
import pytest

from scripts.evaluate_uft_r2s_w25_development_pair import (
    paired_bootstrap,
    paired_token_f1,
)


def row(sample_id: str, prediction: str, reference: str = "green leaf") -> dict:
    return {
        "sample_id": sample_id,
        "prediction": prediction,
        "reference": reference,
    }


def test_paired_token_f1_aligns_rows_and_returns_candidate_delta() -> None:
    parent = [row("a", "leaf"), row("b", "wrong")]
    candidate = [row("a", "green leaf"), row("b", "green")]

    differences, checks = paired_token_f1(parent, candidate)

    assert checks == {"sample_id_alignment": True, "reference_alignment": True}
    assert differences.shape == (2,)
    assert differences.mean() > 0


def test_paired_token_f1_rejects_identity_drift() -> None:
    with pytest.raises(ValueError, match="strictly aligned"):
        paired_token_f1([row("a", "leaf")], [row("b", "leaf")])


def test_bootstrap_is_deterministic() -> None:
    differences = np.asarray([0.1, -0.2, 0.4, 0.3])

    first = paired_bootstrap(differences, seed=7, draws=100)
    second = paired_bootstrap(differences, seed=7, draws=100)

    assert first == second
    assert first["mean_delta"] == pytest.approx(0.15)
