from __future__ import annotations

import copy

import pytest
import torch

from scripts.evaluate_agrimoe_fullscale_development_v1 import (
    _validate_checkpoint_metadata,
)
from scripts.finalize_agrimoe_fullscale_development_v1 import (
    _replacement_checks,
    select_rows,
)


def _config() -> dict[str, object]:
    return {
        "scope": "full-scale",
        "parents": {"w35_checkpoint": {"sha256": "w35"}},
        "training": {"seed": 20260830},
    }


def _checkpoint() -> dict[str, object]:
    return {
        "format_version": 1,
        "scope": "full-scale",
        "config_sha256": "config",
        "parent_w35_checkpoint_sha256": "w35",
        "model_state": {"weight": torch.ones(2)},
        "optimizer_steps": 752,
        "sample_exposures": 95_996,
        "seed": 20260830,
    }


def _row(sample_id: str, mode: str, prediction: str, loss: float) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "dataset": "dataset",
        "task_category": "task",
        "answer_mode": mode,
        "reference": "gold",
        "prompt_sha256": f"prompt-{sample_id}",
        "prediction": prediction,
        "matched_language_loss": loss,
    }


def test_checkpoint_metadata_accepts_exact_fullscale_contract() -> None:
    state = _validate_checkpoint_metadata(
        _checkpoint(), config=_config(), config_sha256="config"
    )
    assert set(state) == {"weight"}


def test_checkpoint_metadata_rejects_wrong_training_budget() -> None:
    checkpoint = _checkpoint()
    checkpoint["optimizer_steps"] = 751
    with pytest.raises(ValueError, match="metadata or lineage"):
        _validate_checkpoint_metadata(
            checkpoint, config=_config(), config_sha256="config"
        )


def test_selector_uses_fullscale_generation_and_lower_structured_loss() -> None:
    fullscale = [
        _row("generation", "generation", "fullscale-generation", 9.0),
        _row("short-fullscale", "short", "fullscale-short", 0.5),
        _row("short-tie", "short", "fullscale-tie", 1.0),
    ]
    w28 = [
        _row("generation", "generation", "w28-generation", 0.1),
        _row("short-fullscale", "short", "w28-short", 0.6),
        _row("short-tie", "short", "w28-tie", 1.0),
    ]

    selected, counts = select_rows(fullscale, w28)

    assert [row["prediction"] for row in selected] == [
        "fullscale-generation",
        "fullscale-short",
        "w28-tie",
    ]
    assert counts == {"w28": 1, "fullscale": 2}


def test_selector_rejects_nonfinite_loss() -> None:
    fullscale = [_row("short", "short", "fullscale", float("nan"))]
    w28 = [_row("short", "short", "w28", 1.0)]
    with pytest.raises(ValueError, match="non-finite"):
        select_rows(fullscale, w28)


def test_replacement_gate_requires_all_three_w36_core_metrics() -> None:
    candidate = {
        "primary": {
            "macro_dataset_task": 0.50,
            "answer_mode": {"generation": 0.51, "short": 0.41},
        }
    }
    baseline = copy.deepcopy(candidate)
    protocol = {
        "replacement_gate": {
            "maximum_drop_vs_w36": {
                "macro_dataset_task": 0.0,
                "generation": 0.0,
                "short": 0.0,
            }
        }
    }
    assert all(_replacement_checks(candidate, baseline, protocol).values())

    candidate["primary"]["answer_mode"]["short"] = 0.40
    checks = _replacement_checks(candidate, baseline, protocol)
    assert checks["short_not_below_w36"] is False
