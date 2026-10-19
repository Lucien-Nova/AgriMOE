from pathlib import Path

import pytest
import torch

from scripts.reevaluate_stage3_sickle_route_ablation import (
    verify_router_checkpoint_unchanged,
)


def _checkpoint(path: Path, value: float) -> None:
    torch.save({"trainable_model": {"router.weight": torch.tensor([value])}}, path)


def test_locked_router_checkpoint_must_remain_bit_identical(tmp_path: Path) -> None:
    calibrated = tmp_path / "calibrated.pt"
    trained = tmp_path / "trained.pt"
    _checkpoint(calibrated, 1.0)
    _checkpoint(trained, 1.0)

    report = verify_router_checkpoint_unchanged(calibrated, trained)

    assert report["bit_identical"]


def test_locked_router_checkpoint_rejects_parameter_drift(tmp_path: Path) -> None:
    calibrated = tmp_path / "calibrated.pt"
    trained = tmp_path / "trained.pt"
    _checkpoint(calibrated, 1.0)
    _checkpoint(trained, 2.0)

    with pytest.raises(ValueError, match="changed"):
        verify_router_checkpoint_unchanged(calibrated, trained)
