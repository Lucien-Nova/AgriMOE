from pathlib import Path

import pytest
import torch

from scripts.aggregate_stage2b_revision3_formal_correction_v1 import (
    corrected_validate_checkpoint,
)


def write_checkpoint(path: Path, next_epoch: int) -> None:
    torch.save(
        {
            "next_epoch": next_epoch,
            "trainable_model": {"weight": torch.ones(2)},
        },
        path,
    )


def test_correction_accepts_matching_epoch_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint_epoch_003.pt"
    write_checkpoint(path, 3)

    assert len(corrected_validate_checkpoint(path)) == 64


def test_correction_requires_five_for_final_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint_trainable.pt"
    write_checkpoint(path, 4)

    with pytest.raises(ValueError, match="expected=5"):
        corrected_validate_checkpoint(path)
