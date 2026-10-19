from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from agrimoe.evaluation import (
    LockedOutputDirectory,
    bootstrap_mean_confidence_interval,
    paired_bootstrap_difference,
    reconstruction_sample_metrics,
    require_development_split,
    verify_stage1_formal_lock,
)
from agrimoe.evaluation.retrieval import bidirectional_retrieval_metrics


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_reconstruction_metrics_score_only_masked_values() -> None:
    target = torch.full((1, 3, 12, 12), 0.5)
    prediction = target.clone()
    prediction[:, :, :6] = 0.0
    mask = torch.zeros((1, 1, 12, 12), dtype=torch.bool)
    mask[:, :, 6:] = True

    rows = reconstruction_sample_metrics(
        prediction,
        target,
        mask,
        ["sample-1"],
        include_spectral=True,
    )

    assert rows[0]["mse"] == 0.0
    assert rows[0]["psnr"] == pytest.approx(120.0)
    assert rows[0]["ssim"] == pytest.approx(1.0)
    assert rows[0]["sam"] == pytest.approx(0.0)
    assert rows[0]["sid"] == pytest.approx(0.0)


def test_retrieval_report_contains_mrr_and_per_query_rows() -> None:
    first = torch.eye(3)
    second = first[[2, 0, 1]]
    report = bidirectional_retrieval_metrics(
        first,
        second,
        ["a", "b", "c"],
        ["c", "a", "b"],
        (1, 2),
    )

    assert report["metrics"]["mean_r@1"] == 1.0
    assert report["metrics"]["mean_mrr"] == 1.0
    assert len(report["per_query"]) == 6


def test_bootstrap_is_deterministic_and_paired_direction_is_fixed() -> None:
    first = bootstrap_mean_confidence_interval([1.0, 2.0, 3.0], resamples=100, seed=7)
    second = bootstrap_mean_confidence_interval([1.0, 2.0, 3.0], resamples=100, seed=7)
    difference = paired_bootstrap_difference(
        [2.0, 3.0],
        [1.0, 1.0],
        resamples=100,
        seed=7,
    )

    assert first == second
    assert difference["mean"] == pytest.approx(1.5)
    assert difference["direction"] == "first_minus_second"


def test_development_guard_rejects_sealed_aliases() -> None:
    assert require_development_split("validation") == "validation"
    with pytest.raises(PermissionError, match="sealed Track A"):
        require_development_split("formal_test")


def test_stage1_lock_verifies_checkpoint_and_manifest_sha(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    manifest = tmp_path / "manifest.json"
    checkpoint.write_bytes(b"checkpoint")
    manifest.write_text("{}")
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            {
                "status": "frozen",
                "selected_checkpoint": {
                    "epoch": 8,
                    "sha256": sha256(checkpoint),
                    "load_audit": "PASS",
                },
                "manifests": {"fixture": sha256(manifest)},
            }
        )
    )

    audit = verify_stage1_formal_lock(
        lock,
        checkpoint,
        manifest_path=manifest,
        manifest_key="fixture",
    )

    assert audit["selected_epoch"] == 8
    checkpoint.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checkpoint SHA-256 mismatch"):
        verify_stage1_formal_lock(lock, checkpoint)


def test_locked_output_directory_refuses_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "result"
    with LockedOutputDirectory(output) as temporary:
        (temporary / "report.json").write_text("{}")
    assert (output / "report.json").is_file()

    with pytest.raises(FileExistsError, match="already exists"):
        with LockedOutputDirectory(output):
            pass
