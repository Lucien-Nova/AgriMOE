from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.aggregate_track_a_common_decoder_development import summarize_three_seed
from scripts.build_track_a_checkpoint_registry import audit_run
from scripts.evaluate_track_a_common_decoder_development import (
    ordered_id_sha256,
    registry_records_for_group,
)


def test_three_seed_summary_uses_sample_standard_deviation() -> None:
    summary = summarize_three_seed([1.0, 2.0, 3.0])

    assert summary["mean"] == 2.0
    assert summary["standard_deviation"] == 1.0
    assert summary["ci95_low"] < summary["mean"] < summary["ci95_high"]


def test_registry_group_requires_exact_ordered_seed_set() -> None:
    registry = {
        "seeds": [7, 8, 9],
        "records": [
            {
                "dataset": "fixture",
                "modality": "rgb",
                "model_code": "V0",
                "seed": seed,
            }
            for seed in (9, 7, 8)
        ],
    }

    records = registry_records_for_group(registry, "fixture", "rgb", "V0")

    assert [record["seed"] for record in records] == [7, 8, 9]
    assert ordered_id_sha256(["a", "b"]) != ordered_id_sha256(["b", "a"])


def test_checkpoint_registry_audits_earliest_best_epoch(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    history = []
    for epoch in range(10):
        mse = 0.5 if epoch in {3, 4} else 1.0 + epoch
        history.append(
            {
                "epoch": epoch,
                "development": {"masked_mse": mse, "sample_count": 2},
            }
        )
    (run_dir / "history.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in history)
    )
    (run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "formal_result": False,
                "smoke": False,
                "sealed_test_forward_count": 0,
                "model_code": "V0",
                "development_sample_count": 2,
                "protocol_sha256": "a" * 64,
            }
        )
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "dataset": "fixture",
                "modality": "rgb",
                "model_id": "fixture-model",
                "seed": 7,
                "best_epoch": 3,
                "best_development_masked_mse": 0.5,
            }
        )
    )
    torch.save(
        {
            "epoch": 3,
            "best_epoch": 3,
            "best_development_mse": 0.5,
            "encoder_model_id": "fixture-model",
            "modality": "rgb",
            "decoder": {},
        },
        run_dir / "checkpoint_best.pt",
    )

    record = audit_run(run_dir, tmp_path)

    assert record["best_epoch"] == 3
    assert record["best_development_masked_mse"] == pytest.approx(0.5)
