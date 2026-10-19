from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts import finalize_uft_r2s_w24_development_from_progress as finalizer


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_finalization_protocol_rejects_test_before_artifact_loading(tmp_path: Path) -> None:
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(
        json.dumps(
            {
                "status": finalizer.EXPECTED_STATUS,
                "training_revision": 2,
                "data_boundary": {
                    "allowed_partitions": ["development"],
                    "test_forwards": 1,
                    "parameter_updates": 0,
                    "parameter_or_prompt_selection_from_test": False,
                },
            }
        )
    )

    with pytest.raises(ValueError, match="zero Test forwards"):
        finalizer.load_finalization_protocol(
            SimpleNamespace(
                protocol=protocol_path,
                protocol_sha256=_sha(protocol_path),
                output_dir=tmp_path,
            )
        )


def test_evaluation_identity_freezes_sample_order_and_budget() -> None:
    samples = [
        SimpleNamespace(stage2=SimpleNamespace(sample_id="one")),
        SimpleNamespace(stage2=SimpleNamespace(sample_id="two")),
    ]
    metadata = [
        {"dataset": "A", "task_id": 1},
        {"dataset": "B", "task_id": 2},
    ]

    identity = finalizer.evaluation_identity(
        protocol_sha256="finalizer",
        training_protocol_sha256="training",
        training_progress_sha256="progress",
        samples=samples,  # type: ignore[arg-type]
        metadata=metadata,
        batch_size=4,
        max_new_tokens=64,
    )

    assert identity["partition"] == "development"
    assert identity["sample_count"] == 2
    assert identity["batch_size"] == 4
    assert identity["max_new_tokens"] == 64
    assert len(identity["sample_order_sha256"]) == 64


def test_evaluation_resume_rejects_misaligned_accumulators() -> None:
    identity = {"sample_count": 2}
    state = {
        "format_version": 1,
        "identity": identity,
        "next_sample_index": 2,
        "losses": [1.0, 2.0],
        "predictions": ["one"],
        "references": ["one", "two"],
        "per_sample_loads": [torch.ones(2, 4)],
        "task_ids": [torch.ones(2, dtype=torch.long)],
        "modality_ids": [torch.ones(2, dtype=torch.long)],
    }

    with pytest.raises(ValueError, match="scalar accumulators are misaligned"):
        finalizer.validate_evaluation_state(state, identity)


def test_completed_training_progress_requires_full_boundary_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = torch.nn.Linear(2, 2, bias=False)
    schedule = [{"optimizer_steps": 3}]
    state = {
        "next_schedule_index": 1,
        "next_batch_index": 0,
        "optimizer": None,
        "scheduler": None,
        "global_optimizer_step": 2,
        "reports": [{"optimizer_steps": 3}],
        "model_state": {"weight": torch.ones(2, 2)},
    }
    monkeypatch.setattr(finalizer.v2, "validate_resume_lineage", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(finalizer, "expected_checkpoint_keys", lambda *_: {"weight"})

    with pytest.raises(ValueError, match="completed phase-boundary"):
        finalizer.validate_training_progress(
            state, audit={}, model=model, schedule=schedule
        )


def test_completed_training_progress_accepts_exact_tensor_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = torch.nn.Linear(2, 2, bias=False)
    schedule = [{"optimizer_steps": 3}]
    state = {
        "next_schedule_index": 1,
        "next_batch_index": 0,
        "optimizer": None,
        "scheduler": None,
        "global_optimizer_step": 3,
        "reports": [{"optimizer_steps": 3}],
        "model_state": {"weight": torch.ones(2, 2)},
    }
    monkeypatch.setattr(finalizer.v2, "validate_resume_lineage", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(finalizer, "expected_checkpoint_keys", lambda *_: {"weight"})

    finalizer.validate_training_progress(state, audit={}, model=model, schedule=schedule)


def test_existing_checkpoint_must_equal_completed_progress(tmp_path: Path) -> None:
    progress_path = tmp_path / "progress.pt"
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save({"model_state": {"weight": torch.ones(2, 2)}}, progress_path)
    torch.save(
        {
            "format_version": 2,
            "scope": "scope",
            "protocol_sha256": "protocol",
            "model_state": {"weight": torch.zeros(2, 2)},
            "reports": [],
        },
        checkpoint_path,
    )

    with pytest.raises(ValueError, match="not recoverable"):
        finalizer.write_or_validate_checkpoint(
            checkpoint_path=checkpoint_path,
            training_progress_path=progress_path,
            training_progress_sha256=_sha(progress_path),
            training_protocol_sha256="protocol",
            scope="scope",
            reports=[],
        )
