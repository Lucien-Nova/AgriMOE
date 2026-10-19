from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from scripts import evaluate_uft_r2s_w24_v7_formal as formal_v7


def completed_progress(identity: dict) -> dict:
    return {
        "format_version": 1,
        "identity": identity,
        "next_sequence_index": 1,
        "processed_batch_count": 1,
        "resume_count": 0,
        "rows": {"0": {"sample_id": "sample-a"}},
        "per_sample_loads": [torch.ones(1, 4)],
        "task_ids": [torch.ones(1, 2, dtype=torch.long)],
        "modality_ids": [torch.ones(1, dtype=torch.long)],
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": [],
    }


def source() -> SimpleNamespace:
    return SimpleNamespace(
        sample_id="sample-a",
        dataset="AgMMU",
        task_category="species",
        answer_mode="choice",
        valid_letters=("A", "B"),
        question="Question?",
        options=("first", "second"),
        image_labels=(),
        image_paths=(),
    )


def test_existing_exact_prefix_resumes_without_repeating_completed_rows(
    tmp_path, monkeypatch
) -> None:
    identity = {"sample_count": 1, "dataset": "plantexpertvqa"}
    progress = tmp_path / "result.progress.pt"
    torch.save(completed_progress(identity), progress)
    monkeypatch.setattr(formal_v7.torch.cuda, "set_rng_state_all", lambda _: None)
    monkeypatch.setattr(
        formal_v7, "expert_load_statistics", lambda _: {"load": "preserved"}
    )
    monkeypatch.setattr(formal_v7, "group_expert_mutual_information", lambda *_: 0.0)

    def forbidden_forward(_):
        raise AssertionError("a completed prefix row was repeated")

    rows, routing, audit = formal_v7.resumable_evaluate(
        samples=[object()],
        sources=[source()],
        online=object(),
        vocabulary=object(),
        candidate_groups={},
        device=torch.device("cpu"),
        batch_size=4,
        progress_path=progress,
        identity=identity,
        checkpoint_interval_batches=250,
        seed=1,
        encode_batch=forbidden_forward,
    )
    assert rows == [{"sample_id": "sample-a"}]
    assert routing["load"] == "preserved"
    assert audit["resume_count"] == 1
    assert audit["sample_count"] == 1


def test_existing_progress_rejects_identity_change_before_resume(
    tmp_path, monkeypatch
) -> None:
    identity = {"sample_count": 1, "dataset": "plantexpertvqa"}
    progress = tmp_path / "result.progress.pt"
    torch.save(completed_progress(identity), progress)
    monkeypatch.setattr(formal_v7.torch.cuda, "set_rng_state_all", lambda _: None)
    changed = {**identity, "dataset": "earthvqa_val"}
    with pytest.raises(ValueError, match="formal resume identity mismatch"):
        formal_v7.resumable_evaluate(
            samples=[object()],
            sources=[source()],
            online=object(),
            vocabulary=object(),
            candidate_groups={},
            device=torch.device("cpu"),
            batch_size=4,
            progress_path=progress,
            identity=changed,
            checkpoint_interval_batches=250,
            seed=1,
        )
