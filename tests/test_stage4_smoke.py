from __future__ import annotations

from dataclasses import replace

import pytest

from agrimoe.data import AgriculturalSemantics, Stage2Sample, VisionLanguageSample
from scripts.train_stage4_multitask_smoke import select_balanced_samples


def make_sample(source: str, task_id: int, position: int) -> VisionLanguageSample:
    import torch

    semantics = AgriculturalSemantics(task_id=task_id, task_description=f"task {task_id}")
    stage2 = Stage2Sample(
        sample_id=f"{source}-{task_id}-{position}",
        visual_tokens=torch.zeros(2, 4),
        modality_ids=torch.zeros(2, dtype=torch.long),
        semantics=semantics,
    )
    return VisionLanguageSample(stage2, "question", "answer")


def test_stage4_smoke_selection_balances_dataset_task_buckets() -> None:
    samples = [
        make_sample(source, task, position)
        for source in ("cddm", "plant")
        for task in range(6)
        for position in range(2)
    ]

    selected, counts = select_balanced_samples(samples, samples_per_bucket=1)

    assert len(selected) == 12
    assert len(counts) == 12
    assert set(counts.values()) == {1}


def test_stage4_smoke_selection_rejects_missing_bucket() -> None:
    samples = [
        make_sample(source, task, 0)
        for source in ("cddm", "plant")
        for task in range(6)
    ]
    samples = [
        replace(sample, question="still valid")
        for sample in samples
        if sample.stage2.sample_id != "plant-5-0"
    ]

    with pytest.raises(ValueError, match="misses dataset-task buckets"):
        select_balanced_samples(samples, samples_per_bucket=1)
