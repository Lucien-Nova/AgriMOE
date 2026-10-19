from dataclasses import replace

import torch

from agrimoe.data import AgriculturalSemantics, Stage2Sample, VisionLanguageSample
from scripts.train_stage3_revision3_candidates import train_only_three_fold_split


def make_sample(source: str, pair_index: int, task_id: int) -> VisionLanguageSample:
    prefix = "cddm" if source == "CDDM" else "plant-expert"
    stage2 = Stage2Sample(
        sample_id=f"{prefix}-{pair_index}-{task_id}",
        pair_id=f"{prefix}-pair-{pair_index}",
        visual_tokens=torch.zeros(2, 4),
        modality_ids=torch.zeros(2, dtype=torch.long),
        semantics=AgriculturalSemantics(
            task_id=task_id,
            task_description=f"task {task_id}",
        ),
        text_embedding=torch.zeros(6),
    )
    return VisionLanguageSample(stage2, "question", "answer")


def test_revision3_three_folds_are_pair_isolated_and_deterministic() -> None:
    samples = [
        make_sample(source, pair_index, task_id)
        for source in ("CDDM", "PlantExpertVQA")
        for pair_index in range(300)
        for task_id in range(6)
    ]
    folds = [
        train_only_three_fold_split(
            samples,
            fold_index=fold_index,
            train_per_task=30,
            calibration_per_task=12,
            generation_per_task=4,
            batch_size=2,
        )
        for fold_index in range(3)
    ]

    calibration_ids = [{sample.stage2.sample_id for sample in fold[1]} for fold in folds]
    assert all(fold[3]["pair_overlap_count"] == 0 for fold in folds)
    assert all(fold[3]["train_count"] == 360 for fold in folds)
    assert all(fold[3]["calibration_count"] == 144 for fold in folds)
    assert all(fold[3]["generation_count"] == 48 for fold in folds)
    assert calibration_ids[0].isdisjoint(calibration_ids[1])
    assert calibration_ids[0].isdisjoint(calibration_ids[2])
    assert calibration_ids[1].isdisjoint(calibration_ids[2])
    reversed_fold = train_only_three_fold_split(
        list(reversed(samples)),
        fold_index=0,
        train_per_task=30,
        calibration_per_task=12,
        generation_per_task=4,
        batch_size=2,
    )
    assert folds[0][3]["train_sha256"] == reversed_fold[3]["train_sha256"]


def test_revision3_split_fails_closed_without_pair_id() -> None:
    sample = make_sample("CDDM", 0, 0)
    sample = replace(sample, stage2=replace(sample.stage2, pair_id=None))

    try:
        train_only_three_fold_split(
            [sample],
            fold_index=0,
            train_per_task=1,
            calibration_per_task=1,
            generation_per_task=1,
            batch_size=1,
        )
    except ValueError as error:
        assert "pair_id" in str(error)
    else:
        raise AssertionError("missing pair_id must fail closed")
