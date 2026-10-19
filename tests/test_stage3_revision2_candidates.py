from dataclasses import replace

import torch

from agrimoe.data import AgriculturalSemantics, Stage2Sample, VisionLanguageSample
from scripts.train_stage3_revision2_candidates import train_only_grouped_split


def make_sample(source: str, pair_index: int, task_id: int) -> VisionLanguageSample:
    prefix = "cddm" if source == "CDDM" else "plant-expert"
    semantics = AgriculturalSemantics(
        task_id=task_id,
        task_description=f"task {task_id}",
    )
    stage2 = Stage2Sample(
        sample_id=f"{prefix}-{pair_index}-{task_id}",
        pair_id=f"{prefix}-pair-{pair_index}",
        visual_tokens=torch.zeros(2, 4),
        modality_ids=torch.zeros(2, dtype=torch.long),
        semantics=semantics,
        text_embedding=torch.zeros(6),
    )
    return VisionLanguageSample(stage2, "question", "answer")


def test_candidate_split_is_pair_isolated_balanced_and_deterministic() -> None:
    samples = [
        make_sample(source, pair_index, task_id)
        for source in ("CDDM", "PlantExpertVQA")
        for pair_index in range(100)
        for task_id in range(6)
    ]

    first = train_only_grouped_split(
        samples,
        train_per_dataset=60,
        calibration_per_dataset=12,
        batch_size=2,
    )
    second = train_only_grouped_split(
        list(reversed(samples)),
        train_per_dataset=60,
        calibration_per_dataset=12,
        batch_size=2,
    )

    train, calibration, audit = first
    assert audit["pair_overlap_count"] == 0
    assert audit["train_count"] == 120
    assert audit["calibration_count"] == 24
    assert audit["sha256"] == second[2]["sha256"]
    assert {sample.stage2.pair_id for sample in train}.isdisjoint(
        sample.stage2.pair_id for sample in calibration
    )


def test_candidate_split_rejects_pair_leakage_fields_missing() -> None:
    sample = make_sample("CDDM", 0, 0)
    sample = replace(sample, stage2=replace(sample.stage2, pair_id=None))

    try:
        train_only_grouped_split(
            [sample],
            train_per_dataset=6,
            calibration_per_dataset=6,
            batch_size=1,
        )
    except ValueError as error:
        assert "pair_id" in str(error)
    else:
        raise AssertionError("missing pair_id must fail closed")
