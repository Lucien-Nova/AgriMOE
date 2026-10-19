import pytest
import torch

from agrimoe.data import AgriculturalSemantics, Stage2Sample, VisionLanguageSample
from scripts.prepare_stage4_spectral_rehearsal_manifest import paired_record


def make_sample(sample_id: str) -> VisionLanguageSample:
    stage2 = Stage2Sample(
        sample_id=sample_id,
        visual_tokens=torch.zeros(2, 4),
        modality_ids=torch.zeros(2, dtype=torch.long),
        semantics=AgriculturalSemantics(task_id=10, task_description="crop"),
        pair_id="pair",
    )
    return VisionLanguageSample(stage2, "question", "answer")


def test_spectral_pair_requires_distinct_modalities() -> None:
    first = make_sample("SICKLE-rgb")
    second = make_sample("SICKLE-msi")

    with pytest.raises(ValueError, match="distinct modalities"):
        paired_record("SICKLE", first, second)
