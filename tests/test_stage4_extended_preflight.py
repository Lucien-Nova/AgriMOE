import torch

from agrimoe.data import AgriculturalSemantics, Stage2Sample, VisionLanguageSample
from scripts.train_stage4_extended_preflight import cache_coverage


def make_sample(source: str, task_id: int) -> VisionLanguageSample:
    stage2 = Stage2Sample(
        sample_id=f"stage4-{source}-task-{task_id}",
        visual_tokens=torch.zeros(2, 4),
        modality_ids=torch.zeros(2, dtype=torch.long),
        semantics=AgriculturalSemantics(
            task_id=task_id, task_description=f"task {task_id}"
        ),
    )
    return VisionLanguageSample(stage2, "question", "answer")


def test_extended_preflight_coverage_requires_four_sources_and_ten_tasks() -> None:
    sources = ("CDDM", "PlantExpertVQA", "EarthVQA", "AgroInstruct")
    samples = []
    for task_id in range(10):
        source = sources[min(task_id // 3, len(sources) - 1)]
        samples.append(make_sample(source, task_id))

    coverage = cache_coverage(samples)

    assert coverage["all_sources_present"]
    assert coverage["rgb_and_remote_tasks_present"]
