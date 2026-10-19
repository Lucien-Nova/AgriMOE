import torch
from torch import nn

from agrimoe.data import AgriculturalSemantics, UnifiedAgriSample
from scripts.evaluate_stage3_spectral_interventions import (
    REMOTE_TASKS,
    PairedBatchSampler,
    RemoteSourceSample,
    load_resized_trainable_state,
    paired_modality_views,
    remote_task,
)


class ExpandedTasks(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.task_embedding = nn.Embedding(10, 4)
        self.shared = nn.Linear(4, 4)


def test_remote_task_mapping_uses_distinct_remote_semantics() -> None:
    assert remote_task("captioning", None) == REMOTE_TASKS[0]
    assert remote_task("binary", "presence") == REMOTE_TASKS[1]
    assert remote_task("mcq", "adjacency") == REMOTE_TASKS[2]
    assert remote_task("mcq", "country") == REMOTE_TASKS[3]


def test_resized_checkpoint_preserves_new_task_rows(tmp_path) -> None:
    module = ExpandedTasks()
    new_rows = module.task_embedding.weight.detach()[6:].clone()
    old_state = {
        "task_embedding.weight": torch.full((6, 4), 2.0),
        "shared.weight": torch.full((4, 4), 3.0),
        "shared.bias": torch.full((4,), 4.0),
    }
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"trainable_model": old_state}, checkpoint)

    report = load_resized_trainable_state(module, checkpoint)

    assert report == {
        "exact_tensors": 2,
        "expanded_task_tensors": 1,
        "obsolete_specialist_dense_tensors": 0,
        "other_skipped_tensors": 0,
    }
    assert torch.equal(module.task_embedding.weight[:6], torch.full((6, 4), 2.0))
    assert torch.equal(module.task_embedding.weight[6:], new_rows)


def test_paired_views_change_only_visual_modality() -> None:
    image = UnifiedAgriSample(
        sample_id="patch",
        rgb=torch.rand(3, 8, 8),
        msi=torch.rand(12, 8, 8),
        wavelengths={"msi": torch.arange(12, dtype=torch.float32)},
        pair_id="pair",
    )
    source = RemoteSourceSample(
        sample_id="annotation",
        image=image,
        semantics=AgriculturalSemantics(task_id=6, task_description="land cover"),
        question="What land cover is present?",
        answer="Cropland.",
    )

    rgb_sources, msi_sources = paired_modality_views([source])

    assert rgb_sources[0].image.rgb is not None
    assert rgb_sources[0].image.msi is None
    assert msi_sources[0].image.rgb is None
    assert msi_sources[0].image.msi is not None
    assert rgb_sources[0].image.pair_id == msi_sources[0].image.pair_id
    assert rgb_sources[0].question == msi_sources[0].question
    assert rgb_sources[0].answer == msi_sources[0].answer
    assert rgb_sources[0].semantics == msi_sources[0].semantics


def test_paired_batch_sampler_keeps_counterfactuals_together() -> None:
    sampler = PairedBatchSampler(pair_count=4, seed=7, group_size=3)
    batches = list(sampler)

    assert sorted(batches) == [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [9, 10, 11],
    ]
    assert all(group == list(range(group[0], group[0] + 3)) for group in batches)
