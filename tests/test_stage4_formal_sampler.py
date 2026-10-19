from agrimoe.data.stage4_formal import (
    FAMILY_RATIOS,
    HierarchicalStage4Sampler,
    HomogeneousEvaluationBatchSampler,
)
from scripts.train_stage4_formal_seed import choose_epoch


def test_hierarchical_sampler_matches_frozen_family_ratios() -> None:
    metadata = [
        {"dataset": f"dataset-{task_id}", "task_id": task_id, "modality_ids": [0]}
        for task_id in range(13)
    ]
    sampler = HierarchicalStage4Sampler(metadata, epoch_size=100, seed=7)

    selected = list(sampler)

    assert len(selected) == 100
    assert sampler.last_observed == {
        family: int(100 * ratio) for family, ratio in FAMILY_RATIOS.items()
    }
    assert list(HierarchicalStage4Sampler(metadata, 100, 7)) == selected


def test_hierarchical_sampler_changes_deterministically_by_epoch() -> None:
    metadata = [
        {"dataset": "shared", "task_id": task_id, "modality_ids": [0]}
        for task_id in range(13)
        for _ in range(3)
    ]
    sampler = HierarchicalStage4Sampler(metadata, epoch_size=50, seed=11)

    first = list(sampler)
    second = list(sampler)

    assert first != second


def test_evaluation_batches_never_cross_groups() -> None:
    groups = (("A", 0), ("B", 1), ("A", 0), ("B", 1), ("B", 1))

    batches = list(HomogeneousEvaluationBatchSampler(groups, batch_size=2))

    assert all(len({groups[index] for index in batch}) == 1 for batch in batches)
    assert sorted(index for batch in batches for index in batch) == list(range(5))


def test_epoch_selection_uses_registered_metric_and_tie_breaks() -> None:
    def record(epoch: int, f1: float, loss: float, entropy: float) -> dict:
        return {
            "epoch": epoch,
            "val": {
                "nonempty_rate": 1.0,
                "macro_dataset_task_token_f1": f1,
                "macro_dataset_task_loss": loss,
                "routing": {"normalized_entropy": entropy},
            },
        }

    history = [record(0, 0.4, 1.2, 0.9), record(1, 0.5, 1.3, 0.8), record(2, 0.5, 1.1, 0.7)]

    assert choose_epoch(history)["epoch"] == 2
