"""Pre-registered hierarchical sampling for formal Stage-4 training."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence

from torch.utils.data import Sampler

FAMILY_RATIOS = {
    "classification": 0.25,
    "description": 0.20,
    "growth_remote": 0.20,
    "disease": 0.25,
    "spatial_reasoning": 0.10,
}
TASK_FAMILIES = {
    0: "description",
    1: "classification",
    2: "disease",
    3: "disease",
    4: "description",
    5: "disease",
    6: "growth_remote",
    7: "growth_remote",
    8: "spatial_reasoning",
    9: "spatial_reasoning",
    10: "classification",
    11: "growth_remote",
    12: "growth_remote",
}


class HierarchicalStage4Sampler(Sampler[int]):
    """Sample family, dataset, modality, then record with frozen target ratios."""

    def __init__(
        self,
        metadata: Sequence[dict[str, object]],
        epoch_size: int,
        seed: int,
    ) -> None:
        if epoch_size <= 0:
            raise ValueError("Stage-4 epoch_size must be positive")
        self.metadata = tuple(metadata)
        self.epoch_size = epoch_size
        self.seed = seed
        self.epoch = 0
        self.last_observed: dict[str, int] = {}
        buckets: dict[str, dict[str, dict[tuple[int, ...], list[int]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )
        for index, item in enumerate(self.metadata):
            task_id = int(item["task_id"])
            family = TASK_FAMILIES[task_id]
            dataset = str(item["dataset"])
            modality = tuple(int(value) for value in item["modality_ids"])
            buckets[family][dataset][modality].append(index)
        missing = set(FAMILY_RATIOS).difference(buckets)
        if missing:
            raise ValueError(f"Stage-4 sampler has empty task families: {sorted(missing)}")
        self.buckets = buckets

    def __len__(self) -> int:
        return self.epoch_size

    def __iter__(self) -> Iterator[int]:
        generator = random.Random(self.seed + self.epoch)
        self.epoch += 1
        counts = {
            family: int(self.epoch_size * ratio)
            for family, ratio in FAMILY_RATIOS.items()
        }
        remainder = self.epoch_size - sum(counts.values())
        for family in tuple(FAMILY_RATIOS)[:remainder]:
            counts[family] += 1
        schedule = [family for family, count in counts.items() for _ in range(count)]
        generator.shuffle(schedule)
        observed: Counter[str] = Counter()
        for family in schedule:
            datasets = sorted(self.buckets[family])
            dataset = datasets[generator.randrange(len(datasets))]
            modalities = sorted(self.buckets[family][dataset])
            modality = modalities[generator.randrange(len(modalities))]
            records = self.buckets[family][dataset][modality]
            observed[family] += 1
            yield records[generator.randrange(len(records))]
        self.last_observed = dict(observed)


class HomogeneousEvaluationBatchSampler(Sampler[list[int]]):
    """Keep development batches inside one dataset-task bucket for exact loss ties."""

    def __init__(self, groups: Sequence[tuple[str, int]], batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("evaluation batch_size must be positive")
        self.batches = []
        buckets: dict[tuple[str, int], list[int]] = defaultdict(list)
        for index, group in enumerate(groups):
            buckets[group].append(index)
        for group in sorted(buckets):
            indices = buckets[group]
            self.batches.extend(
                indices[start : start + batch_size]
                for start in range(0, len(indices), batch_size)
            )

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self) -> Iterator[list[int]]:
        yield from self.batches
