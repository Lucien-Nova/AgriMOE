"""Balanced grouping utilities for heterogeneous Stage 1 datasets."""

from __future__ import annotations

from collections.abc import Sequence

from torch.utils.data import Dataset

from .multimodal import MultimodalBatch, MultimodalCollator, UnifiedAgriSample


class BalancedMultimodalGroupDataset(Dataset):
    """Return one sample from each source so every distributed item is modality-balanced."""

    def __init__(self, datasets: Sequence[Dataset]) -> None:
        if len(datasets) < 2:
            raise ValueError("at least two source datasets are required")
        if any(len(dataset) == 0 for dataset in datasets):
            raise ValueError("source datasets must be non-empty")
        self.datasets = tuple(datasets)
        self.group_count = max(len(dataset) for dataset in self.datasets)

    def __len__(self) -> int:
        return self.group_count

    def __getitem__(self, index: int) -> tuple[UnifiedAgriSample, ...]:
        # Modulo sampling balances short sources without inventing cross-source pair IDs.
        return tuple(dataset[index % len(dataset)] for dataset in self.datasets)


class GroupedMultimodalCollator:
    """Flatten balanced sample groups, then apply the standard multimodal collator."""

    def __init__(self, variable_bands: str = "pad") -> None:
        self.collator = MultimodalCollator(variable_bands=variable_bands)

    def __call__(
        self, groups: list[tuple[UnifiedAgriSample, ...]]
    ) -> MultimodalBatch:
        # DataLoader batch size counts groups; the resulting tensor batch is groups × sources.
        samples = [sample for group in groups for sample in group]
        return self.collator(samples)
