import torch
from torch.utils.data import Dataset

from agrimoe.data import (
    BalancedMultimodalGroupDataset,
    GroupedMultimodalCollator,
    UnifiedAgriSample,
)


class SampleDataset(Dataset):
    def __init__(self, modality: str, size: int) -> None:
        self.samples = []
        for index in range(size):
            tensor = torch.full((3, 4, 4), float(index))
            arguments = {modality: tensor}
            self.samples.append(
                UnifiedAgriSample(
                    sample_id=f"{modality}-{index}",
                    pair_id=f"pair-{index}" if modality == "rgb" else None,
                    **arguments,
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> UnifiedAgriSample:
        return self.samples[index]


def test_balanced_group_dataset_cycles_short_sources() -> None:
    rgb = SampleDataset("rgb", 3)
    hsi = SampleDataset("hsi", 2)
    grouped = BalancedMultimodalGroupDataset((rgb, hsi))

    assert len(grouped) == 3
    assert [sample.sample_id for sample in grouped[2]] == ["rgb-2", "hsi-0"]


def test_grouped_collator_preserves_source_identity_and_missing_modalities() -> None:
    rgb = SampleDataset("rgb", 2)
    hsi = SampleDataset("hsi", 2)
    grouped = BalancedMultimodalGroupDataset((rgb, hsi))
    batch = GroupedMultimodalCollator(variable_bands="pad")([grouped[0], grouped[1]])

    # Two groups × two sources become four independent samples, not false RGB-HSI pairs.
    assert batch.modality_mask.tolist() == [
        [True, False, False],
        [False, False, True],
        [True, False, False],
        [False, False, True],
    ]
    assert batch.sample_ids == ("rgb-0", "hsi-0", "rgb-1", "hsi-1")
    assert batch.pair_ids == ("pair-0", None, "pair-1", None)
