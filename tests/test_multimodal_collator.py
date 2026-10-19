import pytest
import torch

from agrimoe.data import MultimodalCollator, UnifiedAgriSample


def test_padding_mode_preserves_missing_modalities_and_metadata() -> None:
    samples = [
        UnifiedAgriSample(
            sample_id="paired",
            rgb=torch.ones(3, 8, 8),
            msi=torch.ones(4, 4, 4),
            wavelengths={"msi": torch.tensor([450.0, 550.0, 650.0, 850.0])},
            sensor_id="sensor-a",
            scale_id="field",
            pair_id="pair-1",
        ),
        UnifiedAgriSample(
            sample_id="hsi-only",
            hsi=torch.ones(7, 2, 2),
            wavelengths={"hsi": torch.linspace(400.0, 700.0, 7)},
            sensor_id="sensor-b",
        ),
    ]
    batch = MultimodalCollator(variable_bands="pad")(samples)

    assert batch.modality_mask.tolist() == [[True, True, False], [False, False, True]]
    assert batch.modalities["rgb"].shape == (2, 3, 8, 8)
    assert batch.modalities["msi"].shape == (2, 4, 4, 4)
    assert batch.modalities["hsi"].shape == (2, 7, 2, 2)
    assert batch.band_padding_masks["msi"].tolist() == [
        [False, False, False, False],
        [True, True, True, True],
    ]
    assert batch.wavelength_masks["msi"].tolist() == [
        [False, False, False, False],
        [True, True, True, True],
    ]
    assert batch.present(0, "rgb")
    assert not batch.present(1, "rgb")
    assert batch.sensor_ids == ("sensor-a", "sensor-b")
    assert batch.scale_ids == ("field", None)
    assert batch.pair_ids == ("pair-1", None)


def test_padding_mode_handles_variable_band_counts_without_semantic_stacking() -> None:
    samples = [
        UnifiedAgriSample(
            sample_id="msi-4",
            msi=torch.full((4, 3, 3), 1.0),
            wavelengths={"msi": torch.tensor([450.0, 550.0, 650.0, 850.0])},
        ),
        UnifiedAgriSample(
            sample_id="msi-6",
            msi=torch.full((6, 3, 3), 2.0),
            wavelengths={"msi": torch.linspace(450.0, 950.0, 6)},
        ),
    ]
    batch = MultimodalCollator(variable_bands="pad")(samples)

    assert batch.modalities["msi"].shape == (2, 6, 3, 3)
    assert batch.band_padding_masks["msi"].tolist() == [
        [False, False, False, False, True, True],
        [False, False, False, False, False, False],
    ]
    assert torch.count_nonzero(batch.modalities["msi"][0, 4:]) == 0
    assert torch.isnan(batch.wavelengths["msi"][0, 4:]).all()


def test_list_mode_retains_original_tensors_and_missing_entries() -> None:
    first = torch.randn(4, 3, 3)
    second = torch.randn(9, 5, 5)
    batch = MultimodalCollator(variable_bands="list")(
        [
            UnifiedAgriSample(sample_id="first", msi=first),
            UnifiedAgriSample(sample_id="missing", rgb=torch.randn(3, 8, 8)),
            UnifiedAgriSample(sample_id="second", msi=second),
        ]
    )

    listed = batch.modalities["msi"]
    assert listed[0] is first
    assert listed[1] is None
    assert listed[2] is second
    assert batch.band_padding_masks["msi"] is None
    assert batch.modality_mask.tolist() == [
        [False, True, False],
        [True, False, False],
        [False, True, False],
    ]


def test_pad_mode_rejects_different_spatial_shapes() -> None:
    samples = [
        UnifiedAgriSample(sample_id="small", hsi=torch.randn(16, 4, 4)),
        UnifiedAgriSample(sample_id="large", hsi=torch.randn(16, 8, 8)),
    ]
    with pytest.raises(ValueError, match="use variable_bands='list'"):
        MultimodalCollator(variable_bands="pad")(samples)


def test_sample_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="at least one"):
        UnifiedAgriSample(sample_id="empty")
    with pytest.raises(ValueError, match="wavelengths must have shape"):
        UnifiedAgriSample(
            sample_id="bad-wavelengths",
            hsi=torch.randn(8, 4, 4),
            wavelengths={"hsi": torch.randn(7)},
        )
