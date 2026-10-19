from __future__ import annotations

import torch

from agrimoe.models.backbones.external_track_a import (
    SATMAE_10_WAVELENGTHS_NM,
    SENTINEL2_12_WAVELENGTHS_NM,
    _rgb_to_satmae_channels,
    _select_wavelength_channels,
    _sentinel_reflectance_to_unit,
    _spectral_resample,
)


def test_satmae_physical_band_selection_ignores_input_order() -> None:
    wavelengths = torch.tensor([SENTINEL2_12_WAVELENGTHS_NM])
    images = wavelengths[:, :, None, None].expand(-1, -1, 2, 2).clone()
    permutation = torch.tensor([5, 1, 11, 3, 8, 0, 10, 2, 4, 6, 9, 7])

    selected = _select_wavelength_channels(
        images[:, permutation],
        wavelengths[:, permutation],
        None,
        SATMAE_10_WAVELENGTHS_NM,
    )

    assert torch.equal(selected[:, :, 0, 0], torch.tensor([SATMAE_10_WAVELENGTHS_NM]))


def test_satmae_rgb_mapping_uses_b04_b03_b02_slots_without_copying() -> None:
    rgb = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)

    converted = _rgb_to_satmae_channels(rgb)

    assert converted[:, :3, 0, 0].tolist() == [[3.0, 2.0, 1.0]]
    assert torch.count_nonzero(converted[:, 3:]) == 0


def test_sentinel_normalization_matches_official_clipped_interval() -> None:
    mean = (1000.0,)
    standard_deviation = (100.0,)
    inputs = torch.tensor([0.08, 0.10, 0.12]).reshape(3, 1, 1, 1)

    normalized = _sentinel_reflectance_to_unit(inputs, mean, standard_deviation)

    assert torch.allclose(normalized.flatten(), torch.tensor([0.0, 0.5, 1.0]))


def test_hypersigma_resampling_preserves_linear_spectra() -> None:
    wavelengths = torch.tensor([[400.0, 500.0, 700.0]])
    images = wavelengths[:, :, None, None] / 1000.0

    resampled = _spectral_resample(images, 4, wavelengths, None)

    assert torch.allclose(
        resampled[:, :, 0, 0],
        torch.tensor([[0.4, 0.5, 0.6, 0.7]]),
        atol=1e-6,
    )
