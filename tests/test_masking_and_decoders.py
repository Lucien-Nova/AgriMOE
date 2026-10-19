import pytest
import torch

from agrimoe.models.pretraining import (
    HSILightweightDecoder,
    ModalityDropoutMask,
    MSILightweightDecoder,
    RandomBandMaskGenerator,
    RGBLightweightDecoder,
    SpatialPatchMaskGenerator,
    SpectralSpanMaskGenerator,
    patch_mask_to_pixel_mask,
)


@pytest.mark.parametrize(("ratio", "expected"), [(0.0, 0), (0.5, 8), (1.0, 16)])
def test_spatial_patch_mask_zero_partial_and_full(ratio: float, expected: int) -> None:
    mask = SpatialPatchMaskGenerator(ratio)(
        batch_size=3,
        grid_size=(4, 4),
        generator=torch.Generator().manual_seed(2),
    )
    assert mask.shape == (3, 16)
    assert mask.sum(dim=1).tolist() == [expected] * 3


def test_patch_mask_maps_exactly_to_pixels() -> None:
    patch_mask = torch.tensor([[True, False, False, True]])
    pixel_mask = patch_mask_to_pixel_mask(patch_mask, grid_size=(2, 2), patch_size=2)
    assert pixel_mask.shape == (1, 4, 4)
    assert pixel_mask.sum().item() == 8
    assert pixel_mask[0, :2, :2].all()
    assert pixel_mask[0, 2:, 2:].all()


def test_random_band_mask_has_exact_count() -> None:
    mask = RandomBandMaskGenerator(0.25)(
        batch_size=2,
        num_bands=12,
        generator=torch.Generator().manual_seed(3),
    )
    assert mask.sum(dim=1).tolist() == [3, 3]


@pytest.mark.parametrize(("ratio", "expected"), [(0.0, 0), (1.0, 10)])
def test_spectral_span_zero_and_full_masks(ratio: float, expected: int) -> None:
    mask = SpectralSpanMaskGenerator(ratio, span_length=4)(batch_size=2, num_bands=10)
    assert mask.sum(dim=1).tolist() == [expected, expected]


def test_spectral_span_handles_last_band_boundary() -> None:
    mask = SpectralSpanMaskGenerator(0.3, span_length=8)(
        batch_size=4,
        num_bands=10,
        generator=torch.Generator().manual_seed(8),
    )
    assert mask.shape == (4, 10)
    assert mask.sum(dim=1).tolist() == [3, 3, 3, 3]


def test_modality_dropout_never_drops_missing_or_every_present_modality() -> None:
    present = torch.tensor([[True, True, True], [True, False, False], [False, True, True]])
    dropped = ModalityDropoutMask(1.0)(
        present,
        generator=torch.Generator().manual_seed(4),
    )
    assert not (dropped & ~present).any()
    assert ((present & ~dropped).sum(dim=1) >= 1).all()
    assert not dropped[1, 0]


@pytest.mark.parametrize(
    ("decoder", "channels"),
    [
        (RGBLightweightDecoder(token_dim=16, patch_size=4), 3),
        (MSILightweightDecoder(token_dim=16, output_channels=8, patch_size=4), 8),
        (HSILightweightDecoder(token_dim=16, output_channels=32, patch_size=4), 32),
    ],
)
def test_lightweight_decoders_preserve_float_values_and_gradients(
    decoder: torch.nn.Module, channels: int
) -> None:
    tokens = torch.randn(2, 6, 16, requires_grad=True)
    reconstructed = decoder(tokens, spatial_shape=(2, 3))
    assert reconstructed.shape == (2, channels, 8, 12)
    assert reconstructed.is_floating_point()
    reconstructed.square().mean().backward()
    assert tokens.grad is not None
