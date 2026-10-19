import torch

from agrimoe.models.backbones import DOFABackboneAdapter
from agrimoe.models.encoders import WavelengthAwareBandTokenizer
from agrimoe.models.pretraining import SharedTransformerReconstructionDecoder


def test_dofa_wavelength_normalization_accepts_nm_and_um() -> None:
    wavelengths = torch.tensor([450.0, 0.55, 860.0])
    normalized = DOFABackboneAdapter.normalize_wavelengths(wavelengths)
    torch.testing.assert_close(normalized, torch.tensor([0.45, 0.55, 0.86]))


def test_band_tokenizer_masks_padding_and_preserves_gradients() -> None:
    tokenizer = WavelengthAwareBandTokenizer(output_dim=32, wavelength_frequencies=4)
    images = torch.randn(2, 5, 8, 8, requires_grad=True)
    wavelengths = torch.tensor(
        [[450.0, 550.0, 650.0, 750.0, 850.0], [450.0, 550.0, 650.0, 0.0, 0.0]]
    )
    padding_mask = torch.tensor(
        [[False, False, False, False, False], [False, False, False, True, True]]
    )
    output = tokenizer(images, wavelengths, padding_mask)
    assert output["band_tokens"].shape == (2, 5, 32)
    assert output["band_mask"].tolist() == [
        [True, True, True, True, True],
        [True, True, True, False, False],
    ]
    assert torch.count_nonzero(output["band_tokens"][1, 3:]) == 0
    output["band_tokens"].square().mean().backward()
    assert images.grad is not None
    assert torch.count_nonzero(images.grad[1, 3:]) == 0


def test_shared_transformer_decoder_reconstructs_each_modality() -> None:
    decoder = SharedTransformerReconstructionDecoder(
        spatial_dim=48,
        band_dim=24,
        output_channels={"rgb": 3, "msi": 6, "hsi": 12},
        patch_size=4,
        decoder_dim=32,
        num_layers=2,
        num_heads=4,
    )
    spatial_tokens = torch.randn(2, 4, 48, requires_grad=True)
    spatial_mask = torch.ones(2, 4, dtype=torch.bool)
    band_tokens = torch.randn(2, 6, 24, requires_grad=True)
    band_mask = torch.tensor(
        [[True, True, True, True, True, True], [True, True, True, True, False, False]]
    )
    reconstruction = decoder(
        spatial_tokens,
        spatial_mask,
        (2, 2),
        "msi",
        band_tokens=band_tokens,
        band_mask=band_mask,
    )
    assert reconstruction.shape == (2, 6, 8, 8)
    reconstruction.mean().backward()
    assert spatial_tokens.grad is not None
    assert band_tokens.grad is not None


def test_shared_transformer_decoder_supports_rgb_without_band_tokens() -> None:
    decoder = SharedTransformerReconstructionDecoder(
        spatial_dim=16,
        band_dim=8,
        output_channels={"rgb": 3, "msi": 4, "hsi": 5},
        patch_size=2,
        decoder_dim=16,
        num_layers=1,
        num_heads=4,
    )
    output = decoder(
        torch.randn(1, 9, 16),
        torch.ones(1, 9, dtype=torch.bool),
        (3, 3),
        "rgb",
    )
    assert output.shape == (1, 3, 6, 6)
