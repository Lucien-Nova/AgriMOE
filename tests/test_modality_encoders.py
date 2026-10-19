import torch
from torch import nn

from agrimoe.models.encoders import HSIEncoder, MSIEncoder, RGBEncoder


class DummyGFMAdapter(nn.Module):
    feature_dim = 16

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Conv2d(3, self.feature_dim, kernel_size=4, stride=4)

    def forward(
        self,
        images: torch.Tensor,
        *,
        return_pooled: bool = True,
        return_hidden_states: bool = False,
    ) -> dict[str, torch.Tensor]:
        del return_pooled, return_hidden_states
        tokens = self.projection(images).flatten(2).transpose(1, 2)
        return {"tokens": tokens}


def assert_common_output(
    output: dict[str, torch.Tensor], batch_size: int, token_count: int, feature_dim: int
) -> None:
    assert output["tokens"].shape == (batch_size, token_count, feature_dim)
    assert output["pooled"].shape == (batch_size, feature_dim)
    assert output["token_mask"].shape == (batch_size, token_count)
    assert output["token_mask"].dtype == torch.bool
    assert output["token_mask"].all()
    assert output["modality_id"].shape == (batch_size,)


def test_rgb_encoder_uses_backbone_and_propagates_gradients() -> None:
    encoder = RGBEncoder(DummyGFMAdapter(), output_dim=32)
    output = encoder(torch.randn(2, 3, 16, 16))
    assert_common_output(output, batch_size=2, token_count=16, feature_dim=32)
    assert output["modality_id"].tolist() == [0, 0]
    output["pooled"].sum().backward()
    assert encoder.token_projection.weight.grad is not None
    assert encoder.backbone.projection.weight.grad is not None


def test_msi_encoder_supports_fewer_and_padded_bands() -> None:
    encoder = MSIEncoder(in_channels=8, output_dim=24, patch_size=4)
    images = torch.randn(2, 6, 16, 16, requires_grad=True)
    band_padding_mask = torch.tensor(
        [[False, False, False, False, True, True], [False] * 6]
    )
    output = encoder(images, band_padding_mask)
    assert_common_output(output, batch_size=2, token_count=16, feature_dim=24)
    assert output["modality_id"].tolist() == [1, 1]
    output["pooled"].square().mean().backward()
    assert images.grad is not None
    assert torch.count_nonzero(images.grad[0, 4:]) == 0
    assert encoder.patch_embedding.weight.grad is not None


def test_hsi_encoder_separates_spectral_and_spatial_gradients() -> None:
    encoder = HSIEncoder(in_channels=12, spectral_dim=10, output_dim=20, patch_size=4)
    images = torch.randn(2, 12, 16, 16, requires_grad=True)
    output = encoder(images)
    assert_common_output(output, batch_size=2, token_count=16, feature_dim=20)
    assert output["modality_id"].tolist() == [2, 2]
    output["tokens"].square().mean().backward()
    assert encoder.spectral_projection.weight.grad is not None
    assert encoder.spatial_patch_embedding.weight.grad is not None
    assert images.grad is not None


def test_pooled_feature_is_mean_of_tokens() -> None:
    encoder = MSIEncoder(in_channels=4, output_dim=8, patch_size=2)
    output = encoder(torch.randn(1, 4, 8, 8))
    torch.testing.assert_close(output["pooled"], output["tokens"].mean(dim=1))

