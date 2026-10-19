from __future__ import annotations

import torch
from torch import nn

from agrimoe.models.backbones import TrackAEncoderAdapter
from agrimoe.models.pretraining import TrackACommonDecoderProbe


class DummyTrackAEncoder(TrackAEncoderAdapter):
    model_id = "fixture_encoder"
    feature_dim = 16
    supported_modalities = frozenset({"rgb"})

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Conv2d(3, self.feature_dim, kernel_size=4, stride=4)
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(
        self,
        images: torch.Tensor,
        *,
        modality: str,
        wavelengths: torch.Tensor | None = None,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | tuple[int, int]]:
        del wavelengths, band_padding_mask
        if modality != "rgb":
            raise ValueError("fixture supports only RGB")
        feature_map = self.projection(images)
        tokens = feature_map.flatten(2).transpose(1, 2)
        return {
            "tokens": tokens,
            "pooled": tokens.mean(dim=1),
            "token_mask": torch.ones(tokens.shape[:2], dtype=torch.bool),
            "spatial_shape": tuple(feature_map.shape[-2:]),
        }


def test_common_decoder_keeps_encoder_frozen_and_resamples_tokens() -> None:
    encoder = DummyTrackAEncoder()
    probe = TrackACommonDecoderProbe(
        encoder,
        {"rgb": 3, "msi": 12, "hsi": 16},
        image_size=32,
        common_grid_size=(4, 4),
        decoder_dim=32,
        decoder_layers=2,
    )
    images = torch.rand(2, 3, 32, 32)
    mask = torch.zeros(2, 1, 32, 32, dtype=torch.bool)
    mask[:, :, :16] = True

    output = probe(images, mask, modality="rgb")
    loss = (output["prediction"] - output["target"]).square()[output["mask"]].mean()
    loss.backward()

    assert output["prediction"].shape == images.shape
    assert not any(parameter.grad is not None for parameter in encoder.parameters())
    assert all(parameter.requires_grad for parameter in probe.trainable_parameters())
