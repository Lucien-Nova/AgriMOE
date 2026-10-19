"""Frozen-encoder Common Decoder probe for fair Track A reconstruction comparisons."""

from __future__ import annotations

import hashlib

import torch
from torch import nn
from torch.nn import functional

from agrimoe.models.backbones.track_a import TrackAEncoderAdapter

from .decoders import SharedTransformerReconstructionDecoder


class TrackACommonDecoderProbe(nn.Module):
    """Attach the same two-layer Transformer decoder to one frozen spatial encoder.

    Encoders expose different native token grids. Tokens are bilinearly resampled to the fixed
    14x14 comparison grid before decoding, preventing a model from receiving a larger output head
    solely because its native patch stride is smaller.
    """

    def __init__(
        self,
        encoder: TrackAEncoderAdapter,
        output_channels: dict[str, int],
        *,
        image_size: int = 224,
        common_grid_size: tuple[int, int] = (14, 14),
        decoder_dim: int = 256,
        decoder_layers: int = 2,
    ) -> None:
        super().__init__()
        if set(output_channels) != {"rgb", "msi", "hsi"}:
            raise ValueError("output_channels must define rgb, msi, and hsi")
        grid_height, grid_width = common_grid_size
        if grid_height != grid_width or image_size % grid_height:
            raise ValueError("common grid must be square and evenly divide image_size")
        self.encoder = encoder
        self.encoder.assert_frozen()
        self.image_size = image_size
        self.common_grid_size = common_grid_size
        self.decoder = SharedTransformerReconstructionDecoder(
            spatial_dim=encoder.feature_dim,
            band_dim=decoder_dim,
            output_channels=output_channels,
            patch_size=image_size // grid_height,
            decoder_dim=decoder_dim,
            num_layers=decoder_layers,
        )

    def train(self, mode: bool = True) -> TrackACommonDecoderProbe:
        super().train(mode)
        # Frozen third-party encoders must keep dropout/drop-path disabled during probe training.
        self.encoder.eval()
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        self.encoder.assert_frozen()
        return [parameter for parameter in self.decoder.parameters() if parameter.requires_grad]

    def initialize_decoder(self, seed: int) -> None:
        """Initialize matching decoder tensors identically across encoder adapters.

        A normal global seed is insufficient because model-specific input projections consume
        different numbers of random values. Parameter-name seeds isolate every tensor so all
        common-shape decoder parameters start identically for a given formal seed.
        """

        with torch.no_grad():
            for name, parameter in self.decoder.named_parameters():
                digest = hashlib.sha256(f"{seed}:common-decoder:{name}".encode()).digest()
                parameter_seed = int.from_bytes(digest[:8], "big") % (2**63 - 1)
                generator = torch.Generator(device=parameter.device).manual_seed(parameter_seed)
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter, generator=generator)
                elif name.endswith("weight") and "norm" in name:
                    nn.init.ones_(parameter)
                else:
                    nn.init.zeros_(parameter)

    def _resample_tokens(
        self,
        tokens: torch.Tensor,
        spatial_shape: tuple[int, int],
    ) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.shape[1] != spatial_shape[0] * spatial_shape[1]:
            raise ValueError("encoder tokens do not match their registered spatial shape")
        feature_map = tokens.transpose(1, 2).reshape(
            tokens.shape[0], tokens.shape[2], *spatial_shape
        )
        feature_map = functional.interpolate(
            feature_map,
            size=self.common_grid_size,
            mode="bilinear",
            align_corners=False,
        )
        return feature_map.flatten(2).transpose(1, 2)

    def forward(
        self,
        images: torch.Tensor,
        reconstruction_mask: torch.Tensor,
        *,
        modality: str,
        wavelengths: torch.Tensor | None = None,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if modality not in self.encoder.supported_modalities:
            raise ValueError(f"{self.encoder.model_id} does not support {modality}")
        if images.ndim != 4 or not images.is_floating_point():
            raise ValueError("images must be floating point with shape [B, C, H, W]")
        target = functional.interpolate(
            images,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        if reconstruction_mask.dtype != torch.bool:
            raise TypeError("reconstruction_mask must use torch.bool")
        if reconstruction_mask.ndim == 3:
            reconstruction_mask = reconstruction_mask.unsqueeze(1)
        try:
            reconstruction_mask = torch.broadcast_to(reconstruction_mask, target.shape)
        except RuntimeError as error:
            raise ValueError("reconstruction_mask cannot broadcast to resized target") from error
        masked_input = target.masked_fill(reconstruction_mask, 0.0)
        with torch.no_grad():
            encoded = self.encoder(
                masked_input,
                modality=modality,
                wavelengths=wavelengths,
                band_padding_mask=band_padding_mask,
            )
        spatial_shape = encoded["spatial_shape"]
        if not isinstance(spatial_shape, tuple):
            raise TypeError("encoder spatial_shape must be a tuple")
        tokens = self._resample_tokens(encoded["tokens"], spatial_shape)
        token_mask = torch.ones(
            tokens.shape[:2],
            dtype=torch.bool,
            device=tokens.device,
        )
        prediction = self.decoder(
            tokens,
            token_mask,
            self.common_grid_size,
            modality,
        )
        return {
            "prediction": prediction,
            "target": target,
            "mask": reconstruction_mask,
            "pooled": encoded["pooled"],
        }
