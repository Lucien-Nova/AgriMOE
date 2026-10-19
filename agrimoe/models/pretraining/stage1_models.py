"""Minimal Stage 1 reconstruction models used by trainer validation."""

from __future__ import annotations

import torch
from torch import nn

from agrimoe.data import MultimodalBatch
from agrimoe.losses import (
    CrossModalInfoNCELoss,
    MaskedReconstructionLoss,
    SpectralAngleLoss,
    Stage1LossComposer,
)
from agrimoe.models.backbones import GFMBackboneAdapter
from agrimoe.models.encoders import HSIEncoder, MSIEncoder, RGBEncoder

from .decoders import HSILightweightDecoder, MSILightweightDecoder, RGBLightweightDecoder
from .masking import (
    RandomBandMaskGenerator,
    SpatialPatchMaskGenerator,
    SpectralSpanMaskGenerator,
    patch_mask_to_pixel_mask,
)


class SyntheticMultimodalReconstructionModel(nn.Module):
    """Small three-modality model for end-to-end Stage 1 smoke tests."""

    def __init__(self, mask_ratio: float = 0.5) -> None:
        super().__init__()
        token_dim = 32
        self.rgb_encoder = MSIEncoder(3, token_dim, patch_size=4)
        self.msi_encoder = MSIEncoder(6, token_dim, patch_size=4)
        self.hsi_encoder = HSIEncoder(12, token_dim, spectral_dim=16, patch_size=4)
        self.rgb_decoder = RGBLightweightDecoder(token_dim, patch_size=4)
        self.msi_decoder = MSILightweightDecoder(token_dim, 6, patch_size=4)
        self.hsi_decoder = HSILightweightDecoder(token_dim, 12, patch_size=4)
        self.mask_generator = SpatialPatchMaskGenerator(mask_ratio)
        self.reconstruction_loss = MaskedReconstructionLoss("mse")
        self.spectral_angle_loss = SpectralAngleLoss()
        self.contrastive_loss = CrossModalInfoNCELoss(temperature=0.2)
        self.loss_composer = Stage1LossComposer(
            {
                "rgb_reconstruction": 1.0,
                "msi_reconstruction": 1.0,
                "hsi_reconstruction": 1.0,
                "spectral_angle": 0.1,
                "contrastive": 0.1,
            }
        )

    def _reconstruct(
        self,
        images: torch.Tensor,
        encoder: nn.Module,
        decoder: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, _, height, width = images.shape
        grid_size = (height // 4, width // 4)
        patch_mask = self.mask_generator(batch_size, grid_size, device=images.device)
        pixel_mask = patch_mask_to_pixel_mask(patch_mask, grid_size, 4)
        masked_images = images.masked_fill(pixel_mask[:, None], 0.0)
        encoded = encoder(masked_images)
        reconstruction = decoder(encoded["tokens"], grid_size)
        loss = self.reconstruction_loss(reconstruction, images, pixel_mask)
        return reconstruction, encoded["pooled"], loss, pixel_mask

    def forward(self, batch: MultimodalBatch) -> dict[str, object]:
        present = batch.modality_mask
        outputs = {}
        spatial_masks = {}
        pooled = {}
        losses = {}
        for index, (name, encoder, decoder) in enumerate(
            (
                ("rgb", self.rgb_encoder, self.rgb_decoder),
                ("msi", self.msi_encoder, self.msi_decoder),
                ("hsi", self.hsi_encoder, self.hsi_decoder),
            )
        ):
            selected = present[:, index]
            images = batch.modalities[name]
            if selected.any() and isinstance(images, torch.Tensor):
                (
                    reconstruction,
                    pooled[name],
                    losses[f"{name}_reconstruction"],
                    spatial_masks[name],
                ) = self._reconstruct(images[selected], encoder, decoder)
                outputs[name] = reconstruction
            else:
                zero = next(self.parameters()).sum() * 0.0
                losses[f"{name}_reconstruction"] = zero

        if "hsi" in outputs:
            hsi_selected = present[:, 2]
            losses["spectral_angle"] = self.spectral_angle_loss(
                outputs["hsi"],
                batch.modalities["hsi"][hsi_selected],
                spatial_masks["hsi"],
            )
        else:
            losses["spectral_angle"] = next(self.parameters()).sum() * 0.0

        paired = present[:, 0] & present[:, 1]
        paired_indices = paired.nonzero(as_tuple=False).flatten().tolist()
        paired_ids = [batch.pair_ids[index] for index in paired_indices]
        if paired_indices:
            rgb_positions = present[:, 0].nonzero(as_tuple=False).flatten().tolist()
            msi_positions = present[:, 1].nonzero(as_tuple=False).flatten().tolist()
            rgb_lookup = {
                sample_index: position for position, sample_index in enumerate(rgb_positions)
            }
            msi_lookup = {
                sample_index: position for position, sample_index in enumerate(msi_positions)
            }
            rgb_features = pooled["rgb"][[rgb_lookup[index] for index in paired_indices]]
            msi_features = pooled["msi"][[msi_lookup[index] for index in paired_indices]]
            losses["contrastive"] = self.contrastive_loss(
                rgb_features, msi_features, paired_ids, paired_ids
            )
        else:
            losses["contrastive"] = next(self.parameters()).sum() * 0.0
        composed = self.loss_composer(losses)
        valid_pairs = sum(pair_id is not None for pair_id in paired_ids)
        return {
            "losses": composed,
            "modality_counts": present.sum(dim=0),
            "valid_pair_count": valid_pairs,
        }


class GFMRGBReconstructionModel(nn.Module):
    """Frozen GFM backbone with a trainable RGB reconstruction decoder."""

    def __init__(
        self,
        checkpoint_path: str,
        gfm_source_root: str,
        mask_ratio: float = 0.6,
    ) -> None:
        super().__init__()
        self.backbone = GFMBackboneAdapter(
            checkpoint_path,
            gfm_source_root=gfm_source_root,
            frozen=True,
        )
        self.decoder = RGBLightweightDecoder(self.backbone.feature_dim, patch_size=32)
        self.mask_generator = SpatialPatchMaskGenerator(mask_ratio)
        self.reconstruction_loss = MaskedReconstructionLoss("mse")

    def train(self, mode: bool = True) -> GFMRGBReconstructionModel:
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, batch: MultimodalBatch) -> dict[str, object]:
        selected = batch.modality_mask[:, 0]
        images = batch.modalities["rgb"]
        if not selected.any() or not isinstance(images, torch.Tensor):
            raise ValueError("GFM RGB reconstruction requires RGB samples")
        images = images[selected]
        grid_size = self.backbone.spatial_shape
        patch_mask = self.mask_generator(len(images), grid_size, device=images.device)
        pixel_mask = patch_mask_to_pixel_mask(patch_mask, grid_size, patch_size=32)
        masked_images = images.masked_fill(pixel_mask[:, None], 0.0)
        tokens = self.backbone(masked_images, return_pooled=False)["tokens"]
        reconstruction = self.decoder(tokens, grid_size)
        reconstruction_loss = self.reconstruction_loss(reconstruction, images, pixel_mask)
        return {
            "losses": {
                "rgb_reconstruction": reconstruction_loss,
                "total": reconstruction_loss,
            },
            "modality_counts": batch.modality_mask.sum(dim=0),
            "valid_pair_count": 0,
        }


class HSIReconstructionModel(nn.Module):
    """HSI baseline combining spatial masks, contiguous band masks, MSE, and SAM."""

    def __init__(
        self,
        in_channels: int,
        patch_size: int = 4,
        spatial_mask_ratio: float = 0.5,
        band_mask_ratio: float = 0.15,
        spectral_span_length: int = 12,
    ) -> None:
        super().__init__()
        token_dim = 64
        self.patch_size = patch_size
        self.encoder = HSIEncoder(
            in_channels,
            output_dim=token_dim,
            spectral_dim=64,
            patch_size=patch_size,
        )
        self.decoder = HSILightweightDecoder(token_dim, in_channels, patch_size)
        self.spatial_mask_generator = SpatialPatchMaskGenerator(spatial_mask_ratio)
        self.band_mask_generator = SpectralSpanMaskGenerator(
            band_mask_ratio, spectral_span_length
        )
        self.reconstruction_loss = MaskedReconstructionLoss("mse")
        self.spectral_angle_loss = SpectralAngleLoss()
        self.loss_composer = Stage1LossComposer(
            {"hsi_reconstruction": 1.0, "spectral_angle": 0.1}
        )

    def forward(self, batch: MultimodalBatch) -> dict[str, object]:
        selected = batch.modality_mask[:, 2]
        images = batch.modalities["hsi"]
        if not selected.any() or not isinstance(images, torch.Tensor):
            raise ValueError("HSI reconstruction requires HSI samples")
        images = images[selected]
        batch_size, bands, height, width = images.shape
        grid_size = (height // self.patch_size, width // self.patch_size)
        spatial_patch_mask = self.spatial_mask_generator(
            batch_size, grid_size, device=images.device
        )
        spatial_pixel_mask = patch_mask_to_pixel_mask(
            spatial_patch_mask, grid_size, self.patch_size
        )
        band_mask = self.band_mask_generator(batch_size, bands, device=images.device)
        # The union mask maps every optimization term back to the corrupted source values.
        reconstruction_mask = spatial_pixel_mask[:, None] | band_mask[:, :, None, None]
        masked_images = images.masked_fill(reconstruction_mask, 0.0)
        encoded = self.encoder(masked_images)
        reconstruction = self.decoder(encoded["tokens"], grid_size)
        reconstruction_loss = self.reconstruction_loss(
            reconstruction, images, reconstruction_mask
        )
        # A band span affects every pixel spectrum, so SAM is evaluated over the full image.
        sam_pixel_mask = spatial_pixel_mask | band_mask.any(dim=1)[:, None, None]
        spectral_angle = self.spectral_angle_loss(
            reconstruction, images, sam_pixel_mask
        )
        losses = self.loss_composer(
            {
                "hsi_reconstruction": reconstruction_loss,
                "spectral_angle": spectral_angle,
            }
        )
        return {
            "losses": losses,
            "modality_counts": batch.modality_mask.sum(dim=0),
            "valid_pair_count": 0,
        }


class MSIReconstructionModel(nn.Module):
    """MSI baseline with aligned spatial patches and independent band masking."""

    def __init__(
        self,
        in_channels: int,
        patch_size: int = 4,
        spatial_mask_ratio: float = 0.5,
        band_mask_ratio: float = 0.2,
    ) -> None:
        super().__init__()
        token_dim = 64
        self.patch_size = patch_size
        self.encoder = MSIEncoder(in_channels, token_dim, patch_size)
        self.decoder = MSILightweightDecoder(token_dim, in_channels, patch_size)
        self.spatial_mask_generator = SpatialPatchMaskGenerator(spatial_mask_ratio)
        self.band_mask_generator = RandomBandMaskGenerator(band_mask_ratio)
        self.reconstruction_loss = MaskedReconstructionLoss("mse")

    def forward(self, batch: MultimodalBatch) -> dict[str, object]:
        selected = batch.modality_mask[:, 1]
        images = batch.modalities["msi"]
        if not selected.any() or not isinstance(images, torch.Tensor):
            raise ValueError("MSI reconstruction requires MSI samples")
        images = images[selected]
        batch_size, bands, height, width = images.shape
        grid_size = (height // self.patch_size, width // self.patch_size)
        patch_mask = self.spatial_mask_generator(batch_size, grid_size, device=images.device)
        pixel_mask = patch_mask_to_pixel_mask(patch_mask, grid_size, self.patch_size)
        band_mask = self.band_mask_generator(batch_size, bands, device=images.device)
        reconstruction_mask = pixel_mask[:, None] | band_mask[:, :, None, None]
        masked_images = images.masked_fill(reconstruction_mask, 0.0)
        encoded = self.encoder(masked_images)
        reconstruction = self.decoder(encoded["tokens"], grid_size)
        reconstruction_loss = self.reconstruction_loss(
            reconstruction, images, reconstruction_mask
        )
        return {
            "losses": {
                "msi_reconstruction": reconstruction_loss,
                "total": reconstruction_loss,
            },
            "modality_counts": batch.modality_mask.sum(dim=0),
            "valid_pair_count": 0,
        }


class RGBMSIContrastiveModel(nn.Module):
    """Align paired Sentinel-2 true-color and MSI views with symmetric InfoNCE."""

    def __init__(
        self,
        in_channels: int,
        checkpoint_path: str,
        gfm_source_root: str,
        feature_dim: int = 128,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        backbone = GFMBackboneAdapter(
            checkpoint_path,
            gfm_source_root=gfm_source_root,
            frozen=True,
        )
        self.rgb_encoder = RGBEncoder(backbone, output_dim=feature_dim)
        self.msi_encoder = MSIEncoder(in_channels, output_dim=feature_dim, patch_size=4)
        self.contrastive_loss = CrossModalInfoNCELoss(temperature=temperature)

    def train(self, mode: bool = True) -> RGBMSIContrastiveModel:
        super().train(mode)
        # The pretrained GFM backbone stays deterministic while both projection paths learn.
        self.rgb_encoder.backbone.eval()
        return self

    def forward(self, batch: MultimodalBatch) -> dict[str, object]:
        paired = batch.modality_mask[:, 0] & batch.modality_mask[:, 1]
        pair_indices = paired.nonzero(as_tuple=False).flatten()
        if pair_indices.numel() == 0:
            raise ValueError("RGB-MSI contrastive training requires paired samples")
        rgb = batch.modalities["rgb"]
        msi = batch.modalities["msi"]
        if not isinstance(rgb, torch.Tensor) or not isinstance(msi, torch.Tensor):
            raise ValueError("paired RGB and MSI must be padded tensors")

        rgb = rgb[pair_indices]
        msi = msi[pair_indices]
        # GFM was pretrained on 256x256 ImageNet-normalized RGB inputs.
        rgb = torch.nn.functional.interpolate(
            rgb, size=(256, 256), mode="bilinear", align_corners=False
        )
        mean = rgb.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = rgb.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        normalized_rgb = (rgb - mean) / std

        rgb_features = self.rgb_encoder(normalized_rgb)["pooled"]
        msi_padding_mask = batch.band_padding_masks["msi"]
        if msi_padding_mask is not None:
            msi_padding_mask = msi_padding_mask[pair_indices]
        msi_features = self.msi_encoder(msi, msi_padding_mask)["pooled"]
        pair_ids = [batch.pair_ids[index] for index in pair_indices.tolist()]
        contrastive = self.contrastive_loss(
            rgb_features,
            msi_features,
            pair_ids,
            pair_ids,
        )
        return {
            "losses": {"contrastive": contrastive, "total": contrastive},
            "modality_counts": batch.modality_mask.sum(dim=0),
            "valid_pair_count": sum(pair_id is not None for pair_id in pair_ids),
        }


class UnifiedStage1Model(nn.Module):
    """Joint real-data Stage 1 model supporting missing RGB, MSI, and HSI inputs."""

    def __init__(
        self,
        msi_channels: int,
        hsi_channels: int,
        checkpoint_path: str,
        gfm_source_root: str,
        token_dim: int = 128,
        patch_size: int = 4,
        reconstruction_weight: float = 1.0,
        spectral_angle_weight: float = 0.2,
        contrastive_weight: float = 0.1,
    ) -> None:
        super().__init__()
        if min(reconstruction_weight, spectral_angle_weight, contrastive_weight) < 0:
            raise ValueError("loss weights must be non-negative")
        backbone = GFMBackboneAdapter(
            checkpoint_path,
            gfm_source_root=gfm_source_root,
            frozen=True,
        )
        self.rgb_encoder = RGBEncoder(backbone, output_dim=token_dim)
        self.msi_encoder = MSIEncoder(msi_channels, token_dim, patch_size)
        self.hsi_encoder = HSIEncoder(
            hsi_channels,
            token_dim,
            spectral_dim=64,
            patch_size=patch_size,
        )
        self.rgb_decoder = RGBLightweightDecoder(token_dim, patch_size=32)
        self.msi_decoder = MSILightweightDecoder(token_dim, msi_channels, patch_size)
        self.hsi_decoder = HSILightweightDecoder(token_dim, hsi_channels, patch_size)
        self.patch_size = patch_size
        self.spatial_mask = SpatialPatchMaskGenerator(0.5)
        self.msi_band_mask = RandomBandMaskGenerator(0.2)
        self.hsi_band_mask = SpectralSpanMaskGenerator(0.15, span_length=12)
        self.reconstruction_loss = MaskedReconstructionLoss("mse")
        self.spectral_angle_loss = SpectralAngleLoss()
        self.contrastive_loss = CrossModalInfoNCELoss(temperature=0.1)
        self.loss_composer = Stage1LossComposer(
            {
                "rgb_reconstruction": reconstruction_weight,
                "msi_reconstruction": reconstruction_weight,
                "hsi_reconstruction": reconstruction_weight,
                "spectral_angle": spectral_angle_weight,
                "contrastive": contrastive_weight,
            }
        )

    def train(self, mode: bool = True) -> UnifiedStage1Model:
        super().train(mode)
        # The GFM initialization remains frozen; its trainable projection still receives gradients.
        self.rgb_encoder.backbone.eval()
        return self

    @staticmethod
    def _normalize_rgb(rgb: torch.Tensor) -> torch.Tensor:
        mean = rgb.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = rgb.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        return (rgb - mean) / std

    def encode_rgb_msi(
        self,
        rgb: torch.Tensor,
        msi: torch.Tensor,
        msi_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode clean, co-registered views for retrieval without reconstruction masks."""

        rgb = torch.nn.functional.interpolate(
            rgb, size=(256, 256), mode="bilinear", align_corners=False
        )
        rgb_features = self.rgb_encoder(self._normalize_rgb(rgb))["pooled"]
        msi_features = self.msi_encoder(msi, msi_padding_mask)["pooled"]
        return rgb_features, msi_features

    def forward(self, batch: MultimodalBatch) -> dict[str, object]:
        present = batch.modality_mask
        zero = next(self.parameters()).sum() * 0.0
        component_losses = {
            "rgb_reconstruction": zero,
            "msi_reconstruction": zero,
            "hsi_reconstruction": zero,
            "spectral_angle": zero,
            "contrastive": zero,
        }
        pooled: dict[str, torch.Tensor] = {}
        contrast_pooled: dict[str, torch.Tensor] = {}

        rgb = batch.modalities["rgb"]
        if present[:, 0].any() and isinstance(rgb, torch.Tensor):
            rgb = rgb[present[:, 0]]
            # Raw Sentinel reflectance is resized before ImageNet normalization for GFM.
            rgb = torch.nn.functional.interpolate(
                rgb, size=(256, 256), mode="bilinear", align_corners=False
            )
            normalized_rgb = self._normalize_rgb(rgb)
            rgb_grid = self.rgb_encoder.backbone.spatial_shape
            rgb_patch_mask = self.spatial_mask(len(rgb), rgb_grid, device=rgb.device)
            rgb_pixel_mask = patch_mask_to_pixel_mask(rgb_patch_mask, rgb_grid, 32)
            masked_rgb = normalized_rgb.masked_fill(rgb_pixel_mask[:, None], 0.0)
            rgb_encoded = self.rgb_encoder(masked_rgb)
            pooled["rgb"] = rgb_encoded["pooled"]
            # Contrastive alignment uses the clean co-registered view; independent masks would
            # remove different ground regions from RGB and MSI and corrupt the positive pair.
            contrast_pooled["rgb"] = self.rgb_encoder(normalized_rgb)["pooled"]
            rgb_reconstruction = self.rgb_decoder(rgb_encoded["tokens"], rgb_grid)
            component_losses["rgb_reconstruction"] = self.reconstruction_loss(
                rgb_reconstruction,
                normalized_rgb,
                rgb_pixel_mask,
            )

        msi = batch.modalities["msi"]
        if present[:, 1].any() and isinstance(msi, torch.Tensor):
            msi_selected = present[:, 1]
            msi = msi[msi_selected]
            msi_grid = (
                msi.shape[-2] // self.patch_size,
                msi.shape[-1] // self.patch_size,
            )
            msi_patch_mask = self.spatial_mask(len(msi), msi_grid, device=msi.device)
            msi_pixel_mask = patch_mask_to_pixel_mask(
                msi_patch_mask, msi_grid, self.patch_size
            )
            msi_band_mask = self.msi_band_mask(
                len(msi), msi.shape[1], device=msi.device
            )
            # [B,C,H,W] is true wherever either its spatial patch or band was hidden.
            msi_mask = msi_pixel_mask[:, None] | msi_band_mask[:, :, None, None]
            msi_padding_mask = batch.band_padding_masks["msi"]
            if msi_padding_mask is not None:
                msi_padding_mask = msi_padding_mask[msi_selected]
            msi_encoded = self.msi_encoder(
                msi.masked_fill(msi_mask, 0.0),
                msi_padding_mask,
            )
            pooled["msi"] = msi_encoded["pooled"]
            contrast_pooled["msi"] = self.msi_encoder(msi, msi_padding_mask)["pooled"]
            msi_reconstruction = self.msi_decoder(msi_encoded["tokens"], msi_grid)
            component_losses["msi_reconstruction"] = self.reconstruction_loss(
                msi_reconstruction,
                msi,
                msi_mask,
            )

        hsi = batch.modalities["hsi"]
        if present[:, 2].any() and isinstance(hsi, torch.Tensor):
            hsi_selected = present[:, 2]
            hsi = hsi[hsi_selected]
            hsi_grid = (
                hsi.shape[-2] // self.patch_size,
                hsi.shape[-1] // self.patch_size,
            )
            hsi_patch_mask = self.spatial_mask(len(hsi), hsi_grid, device=hsi.device)
            hsi_pixel_mask = patch_mask_to_pixel_mask(
                hsi_patch_mask, hsi_grid, self.patch_size
            )
            hsi_band_mask = self.hsi_band_mask(
                len(hsi), hsi.shape[1], device=hsi.device
            )
            hsi_mask = hsi_pixel_mask[:, None] | hsi_band_mask[:, :, None, None]
            hsi_padding_mask = batch.band_padding_masks["hsi"]
            if hsi_padding_mask is not None:
                hsi_padding_mask = hsi_padding_mask[hsi_selected]
            hsi_encoded = self.hsi_encoder(
                hsi.masked_fill(hsi_mask, 0.0),
                hsi_padding_mask,
            )
            pooled["hsi"] = hsi_encoded["pooled"]
            hsi_reconstruction = self.hsi_decoder(hsi_encoded["tokens"], hsi_grid)
            component_losses["hsi_reconstruction"] = self.reconstruction_loss(
                hsi_reconstruction,
                hsi,
                hsi_mask,
            )
            # SAM is a per-pixel spectral metric, so a hidden band marks every pixel valid.
            sam_mask = hsi_pixel_mask | hsi_band_mask.any(dim=1)[:, None, None]
            component_losses["spectral_angle"] = self.spectral_angle_loss(
                hsi_reconstruction,
                hsi,
                sam_mask,
            )

        paired = present[:, 0] & present[:, 1]
        paired_indices = paired.nonzero(as_tuple=False).flatten().tolist()
        pair_ids = [batch.pair_ids[index] for index in paired_indices]
        if paired_indices and "rgb" in contrast_pooled and "msi" in contrast_pooled:
            rgb_positions = present[:, 0].nonzero(as_tuple=False).flatten().tolist()
            msi_positions = present[:, 1].nonzero(as_tuple=False).flatten().tolist()
            rgb_lookup = {sample: position for position, sample in enumerate(rgb_positions)}
            msi_lookup = {sample: position for position, sample in enumerate(msi_positions)}
            component_losses["contrastive"] = self.contrastive_loss(
                contrast_pooled["rgb"][[rgb_lookup[index] for index in paired_indices]],
                contrast_pooled["msi"][[msi_lookup[index] for index in paired_indices]],
                pair_ids,
                pair_ids,
            )

        return {
            "losses": self.loss_composer(component_losses),
            "modality_counts": present.sum(dim=0),
            "valid_pair_count": sum(pair_id is not None for pair_id in pair_ids),
        }
