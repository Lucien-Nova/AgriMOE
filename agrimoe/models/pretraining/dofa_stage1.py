"""DOFA-based spectral-preserving Stage 1 pretraining model."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn
from torch.nn import functional as F

from agrimoe.data import MODALITY_ORDER, MultimodalBatch
from agrimoe.losses import (
    CrossModalInfoNCELoss,
    MaskedReconstructionLoss,
    SpectralAngleLoss,
    Stage1LossComposer,
)
from agrimoe.models.backbones import DOFABackboneAdapter
from agrimoe.models.encoders import WavelengthAwareBandTokenizer

from .decoders import SharedTransformerReconstructionDecoder
from .masking import (
    RandomBandMaskGenerator,
    SpatialPatchMaskGenerator,
    SpectralSpanMaskGenerator,
    patch_mask_to_pixel_mask,
)


class DOFAUnifiedStage1Model(nn.Module):
    """One wavelength-conditioned DOFA encoder shared by RGB, MSI, and HSI."""

    RGB_WAVELENGTHS_UM = (0.665, 0.560, 0.490)

    def __init__(
        self,
        msi_channels: int,
        hsi_channels: int,
        checkpoint_path: str,
        source_root: str,
        *,
        image_size: int = 224,
        band_token_dim: int = 256,
        decoder_dim: int = 256,
        decoder_layers: int = 2,
        reconstruction_weight: float = 1.0,
        spectral_angle_weight: float = 0.2,
        contrastive_weight: float = 0.1,
        frozen_backbone: bool = True,
    ) -> None:
        super().__init__()
        if min(msi_channels, hsi_channels) <= 0:
            raise ValueError("MSI and HSI channel counts must be positive")
        if min(reconstruction_weight, spectral_angle_weight, contrastive_weight) < 0:
            raise ValueError("loss weights must be non-negative")
        self.visual_encoder = DOFABackboneAdapter(
            checkpoint_path,
            source_root=source_root,
            image_size=image_size,
            frozen=frozen_backbone,
        )
        self.band_tokenizer = WavelengthAwareBandTokenizer(band_token_dim)
        self.alignment_projector = nn.Sequential(
            nn.LayerNorm(self.visual_encoder.feature_dim),
            nn.Linear(self.visual_encoder.feature_dim, band_token_dim),
        )
        self.reconstruction_decoder = SharedTransformerReconstructionDecoder(
            spatial_dim=self.visual_encoder.feature_dim,
            band_dim=band_token_dim,
            output_channels={"rgb": 3, "msi": msi_channels, "hsi": hsi_channels},
            patch_size=self.visual_encoder.patch_size,
            decoder_dim=decoder_dim,
            num_layers=decoder_layers,
        )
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
        self.image_size = image_size

    def train(self, mode: bool = True) -> DOFAUnifiedStage1Model:
        super().train(mode)
        if not any(parameter.requires_grad for parameter in self.visual_encoder.parameters()):
            self.visual_encoder.eval()
        return self

    def enable_stage1b(self, unfreeze_last_blocks: int = 4) -> None:
        """Enable the low-learning-rate DOFA parameter subset used after decoder warm-up."""

        self.visual_encoder.unfreeze_last_blocks(unfreeze_last_blocks)
        self.visual_encoder.unfreeze_dynamic_patch_embedding()

    def optimizer_parameter_groups(
        self,
        *,
        new_module_lr: float,
        dofa_last_block_lr: float,
        dofa_patch_embed_lr: float,
    ) -> list[dict[str, object]]:
        """Return disjoint parameter groups for Stage 1A/1B training."""

        patch_parameters = list(self.visual_encoder.backbone.patch_embed.parameters())
        patch_ids = {id(parameter) for parameter in patch_parameters}
        dofa_parameters = [
            parameter
            for parameter in self.visual_encoder.parameters()
            if parameter.requires_grad and id(parameter) not in patch_ids
        ]
        new_parameters: Iterable[nn.Parameter] = (
            *self.band_tokenizer.parameters(),
            *self.alignment_projector.parameters(),
            *self.reconstruction_decoder.parameters(),
        )
        groups = [
            {
                "name": "stage1_new_modules",
                "params": [parameter for parameter in new_parameters if parameter.requires_grad],
                "lr": new_module_lr,
            }
        ]
        if dofa_parameters:
            groups.append(
                {
                    "name": "dofa_last_blocks",
                    "params": dofa_parameters,
                    "lr": dofa_last_block_lr,
                }
            )
        trainable_patch = [parameter for parameter in patch_parameters if parameter.requires_grad]
        if trainable_patch:
            groups.append(
                {
                    "name": "dofa_dynamic_patch_embedding",
                    "params": trainable_patch,
                    "lr": dofa_patch_embed_lr,
                }
            )
        return groups

    def _resize(self, images: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            images,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )

    def _metadata(
        self,
        batch: MultimodalBatch,
        modality: str,
        selected: torch.Tensor,
        channels: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        padding_mask = batch.band_padding_masks[modality]
        if padding_mask is None:
            padding_mask = torch.zeros(
                (len(batch.sample_ids), channels),
                dtype=torch.bool,
                device=device,
            )
        else:
            padding_mask = padding_mask.to(device=device)
        wavelengths = batch.wavelengths[modality]
        wavelength_padding = batch.wavelength_masks[modality]
        if isinstance(wavelengths, torch.Tensor):
            wavelengths = wavelengths.to(device=device)[selected]
            if wavelength_padding is not None:
                selected_wavelength_padding = wavelength_padding.to(device=device)[selected]
            else:
                selected_wavelength_padding = torch.zeros_like(wavelengths, dtype=torch.bool)
            padding_mask = padding_mask[selected]
            padding_mask = padding_mask | selected_wavelength_padding
            missing_rows = padding_mask.all(dim=1)
            if modality == "rgb" and channels == 3 and missing_rows.any():
                wavelengths[missing_rows] = wavelengths.new_tensor(self.RGB_WAVELENGTHS_UM)
                padding_mask[missing_rows] = False
            elif missing_rows.any():
                raise ValueError(f"{modality} samples require explicit wavelengths")
        elif modality == "rgb" and channels == 3:
            wavelengths = torch.tensor(
                self.RGB_WAVELENGTHS_UM,
                dtype=torch.float32,
                device=device,
            )[None].expand(int(selected.sum().item()), -1)
            padding_mask = padding_mask[selected]
        else:
            raise ValueError(f"{modality} samples require explicit wavelengths")
        if wavelengths.shape[1] != channels or padding_mask.shape != wavelengths.shape:
            raise ValueError(f"{modality} wavelength metadata does not match image channels")
        return wavelengths, padding_mask

    def _encode(
        self,
        images: torch.Tensor,
        wavelengths: torch.Tensor,
        padding_mask: torch.Tensor,
        *,
        include_band_tokens: bool,
    ) -> dict[str, torch.Tensor]:
        encoded = self.visual_encoder(images, wavelengths, padding_mask)
        if include_band_tokens:
            encoded.update(self.band_tokenizer(images, wavelengths, padding_mask))
        return encoded

    def _masked_modality(
        self,
        modality: str,
        images: torch.Tensor,
        wavelengths: torch.Tensor,
        padding_mask: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        target = self._resize(images)
        grid_size = self.visual_encoder.spatial_shape
        patch_mask = self.spatial_mask(
            len(target),
            grid_size,
            generator=generator,
            device=target.device,
        )
        pixel_mask = patch_mask_to_pixel_mask(
            patch_mask,
            grid_size,
            self.visual_encoder.patch_size,
        )
        if modality == "msi":
            sampled_band_mask = self.msi_band_mask(
                len(target),
                target.shape[1],
                generator=generator,
                device=target.device,
            )
        elif modality == "hsi":
            sampled_band_mask = self.hsi_band_mask(
                len(target),
                target.shape[1],
                generator=generator,
                device=target.device,
            )
        else:
            sampled_band_mask = torch.zeros_like(padding_mask)
        # Padded channels are metadata, not prediction targets. They remain zero and are excluded
        # from DOFA/Band Tokenizer inputs by padding_mask rather than treated as masked supervision.
        sampled_band_mask = sampled_band_mask & ~padding_mask
        reconstruction_mask = pixel_mask[:, None] | sampled_band_mask[:, :, None, None]
        masked = target.masked_fill(reconstruction_mask, 0.0)
        encoded = self._encode(
            masked,
            wavelengths,
            padding_mask,
            include_band_tokens=modality != "rgb",
        )
        reconstruction = self.reconstruction_decoder(
            encoded["tokens"],
            encoded["token_mask"],
            grid_size,
            modality,
            band_tokens=encoded.get("band_tokens"),
            band_mask=encoded.get("band_mask"),
        )
        return encoded, reconstruction, reconstruction_mask

    def reconstruct_modality(
        self,
        batch: MultimodalBatch,
        modality: str,
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, object]:
        """Expose deterministic native reconstruction artifacts for frozen Track A scoring."""

        if modality not in MODALITY_ORDER:
            raise ValueError(f"unsupported modality: {modality}")
        modality_index = MODALITY_ORDER.index(modality)
        selected = batch.modality_mask[:, modality_index]
        images = batch.modalities[modality]
        if not selected.any() or not isinstance(images, torch.Tensor):
            raise ValueError(f"batch contains no tensor samples for {modality}")
        selected_images = images[selected]
        wavelengths, padding_mask = self._metadata(
            batch,
            modality,
            selected,
            selected_images.shape[1],
            selected_images.device,
        )
        encoded, prediction, reconstruction_mask = self._masked_modality(
            modality,
            selected_images,
            wavelengths,
            padding_mask,
            generator=generator,
        )
        selected_ids = tuple(
            sample_id
            for sample_id, is_selected in zip(batch.sample_ids, selected.tolist())
            if is_selected
        )
        return {
            "sample_ids": selected_ids,
            "prediction": prediction,
            "target": self._resize(selected_images),
            "mask": reconstruction_mask,
            "band_padding_mask": padding_mask,
            "pooled": encoded["pooled"],
        }

    def encode_clean_modality(
        self,
        batch: MultimodalBatch,
        modality: str,
    ) -> dict[str, torch.Tensor]:
        modality_index = MODALITY_ORDER.index(modality)
        selected = batch.modality_mask[:, modality_index]
        images = batch.modalities[modality]
        if not selected.any() or not isinstance(images, torch.Tensor):
            raise ValueError(f"batch contains no tensor samples for {modality}")
        images = images[selected]
        wavelengths, padding_mask = self._metadata(
            batch,
            modality,
            selected,
            images.shape[1],
            images.device,
        )
        resized = self._resize(images)
        return self._encode(
            resized,
            wavelengths,
            padding_mask,
            include_band_tokens=modality != "rgb",
        )

    def forward(self, batch: MultimodalBatch) -> dict[str, object]:
        zero = next(self.parameters()).sum() * 0.0
        component_losses = {
            "rgb_reconstruction": zero,
            "msi_reconstruction": zero,
            "hsi_reconstruction": zero,
            "spectral_angle": zero,
            "contrastive": zero,
        }
        clean_pooled: dict[str, torch.Tensor] = {}
        band_outputs: dict[str, dict[str, torch.Tensor]] = {}

        for modality_index, modality in enumerate(MODALITY_ORDER):
            selected = batch.modality_mask[:, modality_index]
            images = batch.modalities[modality]
            if not selected.any() or not isinstance(images, torch.Tensor):
                continue
            images = images[selected]
            wavelengths, padding_mask = self._metadata(
                batch,
                modality,
                selected,
                images.shape[1],
                images.device,
            )
            encoded, reconstruction, reconstruction_mask = self._masked_modality(
                modality,
                images,
                wavelengths,
                padding_mask,
            )
            target = self._resize(images)
            component_losses[f"{modality}_reconstruction"] = self.reconstruction_loss(
                reconstruction,
                target,
                reconstruction_mask,
            )
            if modality == "hsi":
                # SAM returns one angle per pixel after reducing the spectral axis. A pixel is
                # supervised when any of its HSI bands or its spatial patch was masked.
                spectral_pixel_mask = reconstruction_mask.any(dim=1)
                component_losses["spectral_angle"] = self.spectral_angle_loss(
                    reconstruction,
                    target,
                    spectral_pixel_mask,
                )
            if modality in {"rgb", "msi"}:
                clean = self._encode(
                    target,
                    wavelengths,
                    padding_mask,
                    include_band_tokens=False,
                )
                clean_pooled[modality] = self.alignment_projector(clean["pooled"])
            if modality != "rgb":
                band_outputs[modality] = {
                    "band_tokens": encoded["band_tokens"],
                    "band_mask": encoded["band_mask"],
                    "band_wavelengths": encoded["band_wavelengths"],
                }

        paired = batch.modality_mask[:, 0] & batch.modality_mask[:, 1]
        if paired.any() and {"rgb", "msi"}.issubset(clean_pooled):
            rgb_present = batch.modality_mask[:, 0]
            msi_present = batch.modality_mask[:, 1]
            rgb_pair_indices = paired[rgb_present]
            msi_pair_indices = paired[msi_present]
            paired_ids = [
                pair_id
                for pair_id, is_paired in zip(batch.pair_ids, paired.tolist())
                if is_paired
            ]
            component_losses["contrastive"] = self.contrastive_loss(
                clean_pooled["rgb"][rgb_pair_indices],
                clean_pooled["msi"][msi_pair_indices],
                paired_ids,
                paired_ids,
            )
        losses = self.loss_composer(component_losses)
        return {
            "losses": losses,
            "modality_counts": batch.modality_mask.sum(dim=0),
            "valid_pair_count": int(paired.sum().item()),
            "band_outputs": band_outputs,
        }
