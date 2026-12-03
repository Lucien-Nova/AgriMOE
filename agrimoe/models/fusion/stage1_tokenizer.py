"""Transfer frozen Stage 1 encoders into a unified Stage 2 visual-token interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from agrimoe.data import MODALITY_ORDER, MultimodalBatch


@dataclass(frozen=True)
class VisualTokenBatch:
    """Padded visual tokens with optional spectral attribution metadata.

    ``mask=True`` identifies a valid token. ``token_type_ids`` uses 0 for spatial tokens and 1
    for explicit band tokens. ``wavelength_mask=True`` means that ``wavelengths`` contains the
    physical wavelength of that token in micrometers.
    """

    tokens: torch.Tensor
    mask: torch.Tensor
    modality_ids: torch.Tensor
    token_type_ids: torch.Tensor | None = None
    wavelengths: torch.Tensor | None = None
    wavelength_mask: torch.Tensor | None = None


class Stage1VisualTokenizer(nn.Module):
    """Run transferred RGB/MSI/HSI encoders and concatenate tokens per original sample."""

    def __init__(
        self,
        rgb_encoder: nn.Module,
        msi_encoder: nn.Module,
        hsi_encoder: nn.Module,
        feature_dim: int,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        self.encoders = nn.ModuleDict(
            {"rgb": rgb_encoder, "msi": msi_encoder, "hsi": hsi_encoder}
        )
        self.feature_dim = feature_dim
        if freeze:
            self.freeze_encoders()

    def freeze_encoders(self) -> None:
        """Freeze all transferred vision parameters for the Stage 2A warm-up phase."""

        self.encoders.eval()
        for parameter in self.encoders.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> Stage1VisualTokenizer:
        super().train(mode)
        # Stage 2A keeps BatchNorm/dropout behavior deterministic in frozen visual encoders.
        if not any(parameter.requires_grad for parameter in self.encoders.parameters()):
            self.encoders.train(False)
        return self

    def load_stage1_checkpoint(
        self,
        checkpoint_path: str | Path,
        strict: bool = True,
    ) -> None:
        """Load only encoder prefixes from a Stage1Trainer checkpoint, excluding decoders."""

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint["model"] if "model" in checkpoint else checkpoint
        for modality in MODALITY_ORDER:
            prefix = f"{modality}_encoder."
            encoder_state = {
                name[len(prefix) :]: value
                for name, value in state.items()
                if name.startswith(prefix)
            }
            if not encoder_state:
                raise KeyError(f"checkpoint contains no {prefix} parameters")
            self.encoders[modality].load_state_dict(encoder_state, strict=strict)

    @staticmethod
    def _prepare_rgb(images: torch.Tensor) -> torch.Tensor:
        images = torch.nn.functional.interpolate(
            images,
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
        )
        mean = images.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = images.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        return (images - mean) / std

    def forward(self, batch: MultimodalBatch) -> VisualTokenBatch:
        batch_size = len(batch.sample_ids)
        per_sample_tokens: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
        per_sample_modalities: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]

        for modality_id, modality in enumerate(MODALITY_ORDER):
            selected = batch.modality_mask[:, modality_id]
            images = batch.modalities[modality]
            if not selected.any():
                continue
            if not isinstance(images, torch.Tensor):
                raise ValueError("Stage1VisualTokenizer requires padded tensor modalities")
            selected_images = images[selected]
            if modality == "rgb":
                encoded = self.encoders[modality](self._prepare_rgb(selected_images))
            else:
                padding_mask = batch.band_padding_masks[modality]
                selected_padding = padding_mask[selected] if padding_mask is not None else None
                encoded = self.encoders[modality](selected_images, selected_padding)
            tokens = encoded["tokens"]
            token_mask = encoded["token_mask"]
            if tokens.shape[-1] != self.feature_dim:
                raise ValueError(
                    f"{modality} encoder returned dimension {tokens.shape[-1]}, "
                    f"expected {self.feature_dim}"
                )
            sample_indices = selected.nonzero(as_tuple=False).flatten().tolist()
            for encoded_index, sample_index in enumerate(sample_indices):
                valid_tokens = tokens[encoded_index][token_mask[encoded_index]]
                per_sample_tokens[sample_index].append(valid_tokens)
                per_sample_modalities[sample_index].append(
                    torch.full(
                        (len(valid_tokens),),
                        modality_id,
                        dtype=torch.long,
                        device=tokens.device,
                    )
                )

        if any(not token_parts for token_parts in per_sample_tokens):
            raise ValueError("every Stage 2 sample must contain at least one visual modality")
        merged_tokens = [torch.cat(parts, dim=0) for parts in per_sample_tokens]
        merged_modalities = [torch.cat(parts, dim=0) for parts in per_sample_modalities]
        max_tokens = max(len(tokens) for tokens in merged_tokens)
        reference = merged_tokens[0]
        padded_tokens = reference.new_zeros((batch_size, max_tokens, self.feature_dim))
        visual_mask = torch.zeros(
            (batch_size, max_tokens),
            dtype=torch.bool,
            device=reference.device,
        )
        modality_ids = torch.full(
            (batch_size, max_tokens),
            -1,
            dtype=torch.long,
            device=reference.device,
        )
        for index, (tokens, modalities) in enumerate(zip(merged_tokens, merged_modalities)):
            token_count = len(tokens)
            padded_tokens[index, :token_count] = tokens
            visual_mask[index, :token_count] = True
            modality_ids[index, :token_count] = modalities
        return VisualTokenBatch(padded_tokens, visual_mask, modality_ids)


class DOFAStage1VisualTokenizer(nn.Module):
    """Transfer DOFA, Band Tokenizer, and alignment projection into Stage 2."""

    RGB_WAVELENGTHS_UM = (0.665, 0.560, 0.490)

    def __init__(
        self,
        visual_encoder: nn.Module,
        band_tokenizer: nn.Module,
        alignment_projector: nn.Module,
        feature_dim: int,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        self.visual_encoder = visual_encoder
        self.band_tokenizer = band_tokenizer
        self.alignment_projector = alignment_projector
        self.feature_dim = feature_dim
        if freeze:
            self.freeze_visual_modules()

    def freeze_visual_modules(self) -> None:
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> DOFAStage1VisualTokenizer:
        super().train(mode)
        if not any(parameter.requires_grad for parameter in self.parameters()):
            # Calling self.eval() here would dispatch back into this override recursively.
            # Re-apply evaluation mode through nn.Module after child modes are propagated.
            super().train(False)
        return self

    def load_stage1_checkpoint(
        self,
        checkpoint_path: str | Path,
        strict: bool = True,
    ) -> None:
        """Load transferable modules and explicitly exclude the reconstruction decoder."""

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint["model"] if "model" in checkpoint else checkpoint
        modules = {
            "visual_encoder": self.visual_encoder,
            "band_tokenizer": self.band_tokenizer,
            "alignment_projector": self.alignment_projector,
        }
        for prefix, module in modules.items():
            prefix_with_separator = f"{prefix}."
            module_state = {
                name[len(prefix_with_separator) :]: value
                for name, value in state.items()
                if name.startswith(prefix_with_separator)
            }
            if not module_state:
                raise KeyError(f"checkpoint contains no {prefix_with_separator} parameters")
            module.load_state_dict(module_state, strict=strict)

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
                (len(batch.sample_ids), channels), dtype=torch.bool, device=device
            )
        else:
            padding_mask = padding_mask.to(device=device)
        wavelengths = batch.wavelengths[modality]
        wavelength_padding = batch.wavelength_masks[modality]
        if isinstance(wavelengths, torch.Tensor):
            if wavelength_padding is not None:
                selected_wavelength_padding = wavelength_padding.to(device=device)[selected]
            else:
                selected_wavelength_padding = torch.zeros(
                    (int(selected.sum().item()), channels),
                    dtype=torch.bool,
                    device=device,
                )
            wavelengths = wavelengths.to(device=device)[selected]
            padding_mask = padding_mask[selected]
            padding_mask = padding_mask | selected_wavelength_padding
            missing_rows = padding_mask.all(dim=1)
            if modality == "rgb" and channels == 3 and missing_rows.any():
                default_rgb = wavelengths.new_tensor(self.RGB_WAVELENGTHS_UM)
                wavelengths = torch.where(missing_rows[:, None], default_rgb, wavelengths)
                padding_mask = padding_mask & ~missing_rows[:, None]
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
        return wavelengths, padding_mask

    def forward(self, batch: MultimodalBatch) -> VisualTokenBatch:
        batch_size = len(batch.sample_ids)
        per_sample_tokens: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
        per_sample_modalities: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
        per_sample_types: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
        per_sample_wavelengths: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
        per_sample_wavelength_masks: list[list[torch.Tensor]] = [
            [] for _ in range(batch_size)
        ]

        for modality_id, modality in enumerate(MODALITY_ORDER):
            selected = batch.modality_mask[:, modality_id]
            images = batch.modalities[modality]
            if not selected.any():
                continue
            if not isinstance(images, torch.Tensor):
                raise ValueError("DOFAStage1VisualTokenizer requires padded tensor modalities")
            selected_images = images[selected]
            wavelengths, padding_mask = self._metadata(
                batch,
                modality,
                selected,
                selected_images.shape[1],
                selected_images.device,
            )
            encoded = self.visual_encoder(selected_images, wavelengths, padding_mask)
            spatial_tokens = self.alignment_projector(encoded["tokens"])
            spatial_mask = encoded["token_mask"]
            band_output = None
            if modality != "rgb":
                band_output = self.band_tokenizer(
                    selected_images,
                    wavelengths,
                    padding_mask,
                )
            sample_indices = selected.nonzero(as_tuple=False).flatten().tolist()
            for encoded_index, sample_index in enumerate(sample_indices):
                valid_spatial = spatial_tokens[encoded_index][spatial_mask[encoded_index]]
                token_parts = [valid_spatial]
                type_parts = [
                    torch.zeros(
                        len(valid_spatial), dtype=torch.long, device=valid_spatial.device
                    )
                ]
                wavelength_parts = [valid_spatial.new_full((len(valid_spatial),), float("nan"))]
                wavelength_mask_parts = [
                    torch.zeros(
                        len(valid_spatial), dtype=torch.bool, device=valid_spatial.device
                    )
                ]
                if band_output is not None:
                    valid_bands = band_output["band_mask"][encoded_index]
                    valid_band_tokens = band_output["band_tokens"][encoded_index][valid_bands]
                    token_parts.append(valid_band_tokens)
                    type_parts.append(
                        torch.ones(
                            len(valid_band_tokens),
                            dtype=torch.long,
                            device=valid_spatial.device,
                        )
                    )
                    wavelength_parts.append(
                        band_output["band_wavelengths"][encoded_index][valid_bands]
                    )
                    wavelength_mask_parts.append(
                        torch.ones(
                            len(valid_band_tokens),
                            dtype=torch.bool,
                            device=valid_spatial.device,
                        )
                    )
                merged = torch.cat(token_parts, dim=0)
                per_sample_tokens[sample_index].append(merged)
                per_sample_modalities[sample_index].append(
                    torch.full(
                        (len(merged),),
                        modality_id,
                        dtype=torch.long,
                        device=merged.device,
                    )
                )
                per_sample_types[sample_index].append(torch.cat(type_parts))
                per_sample_wavelengths[sample_index].append(torch.cat(wavelength_parts))
                per_sample_wavelength_masks[sample_index].append(
                    torch.cat(wavelength_mask_parts)
                )

        if any(not token_parts for token_parts in per_sample_tokens):
            raise ValueError("every Stage 2 sample must contain at least one visual modality")
        merged_tokens = [torch.cat(parts) for parts in per_sample_tokens]
        merged_modalities = [torch.cat(parts) for parts in per_sample_modalities]
        merged_types = [torch.cat(parts) for parts in per_sample_types]
        merged_wavelengths = [torch.cat(parts) for parts in per_sample_wavelengths]
        merged_wavelength_masks = [
            torch.cat(parts) for parts in per_sample_wavelength_masks
        ]
        max_tokens = max(len(tokens) for tokens in merged_tokens)
        reference = merged_tokens[0]
        padded_tokens = reference.new_zeros((batch_size, max_tokens, self.feature_dim))
        visual_mask = torch.zeros(
            (batch_size, max_tokens), dtype=torch.bool, device=reference.device
        )
        modality_ids = torch.full(
            (batch_size, max_tokens), -1, dtype=torch.long, device=reference.device
        )
        token_type_ids = torch.full_like(modality_ids, -1)
        token_wavelengths = reference.new_full((batch_size, max_tokens), float("nan"))
        wavelength_mask = torch.zeros_like(visual_mask)
        for index, tokens in enumerate(merged_tokens):
            token_count = len(tokens)
            padded_tokens[index, :token_count] = tokens
            visual_mask[index, :token_count] = True
            modality_ids[index, :token_count] = merged_modalities[index]
            token_type_ids[index, :token_count] = merged_types[index]
            token_wavelengths[index, :token_count] = merged_wavelengths[index]
            wavelength_mask[index, :token_count] = merged_wavelength_masks[index]
        return VisualTokenBatch(
            padded_tokens,
            visual_mask,
            modality_ids,
            token_type_ids,
            token_wavelengths,
            wavelength_mask,
        )
