"""Unified sample and batch contracts for agricultural modalities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union

import torch

MODALITY_ORDER = ("rgb", "msi", "hsi")
ModalityName = Literal["rgb", "msi", "hsi"]
TensorOrMissing = Optional[torch.Tensor]
PaddedOrListed = Optional[Union[torch.Tensor, tuple[TensorOrMissing, ...]]]


@dataclass
class UnifiedAgriSample:
    """One agricultural sample with any non-empty subset of supported modalities."""

    sample_id: str
    rgb: TensorOrMissing = None
    msi: TensorOrMissing = None
    hsi: TensorOrMissing = None
    wavelengths: dict[ModalityName, torch.Tensor] = field(default_factory=dict)
    sensor_id: str | None = None
    scale_id: str | None = None
    pair_id: str | None = None
    target: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("sample_id must be non-empty")
        if not any(getattr(self, modality) is not None for modality in MODALITY_ORDER):
            raise ValueError("at least one of rgb, msi, or hsi must be present")
        unknown_wavelength_modalities = set(self.wavelengths).difference(MODALITY_ORDER)
        if unknown_wavelength_modalities:
            raise ValueError(
                f"unsupported wavelength modalities: {sorted(unknown_wavelength_modalities)}"
            )
        for modality in MODALITY_ORDER:
            tensor = getattr(self, modality)
            if tensor is None:
                if modality in self.wavelengths:
                    raise ValueError(f"{modality} wavelengths provided without {modality} data")
                continue
            self._validate_modality(modality, tensor)
            if modality in self.wavelengths:
                self._validate_wavelengths(modality, tensor, self.wavelengths[modality])

    @staticmethod
    def _validate_modality(modality: str, tensor: torch.Tensor) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{modality} must be a torch.Tensor")
        if tensor.ndim != 3:
            raise ValueError(f"{modality} must have shape [C, H, W], got {tuple(tensor.shape)}")
        if min(tensor.shape) <= 0:
            raise ValueError(f"{modality} dimensions must be positive, got {tuple(tensor.shape)}")
        if not tensor.is_floating_point():
            raise TypeError(f"{modality} must use a floating dtype, got {tensor.dtype}")

    @staticmethod
    def _validate_wavelengths(
        modality: str, tensor: torch.Tensor, wavelengths: torch.Tensor
    ) -> None:
        if not isinstance(wavelengths, torch.Tensor):
            raise TypeError(f"{modality} wavelengths must be a torch.Tensor")
        if wavelengths.ndim != 1 or wavelengths.shape[0] != tensor.shape[0]:
            raise ValueError(
                f"{modality} wavelengths must have shape [{tensor.shape[0]}], "
                f"got {tuple(wavelengths.shape)}"
            )
        if not wavelengths.is_floating_point():
            raise TypeError(f"{modality} wavelengths must use a floating dtype")


@dataclass(frozen=True)
class MultimodalBatch:
    """A collated batch preserving modality presence and variable-band metadata."""

    modalities: dict[ModalityName, PaddedOrListed]
    modality_mask: torch.Tensor
    band_padding_masks: dict[ModalityName, torch.Tensor | None]
    wavelengths: dict[ModalityName, torch.Tensor | tuple[torch.Tensor | None, ...] | None]
    wavelength_masks: dict[ModalityName, torch.Tensor | None]
    sample_ids: tuple[str, ...]
    sensor_ids: tuple[str | None, ...]
    scale_ids: tuple[str | None, ...]
    pair_ids: tuple[str | None, ...]
    targets: tuple[Any, ...]
    metadata: tuple[dict[str, Any], ...]

    def __post_init__(self) -> None:
        batch_size = len(self.sample_ids)
        if self.modality_mask.shape != (batch_size, len(MODALITY_ORDER)):
            raise ValueError(
                "modality_mask must have shape "
                f"[{batch_size}, {len(MODALITY_ORDER)}], got {tuple(self.modality_mask.shape)}"
            )
        if self.modality_mask.dtype != torch.bool:
            raise TypeError("modality_mask must use torch.bool")

    def present(self, sample_index: int, modality: ModalityName) -> bool:
        """Return whether a modality exists for one sample."""

        return bool(self.modality_mask[sample_index, MODALITY_ORDER.index(modality)].item())

    def to(self, device: torch.device | str, non_blocking: bool = False) -> MultimodalBatch:
        """Return a copy with every tensor moved to one device."""

        def move(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                return value.to(device=device, non_blocking=non_blocking)
            if isinstance(value, tuple):
                return tuple(move(item) for item in value)
            if isinstance(value, dict):
                return {key: move(item) for key, item in value.items()}
            return value

        return MultimodalBatch(
            modalities=move(self.modalities),
            modality_mask=move(self.modality_mask),
            band_padding_masks=move(self.band_padding_masks),
            wavelengths=move(self.wavelengths),
            wavelength_masks=move(self.wavelength_masks),
            sample_ids=self.sample_ids,
            sensor_ids=self.sensor_ids,
            scale_ids=self.scale_ids,
            pair_ids=self.pair_ids,
            targets=move(self.targets),
            metadata=self.metadata,
        )


class MultimodalCollator:
    """Collate variable-modality samples using channel padding or explicit lists."""

    def __init__(self, variable_bands: Literal["pad", "list"] = "pad") -> None:
        if variable_bands not in {"pad", "list"}:
            raise ValueError("variable_bands must be 'pad' or 'list'")
        self.variable_bands = variable_bands

    def __call__(self, samples: list[UnifiedAgriSample]) -> MultimodalBatch:
        if not samples:
            raise ValueError("cannot collate an empty sample list")
        modality_mask = torch.tensor(
            [
                [getattr(sample, modality) is not None for modality in MODALITY_ORDER]
                for sample in samples
            ],
            dtype=torch.bool,
        )
        modalities: dict[ModalityName, PaddedOrListed] = {}
        band_padding_masks: dict[ModalityName, torch.Tensor | None] = {}
        wavelengths: dict[
            ModalityName, torch.Tensor | tuple[torch.Tensor | None, ...] | None
        ] = {}
        wavelength_masks: dict[ModalityName, torch.Tensor | None] = {}

        for modality in MODALITY_ORDER:
            values = tuple(getattr(sample, modality) for sample in samples)
            wavelength_values = tuple(sample.wavelengths.get(modality) for sample in samples)
            if self.variable_bands == "list":
                modalities[modality] = (
                    values if any(value is not None for value in values) else None
                )
                wavelengths[modality] = (
                    wavelength_values if any(value is not None for value in values) else None
                )
                band_padding_masks[modality] = None
                wavelength_masks[modality] = None
            else:
                padded = self._pad_modality(modality, values, wavelength_values)
                modalities[modality], band_padding_masks[modality] = padded[:2]
                wavelengths[modality], wavelength_masks[modality] = padded[2:]

        return MultimodalBatch(
            modalities=modalities,
            modality_mask=modality_mask,
            band_padding_masks=band_padding_masks,
            wavelengths=wavelengths,
            wavelength_masks=wavelength_masks,
            sample_ids=tuple(sample.sample_id for sample in samples),
            sensor_ids=tuple(sample.sensor_id for sample in samples),
            scale_ids=tuple(sample.scale_id for sample in samples),
            pair_ids=tuple(sample.pair_id for sample in samples),
            targets=tuple(sample.target for sample in samples),
            metadata=tuple(sample.metadata for sample in samples),
        )

    @staticmethod
    def _pad_modality(
        modality: ModalityName,
        values: tuple[TensorOrMissing, ...],
        wavelength_values: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        present = [value for value in values if value is not None]
        if not present:
            return None, None, None, None
        spatial_shapes = {tuple(value.shape[-2:]) for value in present}
        if len(spatial_shapes) != 1:
            raise ValueError(
                f"{modality} spatial shapes differ in pad mode: {sorted(spatial_shapes)}; "
                "use variable_bands='list'"
            )
        dtypes = {value.dtype for value in present}
        devices = {value.device for value in present}
        if len(dtypes) != 1 or len(devices) != 1:
            raise ValueError(f"all present {modality} tensors must share dtype and device")

        batch_size = len(values)
        max_bands = max(value.shape[0] for value in present)
        height, width = next(iter(spatial_shapes))
        reference = present[0]
        padded = reference.new_zeros((batch_size, max_bands, height, width))
        band_padding_mask = torch.ones(
            (batch_size, max_bands), dtype=torch.bool, device=reference.device
        )
        padded_wavelengths = torch.full(
            (batch_size, max_bands),
            torch.nan,
            dtype=torch.float32,
            device=reference.device,
        )
        wavelength_mask = torch.ones(
            (batch_size, max_bands), dtype=torch.bool, device=reference.device
        )

        for index, (value, sample_wavelengths) in enumerate(zip(values, wavelength_values)):
            if value is None:
                continue
            bands = value.shape[0]
            padded[index, :bands] = value
            band_padding_mask[index, :bands] = False
            if sample_wavelengths is not None:
                padded_wavelengths[index, :bands] = sample_wavelengths.to(
                    device=reference.device, dtype=torch.float32
                )
                wavelength_mask[index, :bands] = False
        return padded, band_padding_mask, padded_wavelengths, wavelength_mask
