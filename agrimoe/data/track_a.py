"""Deterministic reconstruction samples and masks for Track A common-decoder training."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset, Sampler

from .multimodal import UnifiedAgriSample


@dataclass(frozen=True)
class TrackAReconstructionSample:
    """One image target with optional physical wavelength metadata."""

    sample_id: str
    image: torch.Tensor
    wavelengths: torch.Tensor | None


@dataclass(frozen=True)
class TrackAReconstructionBatch:
    """Fixed-channel reconstruction batch consumed by a frozen encoder adapter."""

    sample_ids: tuple[str, ...]
    images: torch.Tensor
    wavelengths: torch.Tensor | None

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> TrackAReconstructionBatch:
        return TrackAReconstructionBatch(
            sample_ids=self.sample_ids,
            images=self.images.to(device, non_blocking=non_blocking),
            wavelengths=(
                self.wavelengths.to(device, non_blocking=non_blocking)
                if self.wavelengths is not None
                else None
            ),
        )


class TrackAReconstructionDataset(Dataset[TrackAReconstructionSample]):
    """Select one registered modality without changing the underlying split order."""

    def __init__(self, source: Dataset[Any], modality: str) -> None:
        if modality not in {"rgb", "msi", "hsi"}:
            raise ValueError(f"unsupported Track A modality: {modality}")
        self.source = source
        self.modality = modality

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> TrackAReconstructionSample:
        source_sample = self.source[index]
        if not isinstance(source_sample, UnifiedAgriSample):
            raise TypeError("Track A reconstruction source must return UnifiedAgriSample")
        image = getattr(source_sample, self.modality)
        if image is None:
            raise ValueError(
                f"sample {source_sample.sample_id} has no {self.modality} observation"
            )
        return TrackAReconstructionSample(
            sample_id=source_sample.sample_id,
            image=image,
            wavelengths=source_sample.wavelengths.get(self.modality),
        )


class ExternalHSISpatialDataset(Dataset[UnifiedAgriSample]):
    """Read non-overlapping AVIRIS patches from an audited spatial protocol manifest."""

    def __init__(self, manifest_path: str, split: str) -> None:
        manifest_file = Path(manifest_path).expanduser().resolve()
        manifest = json.loads(manifest_file.read_text())
        if split not in {"train", "development", "formal_test"}:
            raise ValueError(f"unsupported external HSI split: {split}")
        if manifest.get("protocol") != "external-hsi-spatial-block-v1":
            raise ValueError("external HSI manifest uses an unknown spatial protocol")
        self.records = manifest["splits"].get(split, [])
        if not self.records:
            raise ValueError(f"external HSI manifest contains no {split} patches")
        source = manifest["sources"]["cube"]
        source_path = Path(source["path"]).expanduser().resolve()
        data_key = str(manifest["data_key"])
        loaded = loadmat(source_path, variable_names=(data_key,))
        if data_key not in loaded:
            raise KeyError(f"HSI source does not contain registered cube key: {data_key}")
        cube = np.asarray(loaded[data_key])
        expected_shape = tuple(int(value) for value in manifest["shape_hwb"])
        if cube.shape != expected_shape or cube.ndim != 3:
            raise ValueError(f"HSI cube shape changed: {cube.shape} != {expected_shape}")
        if not np.isfinite(cube).all():
            raise ValueError("HSI cube contains non-finite values")
        self.cube = cube
        self.minimum = float(cube.min())
        self.value_range = float(cube.max()) - self.minimum
        if self.value_range <= 0:
            raise ValueError("HSI cube has no positive scene-global value range")
        self.scene = str(manifest["scene"])
        self.split = split
        self.band_count = expected_shape[2]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> UnifiedAgriSample:
        record = self.records[index]
        row = int(record["row"])
        column = int(record["column"])
        height = int(record["height"])
        width = int(record["width"])
        patch = self.cube[row : row + height, column : column + width]
        if patch.shape != (height, width, self.band_count):
            raise ValueError(f"registered HSI patch falls outside the source cube: {record}")
        # The protocol fixes one scene-global min-max transform; per-patch scaling is forbidden.
        normalized = (patch.astype(np.float32, copy=True) - self.minimum) / self.value_range
        hsi = torch.from_numpy(normalized).permute(2, 0, 1).contiguous()
        return UnifiedAgriSample(
            sample_id=str(record["sample_id"]),
            hsi=hsi,
            sensor_id=f"AVIRIS-{self.scene}",
            scale_id="spatial-block-v1",
            metadata={"scene": self.scene, "split": self.split},
        )


def collate_track_a_reconstruction(
    samples: list[TrackAReconstructionSample],
) -> TrackAReconstructionBatch:
    """Stack fixed-band samples and reject silent metadata loss."""

    if not samples:
        raise ValueError("cannot collate an empty Track A batch")
    sample_ids = tuple(sample.sample_id for sample in samples)
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Track A batch contains duplicate sample IDs")
    try:
        images = torch.stack([sample.image for sample in samples])
    except RuntimeError as error:
        raise ValueError("Track A batch images must share channels and spatial shape") from error
    wavelength_values = [sample.wavelengths for sample in samples]
    if all(value is None for value in wavelength_values):
        wavelengths = None
    elif any(value is None for value in wavelength_values):
        raise ValueError("Track A batch cannot mix present and missing wavelength metadata")
    else:
        wavelengths = torch.stack([value for value in wavelength_values if value is not None])
        if wavelengths.shape != images.shape[:2]:
            raise ValueError("Track A wavelengths do not match image channels")
    return TrackAReconstructionBatch(sample_ids, images, wavelengths)


def deterministic_reconstruction_mask(
    sample_ids: tuple[str, ...] | list[str],
    *,
    split: str,
    mask_seed: int,
    grid_size: tuple[int, int] = (14, 14),
    patch_size: int = 16,
    mask_ratio: float = 0.5,
) -> torch.Tensor:
    """Generate model-independent exact-count masks from immutable sample identities."""

    if not sample_ids or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample_ids must be non-empty and unique")
    grid_height, grid_width = grid_size
    if grid_height <= 0 or grid_width <= 0 or patch_size <= 0:
        raise ValueError("grid dimensions and patch_size must be positive")
    if not 0.0 <= mask_ratio <= 1.0:
        raise ValueError("mask_ratio must be in [0, 1]")
    patch_count = grid_height * grid_width
    masked_count = round(patch_count * mask_ratio)
    patch_masks = []
    for sample_id in sample_ids:
        # Colon-separated UTF-8 fields are the preregistered canonical seed serialization.
        digest = hashlib.sha256(f"{mask_seed}:{split}:{sample_id}".encode()).digest()
        sample_seed = int.from_bytes(digest[:8], "big") % (2**63 - 1)
        generator = torch.Generator(device="cpu").manual_seed(sample_seed)
        patch_mask = torch.zeros(patch_count, dtype=torch.bool)
        if masked_count:
            selected = torch.randperm(patch_count, generator=generator)[:masked_count]
            patch_mask[selected] = True
        patch_masks.append(patch_mask)
    patch_mask = torch.stack(patch_masks)
    pixel_mask = patch_mask.reshape(-1, grid_height, grid_width)
    pixel_mask = pixel_mask.repeat_interleave(patch_size, dim=1)
    pixel_mask = pixel_mask.repeat_interleave(patch_size, dim=2)
    return pixel_mask.unsqueeze(1)


class EpochSeededSampler(Sampler[int]):
    """Recreate the same epoch permutation after interruption or world restart."""

    def __init__(self, data_source: Dataset[Any], seed: int) -> None:
        self.data_source = data_source
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator(device="cpu").manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(len(self.data_source), generator=generator).tolist())

    def __len__(self) -> int:
        return len(self.data_source)
