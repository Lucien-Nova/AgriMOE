"""SICKLE multi-sensor temporal dataset interfaces."""

from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
from torch.nn import functional
from torch.utils.data import Dataset

from .multimodal import UnifiedAgriSample

SICKLE_SENSOR_BANDS = {
    "S1": ("VV", "VH"),
    "S2": ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"),
    "L8": ("SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"),
}

# Center wavelengths follow the public Sentinel-2 MSI and Landsat-8 OLI band specifications.
# S1 is radar and deliberately has no optical wavelength vector.
SICKLE_SENSOR_WAVELENGTHS_NM = {
    "S2": (443.0, 490.0, 560.0, 665.0, 705.0, 740.0, 783.0, 842.0, 865.0, 945.0, 1610.0, 2190.0),
    "L8": (443.0, 482.0, 562.0, 655.0, 865.0, 1610.0, 2200.0),
}

_DATE_PATTERN = re.compile(r"(20\d{6})")
_S2_INVALID_SCL = frozenset({0, 1, 3, 8, 9, 10, 11})


@dataclass(frozen=True)
class SickleTemporalSample:
    """One plot with padded temporal tensors for each requested sensor."""

    sample_id: str
    split: str
    sensor_data: dict[str, torch.Tensor]
    dates: dict[str, tuple[date | None, ...]]
    time_masks: dict[str, torch.Tensor]
    pixel_valid_masks: dict[str, torch.Tensor]
    wavelengths_nm: dict[str, torch.Tensor]
    target: dict[str, Any]
    metadata: dict[str, Any]

    def to_unified(self, sensor: str = "S2", timestep: int | None = None) -> UnifiedAgriSample:
        """Convert one valid optical acquisition to the Stage 1/2 sample contract."""

        if sensor not in SICKLE_SENSOR_WAVELENGTHS_NM:
            raise ValueError(f"{sensor} is not an optical sensor supported by DOFA")
        if sensor not in self.sensor_data:
            raise KeyError(f"sample does not contain requested sensor: {sensor}")
        valid_indices = self.time_masks[sensor].nonzero(as_tuple=False).flatten()
        if valid_indices.numel() == 0:
            raise ValueError(f"sample {self.sample_id} has no valid {sensor} acquisition")
        selected = int(valid_indices[0]) if timestep is None else timestep
        if selected < 0 or selected >= self.time_masks[sensor].numel():
            raise IndexError(f"timestep {selected} is outside the padded temporal sequence")
        if not bool(self.time_masks[sensor][selected]):
            raise ValueError(f"timestep {selected} is padding rather than an acquisition")
        acquisition_date = self.dates[sensor][selected]
        return UnifiedAgriSample(
            sample_id=f"sickle-{self.sample_id}-{sensor}-{acquisition_date}",
            msi=self.sensor_data[sensor][selected],
            wavelengths={"msi": self.wavelengths_nm[sensor]},
            sensor_id={"S2": "Sentinel-2-MSI", "L8": "Landsat-8-OLI"}[sensor],
            scale_id="SICKLE-10m-aligned",
            pair_id=f"sickle:{self.sample_id}:{acquisition_date}",
            target=self.target,
            metadata={
                **self.metadata,
                "sensor": sensor,
                "acquisition_date": acquisition_date.isoformat() if acquisition_date else None,
                "pixel_valid_mask": self.pixel_valid_masks[sensor][selected],
            },
        )


class SickleTemporalDataset(Dataset[SickleTemporalSample]):
    """Load SICKLE NPZ time series with deterministic quality filtering and padding."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        sensors: Sequence[str] = ("S1", "S2", "L8"),
        output_size: int = 33,
        max_acquisitions: int = 12,
        quality_candidate_multiplier: int = 3,
        min_valid_fraction: float = 0.25,
        mask_resolution: str = "10m",
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.sensors = tuple(sensors)
        self.output_size = output_size
        self.max_acquisitions = max_acquisitions
        self.quality_candidate_multiplier = quality_candidate_multiplier
        self.min_valid_fraction = min_valid_fraction
        self.mask_resolution = mask_resolution
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        unknown_sensors = set(self.sensors).difference(SICKLE_SENSOR_BANDS)
        if unknown_sensors:
            raise ValueError(f"unknown SICKLE sensors: {sorted(unknown_sensors)}")
        if not self.sensors:
            raise ValueError("at least one sensor must be requested")
        if output_size <= 0 or max_acquisitions <= 0 or quality_candidate_multiplier <= 0:
            raise ValueError("size, acquisition limit and candidate multiplier must be positive")
        if not 0.0 <= min_valid_fraction <= 1.0:
            raise ValueError("min_valid_fraction must be within [0, 1]")
        if mask_resolution not in {"3m", "10m", "30m"}:
            raise ValueError("mask_resolution must be 3m, 10m, or 30m")

        table_path = self.root / "sickle_dataset_tabular.csv"
        if not table_path.is_file():
            raise FileNotFoundError(f"SICKLE table not found: {table_path}")
        with table_path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.records = [row for row in rows if row.get("SPLIT", "").lower() == split]
        if not self.records:
            raise ValueError(f"SICKLE table contains no {split} samples")
        self._paths = {
            row["UNIQUE_ID"]: {
                sensor: tuple(
                    sorted(
                        (self.root / "images" / sensor / "npy" / row["UNIQUE_ID"]).glob(
                            "*.npz"
                        )
                    )
                )
                for sensor in self.sensors
            }
            for row in self.records
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> SickleTemporalSample:
        row = self.records[index]
        sample_id = row["UNIQUE_ID"]
        sensor_data: dict[str, torch.Tensor] = {}
        dates: dict[str, tuple[date | None, ...]] = {}
        time_masks: dict[str, torch.Tensor] = {}
        pixel_valid_masks: dict[str, torch.Tensor] = {}
        acquisition_counts: dict[str, int] = {}
        retained_counts: dict[str, int] = {}

        for sensor in self.sensors:
            paths = self._paths[sample_id][sensor]
            if not paths:
                raise FileNotFoundError(
                    f"no {sensor} NPZ acquisitions for SICKLE sample {sample_id}"
                )
            acquisition_counts[sensor] = len(paths)
            # Reading every dense S2 timestamp is expensive. A wider, evenly spaced candidate
            # pool preserves seasonal coverage before QA filtering and final temporal sampling.
            candidate_limit = self.max_acquisitions * self.quality_candidate_multiplier
            candidate_paths = self._evenly_sample(list(paths), candidate_limit)
            acquisitions = [self._load_acquisition(path, sensor) for path in candidate_paths]
            retained = [
                item
                for item in acquisitions
                if item[2].float().mean() >= self.min_valid_fraction
            ]
            if not retained:
                # Keep the least-obscured acquisition so one cloudy plot does not crash an epoch.
                retained = [max(acquisitions, key=lambda item: float(item[2].float().mean()))]
            retained = self._evenly_sample(retained, self.max_acquisitions)
            retained_counts[sensor] = len(retained)
            sensor_data[sensor], dates[sensor], time_masks[sensor], pixel_valid_masks[sensor] = (
                self._pad_temporal(retained, len(SICKLE_SENSOR_BANDS[sensor]))
            )

        wavelengths = {
            sensor: torch.tensor(SICKLE_SENSOR_WAVELENGTHS_NM[sensor], dtype=torch.float32)
            for sensor in self.sensors
            if sensor in SICKLE_SENSOR_WAVELENGTHS_NM
        }
        mask_path = self.root / "masks" / self.mask_resolution / f"{sample_id}.tif"
        mask_layers = None
        if mask_path.is_file():
            with rasterio.open(mask_path) as source:
                mask_layers = torch.from_numpy(source.read().copy()).float()
            if mask_layers.shape[-2:] != (self.output_size, self.output_size):
                # Mask layers contain discrete plot/task labels. Align all layers together with
                # nearest-neighbor interpolation so IDs are never blended at field boundaries.
                mask_layers = functional.interpolate(
                    mask_layers[None],
                    size=(self.output_size, self.output_size),
                    mode="nearest",
                )[0]
        target = {key.lower(): self._parse_table_value(value) for key, value in row.items()}
        target["mask_layers"] = mask_layers
        return SickleTemporalSample(
            sample_id=sample_id,
            split=self.split,
            sensor_data=sensor_data,
            dates=dates,
            time_masks=time_masks,
            pixel_valid_masks=pixel_valid_masks,
            wavelengths_nm=wavelengths,
            target=target,
            metadata={
                "source": "SICKLE",
                "native_resolution_alignment": f"bilinear-to-{self.output_size}px",
                "mask_resolution": self.mask_resolution,
                "raw_acquisition_counts": acquisition_counts,
                "retained_acquisition_counts": retained_counts,
            },
        )

    def _load_acquisition(
        self, path: Path, sensor: str
    ) -> tuple[torch.Tensor, date, torch.Tensor]:
        with np.load(path) as archive:
            bands = [
                self._resize(torch.from_numpy(archive[name].copy()).float(), "bilinear")
                for name in SICKLE_SENSOR_BANDS[sensor]
            ]
            image = torch.stack(bands)
            valid = self._quality_mask(archive, sensor)
        if sensor == "S2":
            image = (image / 10_000.0).clamp(0.0, 1.0)
        elif sensor == "L8":
            # USGS Collection-2 Level-2 optical reflectance scale and offset.
            image = (image * 0.0000275 - 0.2).clamp(0.0, 1.0)
        if not torch.isfinite(image).all():
            raise ValueError(f"non-finite values in {path}")
        return image, self._date_from_name(path.name), valid

    def _quality_mask(self, archive: Any, sensor: str) -> torch.Tensor:
        if sensor == "S2":
            scl = self._resize(torch.from_numpy(archive["SCL"].copy()).float(), "nearest").long()
            valid = torch.ones_like(scl, dtype=torch.bool)
            for invalid_class in _S2_INVALID_SCL:
                valid &= scl != invalid_class
            if "MSK_CLDPRB" in archive:
                cloud = self._resize(
                    torch.from_numpy(archive["MSK_CLDPRB"].copy()).float(), "nearest"
                )
                valid &= cloud < 65.0
            return valid
        if sensor == "L8":
            qa = self._resize(
                torch.from_numpy(archive["QA_PIXEL"].copy()).float(), "nearest"
            ).long()
            # Bits 0--5 represent fill, dilated cloud, cirrus, cloud, shadow and snow.
            return (qa & 0b111111) == 0
        first_band = torch.from_numpy(archive[SICKLE_SENSOR_BANDS[sensor][0]].copy())
        return torch.ones((self.output_size, self.output_size), dtype=torch.bool) & bool(
            np.isfinite(first_band.numpy()).all()
        )

    def _resize(self, array: torch.Tensor, mode: str) -> torch.Tensor:
        if array.shape == (self.output_size, self.output_size):
            return array
        aligned = functional.interpolate(
            array[None, None],
            size=(self.output_size, self.output_size),
            mode=mode,
            align_corners=False if mode == "bilinear" else None,
        )
        return aligned[0, 0]

    @staticmethod
    def _date_from_name(name: str) -> date:
        match = _DATE_PATTERN.search(name)
        if match is None:
            raise ValueError(f"cannot parse acquisition date from {name}")
        token = match.group(1)
        return date(int(token[:4]), int(token[4:6]), int(token[6:8]))

    @staticmethod
    def _evenly_sample(
        items: list[Any], limit: int
    ) -> list[Any]:
        if len(items) <= limit:
            return items
        indices = torch.linspace(0, len(items) - 1, steps=limit).round().long().tolist()
        return [items[index] for index in indices]

    def _pad_temporal(
        self,
        acquisitions: list[tuple[torch.Tensor, date, torch.Tensor]],
        channels: int,
    ) -> tuple[torch.Tensor, tuple[date | None, ...], torch.Tensor, torch.Tensor]:
        data = torch.zeros(
            self.max_acquisitions, channels, self.output_size, self.output_size, dtype=torch.float32
        )
        valid_pixels = torch.zeros(
            self.max_acquisitions, self.output_size, self.output_size, dtype=torch.bool
        )
        time_mask = torch.zeros(self.max_acquisitions, dtype=torch.bool)
        padded_dates: list[date | None] = [None] * self.max_acquisitions
        for index, (image, acquisition_date, valid) in enumerate(acquisitions):
            data[index] = image
            valid_pixels[index] = valid
            time_mask[index] = True
            padded_dates[index] = acquisition_date
        return data, tuple(padded_dates), time_mask, valid_pixels

    @staticmethod
    def _parse_table_value(value: str | None) -> str | float | None:
        if value is None or not value.strip() or value.strip() == "0":
            return None
        try:
            return float(value)
        except ValueError:
            return value.strip()
