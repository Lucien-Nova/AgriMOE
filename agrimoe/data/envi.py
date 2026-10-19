"""Minimal ENVI reader for memory-efficient hyperspectral patch access."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .multimodal import UnifiedAgriSample

# ENVI data type identifiers are part of the file format specification. Keeping the
# mapping local avoids a heavy GDAL dependency for simple BSQ/BIL/BIP array access.
ENVI_DTYPES = {
    1: np.dtype("u1"),
    2: np.dtype("i2"),
    3: np.dtype("i4"),
    4: np.dtype("f4"),
    5: np.dtype("f8"),
    12: np.dtype("u2"),
    13: np.dtype("u4"),
    14: np.dtype("i8"),
    15: np.dtype("u8"),
}


def parse_envi_header(path: str | Path) -> dict[str, Any]:
    """Parse scalar and brace-delimited fields from an ENVI header."""

    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if not text.lstrip().upper().startswith("ENVI"):
        raise ValueError(f"not an ENVI header: {path}")
    fields: dict[str, Any] = {}
    # A value may span many lines inside braces (notably the wavelength vector).
    pattern = re.compile(r"^\s*([^=\n]+?)\s*=\s*(\{.*?\}|[^\n]+)", re.MULTILINE | re.DOTALL)
    for match in pattern.finditer(text):
        key = match.group(1).strip().lower()
        raw_value = match.group(2).strip()
        if raw_value.startswith("{"):
            fields[key] = [item.strip() for item in raw_value[1:-1].split(",") if item.strip()]
        else:
            fields[key] = raw_value
    return fields


@dataclass(frozen=True)
class EnviHeader:
    """Typed subset of ENVI metadata required to interpret a raster."""

    samples: int
    lines: int
    bands: int
    header_offset: int
    data_type: int
    interleave: str
    byte_order: int
    wavelengths: tuple[float, ...]

    @classmethod
    def from_file(cls, path: str | Path) -> EnviHeader:
        fields = parse_envi_header(path)
        required = ("samples", "lines", "bands", "data type", "interleave")
        missing = [key for key in required if key not in fields]
        if missing:
            raise ValueError(f"missing ENVI header fields: {missing}")
        wavelengths = tuple(float(value) for value in fields.get("wavelength", []))
        header = cls(
            samples=int(fields["samples"]),
            lines=int(fields["lines"]),
            bands=int(fields["bands"]),
            header_offset=int(fields.get("header offset", 0)),
            data_type=int(fields["data type"]),
            interleave=str(fields["interleave"]).lower(),
            byte_order=int(fields.get("byte order", 0)),
            wavelengths=wavelengths,
        )
        if header.data_type not in ENVI_DTYPES:
            raise ValueError(f"unsupported ENVI data type: {header.data_type}")
        if header.interleave not in {"bsq", "bil", "bip"}:
            raise ValueError(f"unsupported ENVI interleave: {header.interleave}")
        if wavelengths and len(wavelengths) != header.bands:
            raise ValueError(
                f"wavelength count {len(wavelengths)} does not match bands {header.bands}"
            )
        return header

    @property
    def numpy_dtype(self) -> np.dtype:
        # ENVI byte order 0 is little endian and 1 is big endian.
        byte_order = "<" if self.byte_order == 0 else ">"
        return ENVI_DTYPES[self.data_type].newbyteorder(byte_order)


class EnviRaster:
    """Read ENVI windows lazily through NumPy memory mapping."""

    def __init__(self, header_path: str | Path, data_path: str | Path | None = None) -> None:
        self.header_path = Path(header_path)
        self.data_path = (
            Path(data_path) if data_path is not None else self.header_path.with_suffix(".bsq")
        )
        self.header = EnviHeader.from_file(self.header_path)
        if not self.data_path.is_file():
            raise FileNotFoundError(f"ENVI raster data not found: {self.data_path}")
        expected_bytes = (
            self.header.header_offset
            + self.header.lines
            * self.header.samples
            * self.header.bands
            * self.header.numpy_dtype.itemsize
        )
        if self.data_path.stat().st_size != expected_bytes:
            raise ValueError(
                f"ENVI byte-size mismatch for {self.data_path}: "
                f"expected {expected_bytes}, got {self.data_path.stat().st_size}"
            )
        self._array: np.memmap | None = None

    def _open(self) -> np.memmap:
        if self._array is None:
            # Shape follows on-disk interleave; read_window converts every format to HWC.
            shapes = {
                "bsq": (self.header.bands, self.header.lines, self.header.samples),
                "bil": (self.header.lines, self.header.bands, self.header.samples),
                "bip": (self.header.lines, self.header.samples, self.header.bands),
            }
            self._array = np.memmap(
                self.data_path,
                dtype=self.header.numpy_dtype,
                mode="r",
                offset=self.header.header_offset,
                shape=shapes[self.header.interleave],
            )
        return self._array

    def read_window(self, row: int, column: int, height: int, width: int) -> np.ndarray:
        """Return one copied window in `[height, width, bands]` order."""

        if min(row, column, height, width) < 0 or height == 0 or width == 0:
            raise ValueError("window coordinates and dimensions must be non-negative")
        if row + height > self.header.lines or column + width > self.header.samples:
            raise ValueError("requested ENVI window exceeds raster bounds")
        array = self._open()
        if self.header.interleave == "bsq":
            window = array[:, row : row + height, column : column + width].transpose(1, 2, 0)
        elif self.header.interleave == "bil":
            window = array[row : row + height, :, column : column + width].transpose(0, 2, 1)
        else:
            window = array[row : row + height, column : column + width, :]
        # Copy detaches the tensor from the read-only memmap and permits augmentation safely.
        return np.array(window, copy=True)


class WHUHiPatchDataset(Dataset):
    """Load fixed WHU-Hi HSI patches described by a generated JSON manifest."""

    def __init__(self, manifest_path: str | Path, split: str) -> None:
        manifest = json.loads(Path(manifest_path).read_text())
        if split not in {"train", "val", "test"}:
            raise ValueError(f"unknown split: {split}")
        self.manifest_path = Path(manifest_path)
        self.scene_root = Path(manifest["scene_root"])
        self.raster = EnviRaster(self.scene_root / manifest["image_header"])
        self.label_raster = EnviRaster(self.scene_root / manifest["label_header"])
        self.patch_size = int(manifest["patch_size"])
        self.radiance_scale = float(manifest["radiance_scale"])
        self.records = [record for record in manifest["patches"] if record["split"] == split]
        self.wavelengths = torch.tensor(self.raster.header.wavelengths, dtype=torch.float32)
        if not self.records:
            raise ValueError(f"manifest contains no {split} patches")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> UnifiedAgriSample:
        record = self.records[index]
        row, column = int(record["row"]), int(record["column"])
        cube = self.raster.read_window(row, column, self.patch_size, self.patch_size)
        labels = self.label_raster.read_window(
            row, column, self.patch_size, self.patch_size
        )[..., 0]
        # One scene-level scalar preserves relative spectral shape better than per-band scaling.
        cube_tensor = torch.from_numpy(cube).permute(2, 0, 1).float()
        cube_tensor = (cube_tensor / self.radiance_scale).clamp_(0.0, 1.0)
        return UnifiedAgriSample(
            sample_id=record["sample_id"],
            hsi=cube_tensor,
            wavelengths={"hsi": self.wavelengths},
            sensor_id="Headwall-Nano-Hyperspec",
            scale_id=record["scene"],
            target=torch.from_numpy(np.array(labels, copy=True)).long(),
            metadata={
                "row": row,
                "column": column,
                "dominant_label": int(record["dominant_label"]),
                "labeled_fraction": float(record["labeled_fraction"]),
            },
        )
