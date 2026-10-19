"""BigEarthNet-S2 patch loader with explicit band order and resolution alignment."""

from __future__ import annotations

import json
from pathlib import Path

import rasterio
import torch
import torch.nn.functional as functional
from torch.utils.data import Dataset

from .multimodal import UnifiedAgriSample

# Sentinel-2 central wavelengths in nanometers, ordered exactly like the manifest.
SENTINEL2_WAVELENGTHS_NM = {
    "B01": 443.0,
    "B02": 490.0,
    "B03": 560.0,
    "B04": 665.0,
    "B05": 705.0,
    "B06": 740.0,
    "B07": 783.0,
    "B08": 842.0,
    "B8A": 865.0,
    "B09": 945.0,
    "B11": 1610.0,
    "B12": 2190.0,
}

# Official BigEarthNet V2 19-class order used for deterministic multi-hot targets.
BIGEARTHNET_V2_CLASSES = (
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters",
)


class BigEarthNetMSIPatchDataset(Dataset):
    """Load selected BigEarthNet bands and resize them to one spatial grid."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        output_size: int = 120,
        reflectance_scale: float = 10000.0,
        include_derived_rgb: bool = False,
        label_index_path: str | Path | None = None,
    ) -> None:
        manifest = json.loads(Path(manifest_path).read_text())
        if split not in {"train", "val", "test", "all"}:
            raise ValueError(f"unknown split: {split}")
        if output_size <= 0 or reflectance_scale <= 0:
            raise ValueError("output_size and reflectance_scale must be positive")
        self.data_root = Path(manifest["data_root"])
        self.bands = tuple(manifest["bands"])
        if set(self.bands) != set(SENTINEL2_WAVELENGTHS_NM):
            raise ValueError(f"unexpected Sentinel-2 band set: {self.bands}")
        self.records = [
            record
            for record in manifest["patches"]
            if split == "all" or record["split"] == split
        ]
        self.output_size = output_size
        self.reflectance_scale = reflectance_scale
        self.include_derived_rgb = include_derived_rgb
        self.label_records = None
        if label_index_path is not None:
            label_index = json.loads(Path(label_index_path).read_text())
            if tuple(label_index["classes"]) != BIGEARTHNET_V2_CLASSES:
                raise ValueError("BigEarthNet label class order does not match V2")
            self.label_records = label_index["records"]
        self.wavelengths = torch.tensor(
            [SENTINEL2_WAVELENGTHS_NM[band] for band in self.bands],
            dtype=torch.float32,
        )
        if not self.records:
            raise ValueError(f"manifest contains no {split} patches")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> UnifiedAgriSample:
        record = self.records[index]
        patch_id = record["patch_id"]
        aligned_bands = []
        for band in self.bands:
            path = self.data_root / patch_id / f"{patch_id}_{band}.tif"
            if not path.is_file():
                raise FileNotFoundError(f"BigEarthNet band file not found: {path}")
            with rasterio.open(path) as source:
                band_tensor = torch.from_numpy(source.read(1).copy()).float()[None, None]
            # Bilinear alignment is deterministic and avoids nearest-neighbor block artifacts.
            if band_tensor.shape[-2:] != (self.output_size, self.output_size):
                band_tensor = functional.interpolate(
                    band_tensor,
                    size=(self.output_size, self.output_size),
                    mode="bilinear",
                    align_corners=False,
                )
            aligned_bands.append(band_tensor[0, 0])
        msi = torch.stack(aligned_bands)
        msi = (msi / self.reflectance_scale).clamp_(0.0, 1.0)
        rgb = None
        pair_id = None
        if self.include_derived_rgb:
            # Sentinel-2 true color uses red/green/blue in B04/B03/B02 order.
            # The RGB view and 12-band MSI share every source pixel, so this is a valid pair.
            band_indices = {band: index for index, band in enumerate(self.bands)}
            rgb = msi[[band_indices["B04"], band_indices["B03"], band_indices["B02"]]]
            pair_id = f"sentinel2-derived:{patch_id}"
        target = None
        metadata = {"tile": record["tile"], "split": record["split"]}
        if self.label_records is not None:
            if patch_id not in self.label_records:
                raise KeyError(f"BigEarthNet label index contains no patch: {patch_id}")
            label_record = self.label_records[patch_id]
            class_lookup = {name: index for index, name in enumerate(BIGEARTHNET_V2_CLASSES)}
            target = torch.zeros(len(BIGEARTHNET_V2_CLASSES), dtype=torch.float32)
            for label in label_record["labels"]:
                target[class_lookup[label]] = 1.0
            metadata.update(label_record)
        return UnifiedAgriSample(
            sample_id=patch_id,
            rgb=rgb,
            msi=msi,
            wavelengths={"msi": self.wavelengths},
            sensor_id="Sentinel-2-MSI-L2A",
            scale_id=record["tile"],
            pair_id=pair_id,
            target=target,
            metadata=metadata,
        )
