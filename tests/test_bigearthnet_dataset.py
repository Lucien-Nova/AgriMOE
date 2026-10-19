import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

from agrimoe.data import (
    BIGEARTHNET_V2_CLASSES,
    SENTINEL2_WAVELENGTHS_NM,
    BigEarthNetMSIPatchDataset,
)


def write_band(path: Path, value: int, size: int) -> None:
    """Write a small single-band GeoTIFF fixture at a chosen source resolution."""

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="uint16",
        transform=Affine.identity(),
    ) as destination:
        destination.write(np.full((size, size), value, dtype=np.uint16), 1)


def test_bigearthnet_loader_aligns_all_twelve_bands(tmp_path: Path) -> None:
    patch_id = "S2A_TEST_T33TWM_00_00"
    patch_dir = tmp_path / patch_id
    patch_dir.mkdir()
    bands = tuple(SENTINEL2_WAVELENGTHS_NM)
    for index, band in enumerate(bands):
        source_size = (20, 60, 120)[index % 3]
        write_band(patch_dir / f"{patch_id}_{band}.tif", 1000 + index, source_size)
    manifest = {
        "data_root": str(tmp_path),
        "bands": list(bands),
        "patches": [{"patch_id": patch_id, "split": "train", "tile": "T33TWM"}],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    sample = BigEarthNetMSIPatchDataset(manifest_path, "train")[0]
    assert sample.msi.shape == (12, 120, 120)
    assert sample.wavelengths["msi"].tolist() == list(SENTINEL2_WAVELENGTHS_NM.values())
    assert sample.msi.min() >= 0
    assert sample.msi.max() <= 1
    assert sample.scale_id == "T33TWM"


def test_bigearthnet_loader_builds_pixel_aligned_rgb_msi_pair(tmp_path: Path) -> None:
    patch_id = "S2A_TEST_T33TWM_01_01"
    patch_dir = tmp_path / patch_id
    patch_dir.mkdir()
    bands = tuple(SENTINEL2_WAVELENGTHS_NM)
    values = {band: 1000 + index * 100 for index, band in enumerate(bands)}
    for band in bands:
        write_band(patch_dir / f"{patch_id}_{band}.tif", values[band], 20)
    manifest = {
        "data_root": str(tmp_path),
        "bands": list(bands),
        "patches": [{"patch_id": patch_id, "split": "train", "tile": "T33TWM"}],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    sample = BigEarthNetMSIPatchDataset(
        manifest_path,
        "train",
        include_derived_rgb=True,
    )[0]
    band_indices = {band: index for index, band in enumerate(bands)}
    # RGB channel order must be red/green/blue and values must come from the MSI tensor.
    assert sample.rgb is not None
    assert sample.rgb.shape == (3, 120, 120)
    assert sample.rgb.equal(
        sample.msi[
            [band_indices["B04"], band_indices["B03"], band_indices["B02"]]
        ]
    )
    assert sample.pair_id == f"sentinel2-derived:{patch_id}"


def test_bigearthnet_loader_attaches_official_multilabel_target(tmp_path: Path) -> None:
    patch_id = "S2A_TEST_T33TWM_02_02"
    patch_dir = tmp_path / patch_id
    patch_dir.mkdir()
    bands = tuple(SENTINEL2_WAVELENGTHS_NM)
    for band in bands:
        write_band(patch_dir / f"{patch_id}_{band}.tif", 1000, 20)
    manifest = {
        "data_root": str(tmp_path),
        "bands": list(bands),
        "patches": [{"patch_id": patch_id, "split": "train", "tile": "T33TWM"}],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    label_index = {
        "classes": list(BIGEARTHNET_V2_CLASSES),
        "records": {
            patch_id: {
                "labels": ["Arable land", "Pastures"],
                "official_split": "train",
                "country": "Austria",
                "contains_seasonal_snow": False,
                "contains_cloud_or_shadow": False,
            }
        },
    }
    label_path = tmp_path / "labels.json"
    label_path.write_text(json.dumps(label_index))

    sample = BigEarthNetMSIPatchDataset(
        manifest_path,
        "train",
        label_index_path=label_path,
    )[0]
    assert sample.target.sum().item() == 2
    assert sample.target[BIGEARTHNET_V2_CLASSES.index("Arable land")].item() == 1
    assert sample.metadata["official_split"] == "train"
