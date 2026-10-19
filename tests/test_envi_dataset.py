import json
from pathlib import Path

import numpy as np
import pytest

from agrimoe.data import EnviRaster, WHUHiPatchDataset
from scripts.prepare_whu_hi_small import create_manifest


def write_envi(path: Path, array: np.ndarray, data_type: int, wavelengths=None) -> Path:
    """Write a tiny BSQ fixture in the same layout used by WHU-Hi."""

    if array.ndim == 2:
        array = array[..., None]
    lines, samples, bands = array.shape
    data_path = path.with_suffix(".bsq")
    array.transpose(2, 0, 1).tofile(data_path)
    wavelength_field = ""
    if wavelengths is not None:
        wavelength_field = "wavelength = {" + ", ".join(map(str, wavelengths)) + "}\n"
    path.write_text(
        "ENVI\n"
        f"samples = {samples}\nlines = {lines}\nbands = {bands}\n"
        "header offset = 0\ninterleave = bsq\nbyte order = 0\n"
        f"data type = {data_type}\n{wavelength_field}"
    )
    return path


def test_envi_raster_reads_bsq_window_and_wavelengths(tmp_path: Path) -> None:
    cube = np.arange(8 * 8 * 4, dtype=np.float32).reshape(8, 8, 4)
    header = write_envi(tmp_path / "scene.hdr", cube, 4, [400, 500, 600, 700])
    raster = EnviRaster(header)

    np.testing.assert_array_equal(raster.read_window(2, 3, 2, 3), cube[2:4, 3:6])
    assert raster.header.wavelengths == (400.0, 500.0, 600.0, 700.0)


def test_envi_raster_rejects_truncated_data(tmp_path: Path) -> None:
    cube = np.zeros((4, 4, 2), dtype=np.float32)
    header = write_envi(tmp_path / "scene.hdr", cube, 4, [400, 500])
    header.with_suffix(".bsq").write_bytes(b"short")
    with pytest.raises(ValueError, match="byte-size mismatch"):
        EnviRaster(header)


def test_manifest_has_spatially_disjoint_splits_and_loads_samples(tmp_path: Path) -> None:
    scene = tmp_path / "WHU-Hi-Tiny"
    scene.mkdir()
    cube = np.linspace(0.1, 5.0, 24 * 24 * 6, dtype=np.float32).reshape(24, 24, 6)
    labels = np.ones((24, 24), dtype=np.uint8)
    write_envi(scene / "WHU-Hi-Tiny.hdr", cube, 4, range(400, 1000, 100))
    write_envi(scene / "WHU-Hi-Tiny_gt.hdr", labels, 1)
    manifest_path = tmp_path / "manifest.json"
    create_manifest(
        scene,
        manifest_path,
        patch_size=4,
        split_counts={"train": 3, "val": 2, "test": 2},
        seed=3,
    )
    manifest = json.loads(manifest_path.read_text())
    columns = {
        split: {record["column"] for record in manifest["patches"] if record["split"] == split}
        for split in ("train", "val", "test")
    }
    assert max(columns["train"]) < min(columns["val"])
    assert max(columns["val"]) < min(columns["test"])

    sample = WHUHiPatchDataset(manifest_path, "train")[0]
    assert sample.hsi.shape == (6, 4, 4)
    assert sample.wavelengths["hsi"].shape == (6,)
    assert sample.hsi.isfinite().all()
    assert sample.target.shape == (4, 4)

