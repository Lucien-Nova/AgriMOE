import csv
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin

from agrimoe.data import MultimodalCollator, SickleTemporalDataset


def _write_npz_acquisition(root: Path, sensor: str, sample_id: str, stamp: str) -> None:
    directory = root / "images" / sensor / "npy" / sample_id
    directory.mkdir(parents=True, exist_ok=True)
    if sensor == "S2":
        arrays = {
            band: np.full((4, 4), 2_000, dtype=np.float32)
            for band in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12")
        }
        arrays["SCL"] = np.full((4, 4), 4, dtype=np.float32)
        arrays["MSK_CLDPRB"] = np.zeros((4, 4), dtype=np.float32)
        name = f"{stamp}T000000_T44PLS.npz"
    elif sensor == "L8":
        arrays = {
            band: np.full((3, 3), 20_000, dtype=np.float32)
            for band in ("SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7")
        }
        arrays["QA_PIXEL"] = np.zeros((3, 3), dtype=np.float32)
        name = f"LC08_142053_{stamp}.npz"
    else:
        arrays = {
            "VV": np.full((4, 4), -10.0, dtype=np.float32),
            "VH": np.full((4, 4), -15.0, dtype=np.float32),
        }
        name = f"S1A_IW_GRDH_{stamp}T000000_fixture.npz"
    np.savez(directory / name, **arrays)


def _write_fixture(root: Path) -> None:
    with (root / "sickle_dataset_tabular.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("UNIQUE_ID", "CROP", "YIELD", "SPLIT"))
        writer.writeheader()
        writer.writerow({"UNIQUE_ID": "100", "CROP": "Paddy", "YIELD": "1200", "SPLIT": "train"})
    for sensor in ("S1", "S2", "L8"):
        _write_npz_acquisition(root, sensor, "100", "20200101")
        _write_npz_acquisition(root, sensor, "100", "20200201")
    mask_dir = root / "masks" / "10m"
    mask_dir.mkdir(parents=True)
    with rasterio.open(
        mask_dir / "100.tif",
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=6,
        dtype="float32",
        transform=from_origin(0, 4, 1, 1),
    ) as destination:
        destination.write(np.ones((6, 4, 4), dtype=np.float32))


def test_sickle_loads_padded_multisensor_time_series(tmp_path: Path) -> None:
    _write_fixture(tmp_path)

    sample = SickleTemporalDataset(tmp_path, "train", output_size=4, max_acquisitions=3)[0]

    assert sample.sensor_data["S1"].shape == (3, 2, 4, 4)
    assert sample.sensor_data["S2"].shape == (3, 12, 4, 4)
    assert sample.sensor_data["L8"].shape == (3, 7, 4, 4)
    assert sample.time_masks["S2"].tolist() == [True, True, False]
    assert sample.dates["S2"][0].isoformat() == "2020-01-01"
    assert sample.target["crop"] == "Paddy"
    assert sample.target["mask_layers"].shape == (6, 4, 4)


def test_sickle_optical_acquisition_enters_multimodal_contract(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    temporal = SickleTemporalDataset(
        tmp_path, "train", sensors=("S2",), output_size=4, max_acquisitions=2
    )[0]

    optical = temporal.to_unified("S2")
    batch = MultimodalCollator()([optical])

    assert optical.msi.shape == (12, 4, 4)
    assert optical.wavelengths["msi"].shape == (12,)
    assert batch.modality_mask.tolist() == [[False, True, False]]
    assert torch.isfinite(batch.modalities["msi"]).all()


def test_sickle_rejects_radar_as_dofa_optical_input(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    temporal = SickleTemporalDataset(
        tmp_path, "train", sensors=("S1",), output_size=4, max_acquisitions=2
    )[0]

    try:
        temporal.to_unified("S1")
    except ValueError as error:
        assert "not an optical sensor" in str(error)
    else:
        raise AssertionError("Sentinel-1 must not be mislabeled as optical MSI")


def test_sickle_aligns_discrete_mask_layers_to_output_grid(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    mask_path = tmp_path / "masks" / "10m" / "100.tif"
    with rasterio.open(
        mask_path,
        "w",
        driver="GTiff",
        height=5,
        width=6,
        count=6,
        dtype="float32",
        transform=from_origin(0, 5, 1, 1),
    ) as destination:
        destination.write(np.full((6, 5, 6), 7, dtype=np.float32))

    sample = SickleTemporalDataset(
        tmp_path, "train", sensors=("S2",), output_size=4, max_acquisitions=2
    )[0]

    assert sample.target["mask_layers"].shape == (6, 4, 4)
    assert torch.equal(sample.target["mask_layers"], torch.full((6, 4, 4), 7.0))
