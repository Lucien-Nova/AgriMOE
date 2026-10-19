from pathlib import Path

import numpy as np
from scipy.io import savemat

from scripts.prepare_external_hsi_spatial_protocol import SCENES, build_protocol, coordinate_split


def test_coordinate_split_is_deterministic_and_label_independent() -> None:
    first = coordinate_split("salinas", 17, 2, 3)
    second = coordinate_split("salinas", 17, 2, 3)

    assert first == second
    assert first in {"train", "development", "formal_test"}


def test_spatial_protocol_has_disjoint_guarded_patches(tmp_path: Path, monkeypatch) -> None:
    cube = np.arange(96 * 96 * 3, dtype=np.int16).reshape(96, 96, 3)
    labels = np.ones((96, 96), dtype=np.uint8)
    savemat(tmp_path / "Salinas_corrected.mat", {"salinas_corrected": cube})
    savemat(tmp_path / "Salinas_gt.mat", {"salinas_gt": labels})
    monkeypatch.setitem(SCENES["salinas"], "expected_shape", cube.shape)

    manifest, audit = build_protocol(
        scene="salinas",
        source_dir=tmp_path,
        seed=0,
        patch_size=8,
        guard_width=4,
        block_size=24,
    )

    all_records = [record for records in manifest["splits"].values() for record in records]
    assert audit["passed"] is True
    assert len({record["sample_id"] for record in all_records}) == len(all_records)
    assert manifest["minimum_cross_split_separation_pixels"] == 8
    assert manifest["spectral_axis"]["physical_wavelengths_available"] is False
