from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/audit_stage1_bigearthnet_sealed_extraction.py"
)
SPEC = importlib.util.spec_from_file_location("audit_sealed_extraction", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def make_manifest(data_root: Path) -> dict[str, object]:
    return {
        "data_root": str(data_root),
        "bands": ["B01", "B02"],
        "patches": [
            {"patch_id": "patch-1", "tile": "tile-1", "split": "test"},
        ],
    }


def test_sealed_extraction_requires_every_registered_band(tmp_path: Path) -> None:
    patch_dir = tmp_path / "patch-1"
    patch_dir.mkdir()
    (patch_dir / "patch-1_B01.tif").write_bytes(b"data")

    with pytest.raises(RuntimeError, match="audit failed"):
        MODULE.audit_extraction(make_manifest(tmp_path))


def test_sealed_extraction_accepts_exact_nonempty_files(tmp_path: Path) -> None:
    patch_dir = tmp_path / "patch-1"
    patch_dir.mkdir()
    (patch_dir / "patch-1_B01.tif").write_bytes(b"first")
    (patch_dir / "patch-1_B02.tif").write_bytes(b"second")

    audit = MODULE.audit_extraction(make_manifest(tmp_path))

    assert audit["passed"] is True
    assert audit["observed_file_count"] == 2
