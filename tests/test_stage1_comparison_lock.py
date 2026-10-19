from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/build_stage1_comparison_lock.py"
SPEC = importlib.util.spec_from_file_location("build_stage1_lock", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_prelock_audit_rejects_extracted_bigearthnet_test(tmp_path: Path) -> None:
    data_root = tmp_path / "patches"
    (data_root / "sealed-patch").mkdir(parents=True)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "data_root": str(data_root),
                "patches": [{"patch_id": "sealed-patch", "split": "test"}],
            }
        )
    )

    with pytest.raises(PermissionError, match="after BigEarthNet sealed extraction"):
        MODULE.verify_bigearthnet_is_still_sealed(manifest_path)


def test_prelock_audit_accepts_unextracted_bigearthnet_test(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "data_root": str(tmp_path / "patches"),
                "patches": [{"patch_id": "sealed-patch", "split": "test"}],
            }
        )
    )

    audit = MODULE.verify_bigearthnet_is_still_sealed(manifest_path)

    assert audit["test_patch_count"] == 1
    assert audit["extracted_test_directory_count_before_lock"] == 0
