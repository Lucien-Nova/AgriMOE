#!/usr/bin/env python3
"""Audit extracted Stage 1 BigEarthNet train/development files without opening sealed test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agrimoe.data import SENTINEL2_WAVELENGTHS_NM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    data_root = Path(manifest["data_root"])
    expected_counts = {"train": 0, "val": 0}
    missing_files = []
    nonempty_files = 0
    sealed_test_directories_present = []
    for record in manifest["patches"]:
        patch_id = record["patch_id"]
        split = record["split"]
        patch_dir = data_root / patch_id
        if split == "test":
            if patch_dir.exists():
                sealed_test_directories_present.append(str(patch_dir))
            continue
        expected_counts[split] += len(SENTINEL2_WAVELENGTHS_NM)
        for band in SENTINEL2_WAVELENGTHS_NM:
            path = patch_dir / f"{patch_id}_{band}.tif"
            if not path.is_file():
                missing_files.append(str(path))
            elif path.stat().st_size > 0:
                nonempty_files += 1

    expected_file_count = sum(expected_counts.values())
    actual_tif_count = sum(1 for _ in data_root.rglob("*.tif"))
    checks = {
        "all_train_and_development_files_present": not missing_files,
        "all_expected_files_are_nonempty": nonempty_files == expected_file_count,
        "actual_tif_count_matches_expected": actual_tif_count == expected_file_count,
        "sealed_test_remains_unextracted": not sealed_test_directories_present,
    }
    audit = {
        "format_version": 1,
        "protocol": "stage1-bigearthnet-formal-extraction-v1",
        "checks": checks,
        "passed": all(checks.values()),
        "expected_files_by_split": expected_counts,
        "expected_file_count": expected_file_count,
        "actual_tif_count": actual_tif_count,
        "missing_file_count": len(missing_files),
        "missing_file_examples": missing_files[:20],
        "sealed_test_directory_count": len(sealed_test_directories_present),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    if not audit["passed"]:
        raise RuntimeError("BigEarthNet Stage 1 extraction audit failed")


if __name__ == "__main__":
    main()
