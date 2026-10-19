#!/usr/bin/env python3
"""Validate and seal the reserved BigEarthNet UFT spectral Holdout without model forward."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image


BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserved-manifest", type=Path, required=True)
    parser.add_argument("--extracted-root", type=Path, required=True)
    parser.add_argument("--archive-part", type=Path, action="append", required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    if args.output_manifest.exists() or args.output_report.exists():
        raise FileExistsError("refusing to overwrite sealed UFT Holdout artifacts")
    reserved = json.loads(args.reserved_manifest.read_text())
    if reserved.get("status") != "identity_reserved_no_model_forward":
        raise ValueError("Holdout input is not the reserved no-forward manifest")

    sealed_records = []
    observed_files: set[Path] = set()
    shape_counts: dict[str, int] = {}
    for record in reserved["records"]:
        patch_id = str(record["patch_id"])
        patch_root = args.extracted_root / patch_id
        band_records = []
        for band in BANDS:
            path = patch_root / f"{patch_id}_{band}.tif"
            if not path.is_file():
                raise FileNotFoundError(path)
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                mode = image.mode
            if width <= 0 or height <= 0:
                raise ValueError(f"invalid raster shape: {path}")
            relative_path = path.relative_to(args.extracted_root)
            observed_files.add(relative_path)
            shape_key = f"{width}x{height}"
            shape_counts[shape_key] = shape_counts.get(shape_key, 0) + 1
            band_records.append(
                {
                    "band": band,
                    "relative_path": str(relative_path),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                    "width": width,
                    "height": height,
                    "mode": mode,
                }
            )
        sealed_records.append({**record, "extraction_status": "sealed", "bands": band_records})

    disk_files = {
        path.relative_to(args.extracted_root)
        for path in args.extracted_root.rglob("*.tif")
        if path.is_file()
    }
    if disk_files != observed_files:
        raise ValueError(
            f"extracted Holdout file set mismatch: expected={len(observed_files)} disk={len(disk_files)}"
        )

    sealed = {
        "format_version": 1,
        "name": reserved["name"],
        "status": "SEALED_NO_MODEL_FORWARD",
        "record_count": len(sealed_records),
        "band_count_per_patch": len(BANDS),
        "selection_namespace": reserved["selection_namespace"],
        "selection_seed": reserved["selection_seed"],
        "reserved_manifest": str(args.reserved_manifest.resolve()),
        "reserved_manifest_sha256": sha256_file(args.reserved_manifest),
        "extracted_root": str(args.extracted_root.resolve()),
        "archive_parts": [
            {
                "path": str(path.resolve()),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in args.archive_part
        ],
        "records": sealed_records,
    }
    write_json(args.output_manifest, sealed)
    report = {
        "format_version": 1,
        "scope": "UFT spectral Holdout extraction/readability/hash audit; no model outputs",
        "sealed_manifest": str(args.output_manifest.resolve()),
        "sealed_manifest_sha256": sha256_file(args.output_manifest),
        "patch_count": len(sealed_records),
        "raster_count": len(observed_files),
        "shape_counts": shape_counts,
        "unique_patch_count": len({record["patch_id"] for record in sealed_records}),
        "all_twelve_bands_present": all(len(record["bands"]) == 12 for record in sealed_records),
        "formal_or_test_forward_count": 0,
        "passed": len(sealed_records) == reserved["record_count"]
        and len(observed_files) == reserved["record_count"] * 12,
    }
    write_json(args.output_report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
