#!/usr/bin/env python3
"""Create leakage-resistant spatial protocols for external agricultural HSI scenes."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

SCENES = {
    "salinas": {
        "data_name": "Salinas_corrected.mat",
        "label_name": "Salinas_gt.mat",
        "data_key": "salinas_corrected",
        "label_key": "salinas_gt",
        "expected_shape": (512, 217, 204),
        "block_size": 64,
    },
    "indian-pines": {
        "data_name": "Indian_pines_corrected.mat",
        "label_name": "Indian_pines_gt.mat",
        "data_key": "indian_pines_corrected",
        "label_key": "indian_pines_gt",
        "expected_shape": (145, 145, 200),
        "block_size": 48,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=tuple(SCENES), required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--guard-width", type=int, default=8)
    parser.add_argument("--block-size", type=int)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def coordinate_split(scene: str, seed: int, block_row: int, block_column: int) -> str:
    """Assign a macroblock without consulting image values or labels."""

    key = f"{scene}:{seed}:{block_row}:{block_column}".encode()
    fraction = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
    if fraction < 0.6:
        return "train"
    if fraction < 0.8:
        return "development"
    return "formal_test"


def source_metadata(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def label_histogram(labels: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(labels[labels > 0], return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


def build_protocol(
    scene: str,
    source_dir: Path,
    seed: int,
    patch_size: int,
    guard_width: int,
    block_size: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    specification = SCENES[scene]
    block_size = int(block_size or specification["block_size"])
    if patch_size <= 0 or guard_width <= 0 or block_size <= 0:
        raise ValueError("patch size, guard width, and block size must be positive")
    interior_size = block_size - 2 * guard_width
    if interior_size < patch_size or interior_size % patch_size:
        raise ValueError("guarded block interior must be a positive multiple of patch size")

    data_path = source_dir / str(specification["data_name"])
    label_path = source_dir / str(specification["label_name"])
    data = loadmat(data_path)[str(specification["data_key"])]
    labels = loadmat(label_path)[str(specification["label_key"])]
    expected_shape = tuple(specification["expected_shape"])
    if data.shape != expected_shape:
        raise ValueError(f"unexpected {scene} cube shape: {data.shape}")
    if labels.shape != expected_shape[:2]:
        raise ValueError(f"unexpected {scene} label shape: {labels.shape}")
    if not np.isfinite(data).all():
        raise ValueError(f"{scene} cube contains NaN or Inf")

    height, width, bands = data.shape
    split_records: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "development": [],
        "formal_test": [],
    }
    split_pixel_labels: dict[str, list[np.ndarray]] = {name: [] for name in split_records}
    block_counts: Counter[str] = Counter()
    for row in range(0, height - block_size + 1, block_size):
        for column in range(0, width - block_size + 1, block_size):
            split = coordinate_split(scene, seed, row // block_size, column // block_size)
            block_counts[split] += 1
            interior_row = row + guard_width
            interior_column = column + guard_width
            interior_labels = labels[
                interior_row : interior_row + interior_size,
                interior_column : interior_column + interior_size,
            ]
            split_pixel_labels[split].append(interior_labels)
            for patch_row in range(interior_row, interior_row + interior_size, patch_size):
                for patch_column in range(
                    interior_column, interior_column + interior_size, patch_size
                ):
                    patch_labels = labels[
                        patch_row : patch_row + patch_size,
                        patch_column : patch_column + patch_size,
                    ]
                    histogram = label_histogram(patch_labels)
                    split_records[split].append(
                        {
                            "sample_id": (
                                f"{scene}-{patch_row:04d}-{patch_column:04d}"
                            ),
                            "row": patch_row,
                            "column": patch_column,
                            "height": patch_size,
                            "width": patch_size,
                            "labeled_fraction": float(
                                np.count_nonzero(patch_labels) / patch_labels.size
                            ),
                            "label_histogram": histogram,
                        }
                    )

    if any(not records for records in split_records.values()):
        raise ValueError("coordinate hash produced an empty split")
    split_histograms = {
        split: label_histogram(np.concatenate([part.reshape(-1) for part in parts]))
        for split, parts in split_pixel_labels.items()
    }
    split_sample_ids = {
        split: {record["sample_id"] for record in records}
        for split, records in split_records.items()
    }
    checks = {
        "source_shapes_match": data.shape[:2] == labels.shape,
        "all_values_are_finite": bool(np.isfinite(data).all()),
        "all_splits_nonempty": all(split_records.values()),
        "sample_ids_are_disjoint": not (
            split_sample_ids["train"] & split_sample_ids["development"]
            or split_sample_ids["train"] & split_sample_ids["formal_test"]
            or split_sample_ids["development"] & split_sample_ids["formal_test"]
        ),
        "patches_are_non_overlapping": len(set().union(*split_sample_ids.values()))
        == sum(len(records) for records in split_records.values()),
        "cross_split_guard_pixels": 2 * guard_width,
    }
    if not all(value is True or key == "cross_split_guard_pixels" for key, value in checks.items()):
        raise RuntimeError(f"spatial protocol audit failed: {checks}")

    manifest = {
        "format_version": 1,
        "protocol": "external-hsi-spatial-block-v1",
        "scene": scene,
        "scope": (
            "encoder-independent probe splits; formal_test must not be used for model "
            "selection or Stage 1 training"
        ),
        "seed": seed,
        "split_assignment": (
            "SHA-256 coordinate hash with 60/20/20 thresholds; labels are used only "
            "for post-assignment coverage audit"
        ),
        "shape_hwb": [height, width, bands],
        "dtype": str(data.dtype),
        "data_key": specification["data_key"],
        "label_key": specification["label_key"],
        "patch_size": patch_size,
        "macroblock_size": block_size,
        "guard_width_per_block_edge": guard_width,
        "minimum_cross_split_separation_pixels": 2 * guard_width,
        "spectral_axis": {
            "band_count": bands,
            "physical_wavelengths_available": False,
            "representation": "official corrected-band index",
            "restriction": (
                "Do not claim wavelength-alignment results until an authoritative AVIRIS "
                "wavelength table is separately hashed and attached."
            ),
        },
        "sources": {
            "cube": source_metadata(data_path),
            "labels": source_metadata(label_path),
        },
        "block_counts": dict(block_counts),
        "split_counts": {split: len(records) for split, records in split_records.items()},
        "split_label_histograms": split_histograms,
        "splits": split_records,
    }
    audit = {
        "format_version": 1,
        "scene": scene,
        "checks": checks,
        "passed": all(
            value is True or (key == "cross_split_guard_pixels" and value >= patch_size)
            for key, value in checks.items()
        ),
        "block_counts": dict(block_counts),
        "split_counts": manifest["split_counts"],
        "split_label_histograms": split_histograms,
    }
    return manifest, audit


def main() -> None:
    args = parse_args()
    manifest, audit = build_protocol(
        scene=args.scene,
        source_dir=args.source_dir,
        seed=args.seed,
        patch_size=args.patch_size,
        guard_width=args.guard_width,
        block_size=args.block_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    args.audit_output.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
