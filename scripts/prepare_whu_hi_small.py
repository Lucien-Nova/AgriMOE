#!/usr/bin/env python3
"""Create a deterministic, spatially separated WHU-Hi patch manifest."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from agrimoe.data import EnviRaster


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--train-count", type=int, default=32)
    parser.add_argument("--val-count", type=int, default=8)
    parser.add_argument("--test-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def find_scene_headers(scene_dir: Path) -> tuple[Path, Path]:
    image_headers = sorted(path for path in scene_dir.glob("*.hdr") if "_gt" not in path.stem)
    label_headers = sorted(scene_dir.glob("*_gt.hdr"))
    if len(image_headers) != 1 or len(label_headers) != 1:
        raise ValueError(
            f"expected one image and one label header in {scene_dir}, "
            f"found {len(image_headers)} and {len(label_headers)}"
        )
    return image_headers[0], label_headers[0]


def estimate_radiance_scale(
    raster: EnviRaster,
    coordinates: list[tuple[int, int]],
    patch_size: int,
) -> float:
    """Estimate one robust scene scale without loading the entire cube into RAM."""

    sample_count = min(64, len(coordinates))
    indices = np.linspace(0, len(coordinates) - 1, sample_count, dtype=int)
    sampled_values = []
    for index in indices:
        row, column = coordinates[int(index)]
        sampled_values.append(raster.read_window(row, column, patch_size, patch_size).reshape(-1))
    scale = float(np.quantile(np.concatenate(sampled_values), 0.995))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"invalid radiance scale estimated from scene: {scale}")
    return scale


def create_manifest(
    scene_dir: Path,
    output: Path,
    *,
    patch_size: int,
    split_counts: dict[str, int],
    seed: int,
) -> dict[str, object]:
    image_header, label_header = find_scene_headers(scene_dir)
    raster = EnviRaster(image_header)
    labels = EnviRaster(label_header)
    if (raster.header.lines, raster.header.samples) != (
        labels.header.lines,
        labels.header.samples,
    ):
        raise ValueError("image and label rasters have different spatial shapes")
    if patch_size <= 0 or patch_size > min(raster.header.lines, raster.header.samples):
        raise ValueError(f"invalid patch_size: {patch_size}")

    # Non-overlapping patches prevent two records from sharing source pixels.
    coordinates = [
        (row, column)
        for row in range(0, raster.header.lines - patch_size + 1, patch_size)
        for column in range(0, raster.header.samples - patch_size + 1, patch_size)
    ]
    radiance_scale = estimate_radiance_scale(raster, coordinates, patch_size)
    candidates: dict[str, list[dict[str, object]]] = {"train": [], "val": [], "test": []}
    label_histogram: Counter[int] = Counter()
    train_boundary = raster.header.samples * 0.6
    val_boundary = raster.header.samples * 0.8
    for row, column in coordinates:
        center_column = column + patch_size / 2
        split = "train" if center_column < train_boundary else "val"
        if center_column >= val_boundary:
            split = "test"
        label_patch = labels.read_window(row, column, patch_size, patch_size)[..., 0]
        labeled = label_patch[label_patch > 0]
        dominant_label = int(Counter(labeled.tolist()).most_common(1)[0][0]) if labeled.size else 0
        label_histogram.update(labeled.tolist())
        candidates[split].append(
            {
                "sample_id": f"{scene_dir.name}-{row:04d}-{column:04d}",
                "scene": scene_dir.name,
                "row": row,
                "column": column,
                "split": split,
                "dominant_label": dominant_label,
                "labeled_fraction": float((label_patch > 0).mean()),
            }
        )

    generator = random.Random(seed)
    patches = []
    for split, count in split_counts.items():
        generator.shuffle(candidates[split])
        if count > len(candidates[split]):
            raise ValueError(
                f"requested {count} {split} patches, only {len(candidates[split])} available"
            )
        patches.extend(candidates[split][:count])
    manifest: dict[str, object] = {
        "format_version": 1,
        "scene_root": str(scene_dir.resolve()),
        "scene": scene_dir.name,
        "image_header": image_header.name,
        "label_header": label_header.name,
        "shape_hwb": [raster.header.lines, raster.header.samples, raster.header.bands],
        "wavelength_range_nm": [
            raster.header.wavelengths[0],
            raster.header.wavelengths[-1],
        ],
        "patch_size": patch_size,
        "radiance_scale": radiance_scale,
        "split_strategy": "non-overlapping patches in spatial column bands 60/20/20",
        "seed": seed,
        "split_counts": split_counts,
        "scene_label_histogram": dict(sorted(label_histogram.items())),
        "patches": patches,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    args = parse_args()
    manifest = create_manifest(
        args.scene_dir,
        args.output,
        patch_size=args.patch_size,
        split_counts={
            "train": args.train_count,
            "val": args.val_count,
            "test": args.test_count,
        },
        seed=args.seed,
    )
    print(
        f"Prepared {manifest['scene']} with shape={manifest['shape_hwb']}, "
        f"splits={manifest['split_counts']}, scale={manifest['radiance_scale']:.6f}"
    )


if __name__ == "__main__":
    main()

