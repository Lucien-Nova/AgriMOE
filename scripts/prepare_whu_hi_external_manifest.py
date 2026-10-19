#!/usr/bin/env python3
"""Pre-register a balanced, non-overlapping WHU-Hi HongHu external HSI gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from agrimoe.data import EnviRaster

# These IDs and names follow the official WHU-Hi HongHu ground-truth legend.
TARGET_CLASSES = {
    4: "Cotton",
    6: "Rape",
    7: "Chinese cabbage",
    13: "Small Brassica chinensis",
}
RGB_TARGET_WAVELENGTHS_NM = (665.0, 560.0, 490.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=24)
    parser.add_argument("--samples-per-class", type=int, default=12)
    parser.add_argument("--minimum-purity", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=20261301)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    """Hash source artifacts so a later gate cannot silently change its test scene."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_scene_files(scene_dir: Path) -> tuple[Path, Path]:
    image_headers = sorted(path for path in scene_dir.glob("*.hdr") if "_gt" not in path.stem)
    label_headers = sorted(scene_dir.glob("*_gt.hdr"))
    if len(image_headers) != 1 or len(label_headers) != 1:
        raise ValueError("HongHu root must contain exactly one image and one ground-truth header")
    return image_headers[0], label_headers[0]


def estimate_radiance_scale(
    raster: EnviRaster, coordinates: list[tuple[int, int]], patch_size: int
) -> float:
    """Estimate one scene-level robust scale without loading the 482 MB cube into RAM."""

    indices = np.linspace(0, len(coordinates) - 1, min(96, len(coordinates)), dtype=int)
    values = [
        raster.read_window(*coordinates[int(index)], patch_size, patch_size).reshape(-1)
        for index in indices
    ]
    scale = float(np.quantile(np.concatenate(values), 0.995))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"invalid HongHu radiance scale: {scale}")
    return scale


def nearest_rgb_bands(wavelengths: tuple[float, ...]) -> tuple[int, int, int]:
    """Select physical red, green and blue bands from the released wavelength vector."""

    if not wavelengths:
        raise ValueError("HongHu header does not contain physical wavelengths")
    array = np.asarray(wavelengths)
    return tuple(int(np.abs(array - target).argmin()) for target in RGB_TARGET_WAVELENGTHS_NM)


def build_manifest(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    image_header, label_header = find_scene_files(args.scene_dir)
    raster = EnviRaster(image_header)
    labels = EnviRaster(label_header)
    if args.patch_size != 24 or args.samples_per_class != 12 or args.minimum_purity != 0.8:
        raise ValueError("external-v1 is locked to 24 px, 12 samples/class and purity 0.8")
    if (raster.header.lines, raster.header.samples) != (
        labels.header.lines,
        labels.header.samples,
    ):
        raise ValueError("HongHu image and ground truth have different spatial shapes")

    # A fixed origin and patch-size stride guarantee that selected patches share no pixels.
    coordinates = [
        (row, column)
        for row in range(0, raster.header.lines - args.patch_size + 1, args.patch_size)
        for column in range(0, raster.header.samples - args.patch_size + 1, args.patch_size)
    ]
    candidates: dict[int, list[dict[str, Any]]] = {class_id: [] for class_id in TARGET_CLASSES}
    candidate_histogram: Counter[int] = Counter()
    for row, column in coordinates:
        patch = labels.read_window(row, column, args.patch_size, args.patch_size)[..., 0]
        counts = Counter(int(value) for value in patch.reshape(-1) if int(value) > 0)
        if not counts:
            continue
        dominant_id, dominant_count = counts.most_common(1)[0]
        purity = dominant_count / patch.size
        if dominant_id in candidates and purity >= args.minimum_purity:
            candidates[dominant_id].append(
                {
                    "sample_id": f"honghu-{row:04d}-{column:04d}",
                    "pair_id": f"whu-honghu:crop:{row:04d}:{column:04d}",
                    "row": row,
                    "column": column,
                    "height": args.patch_size,
                    "width": args.patch_size,
                    "class_id": dominant_id,
                    "class_name": TARGET_CLASSES[dominant_id],
                    "purity": purity,
                }
            )
            candidate_histogram[dominant_id] += 1

    generator = random.Random(args.seed)
    selected = []
    for class_id in TARGET_CLASSES:
        class_candidates = candidates[class_id]
        generator.shuffle(class_candidates)
        if len(class_candidates) < args.samples_per_class:
            raise ValueError(
                f"class {TARGET_CLASSES[class_id]} has {len(class_candidates)} eligible patches"
            )
        selected.extend(class_candidates[: args.samples_per_class])
    generator.shuffle(selected)

    rgb_indices = nearest_rgb_bands(raster.header.wavelengths)
    source_files = [
        image_header,
        raster.data_path,
        label_header,
        labels.data_path,
    ]
    manifest = {
        "format_version": 1,
        "protocol": "whu-hi-honghu-independent-hsi-rgb-causal-gate-v1",
        "scope": "frozen external evaluation only; no training or mechanism tuning",
        "seed": args.seed,
        "scene": "WHU-Hi-HongHu",
        "scene_root": str(args.scene_dir.resolve()),
        "excluded_training_scene": "WHU-Hi-LongKou",
        "shape_hwb": [raster.header.lines, raster.header.samples, raster.header.bands],
        "patch_size": args.patch_size,
        "minimum_purity": args.minimum_purity,
        "samples_per_class": args.samples_per_class,
        "class_names": TARGET_CLASSES,
        "question": "Which crop type is cultivated in this plot?",
        "task_id": 10,
        "radiance_scale_p995": estimate_radiance_scale(raster, coordinates, args.patch_size),
        "wavelength_unit": "nm",
        "wavelength_range_nm": [
            min(raster.header.wavelengths),
            max(raster.header.wavelengths),
        ],
        "pseudo_rgb": {
            "target_wavelengths_nm": RGB_TARGET_WAVELENGTHS_NM,
            "band_indices_zero_based": rgb_indices,
            "actual_wavelengths_nm": [raster.header.wavelengths[index] for index in rgb_indices],
        },
        "source_files": [
            {
                "path": str(path.resolve()),
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
            for path in source_files
        ],
        "patches": selected,
    }
    selected_counts = Counter(record["class_id"] for record in selected)
    rectangles = {
        (record["row"], record["column"], record["height"], record["width"])
        for record in selected
    }
    checks = {
        "scene_is_unseen_honghu_not_longkou": args.scene_dir.name == "WHU-Hi-HongHu",
        "shape_and_bands_match_release": manifest["shape_hwb"] == [940, 475, 270],
        "physical_wavelengths_complete": len(raster.header.wavelengths) == 270,
        "balanced_four_class_selection": all(
            selected_counts[class_id] == args.samples_per_class for class_id in TARGET_CLASSES
        ),
        "all_patches_meet_purity": all(
            record["purity"] >= args.minimum_purity for record in selected
        ),
        "all_selected_patches_are_unique": len(rectangles) == len(selected),
        "all_grid_patches_are_non_overlapping": all(
            record["row"] % args.patch_size == 0
            and record["column"] % args.patch_size == 0
            for record in selected
        ),
        "pseudo_rgb_bands_are_distinct": len(set(rgb_indices)) == 3,
    }
    audit = {
        "format_version": 1,
        "protocol": manifest["protocol"],
        "candidate_counts": {
            TARGET_CLASSES[class_id]: candidate_histogram[class_id]
            for class_id in TARGET_CLASSES
        },
        "selected_counts": {
            TARGET_CLASSES[class_id]: selected_counts[class_id] for class_id in TARGET_CLASSES
        },
        "checks": checks,
        "passed": all(checks.values()),
    }
    if not audit["passed"]:
        raise ValueError(f"HongHu manifest audit failed: {checks}")
    return manifest, audit


def main() -> None:
    args = parse_args()
    if args.output.exists() or args.audit_output.exists():
        raise FileExistsError("external-v1 manifest/audit already exists and is immutable")
    manifest, audit = build_manifest(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    args.audit_output.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
