#!/usr/bin/env python3
"""Create HongHu development and sealed HanChuan formal-test manifests."""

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

# Official class IDs are collapsed only into a scene-independent agricultural question.
SCENE_GROUPS = {
    "WHU-Hi-HongHu": {
        "crop": set(range(4, 22)),
        "non_crop": {1, 2, 3, 22},
    },
    "WHU-Hi-HanChuan": {
        "crop": set(range(1, 8)),
        "non_crop": set(range(8, 17)),
    },
}
QUESTION = "Is this plot cultivated with an agricultural crop?"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whu-root", type=Path, required=True)
    parser.add_argument("--development-output", type=Path, required=True)
    parser.add_argument("--formal-output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261311)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scene_files(root: Path, scene: str) -> tuple[Path, Path, EnviRaster, EnviRaster]:
    scene_root = root / scene
    image_header = scene_root / f"{scene}.hdr"
    label_header = scene_root / f"{scene}_gt.hdr"
    return image_header, label_header, EnviRaster(image_header), EnviRaster(label_header)


def estimate_scale(raster: EnviRaster, patch_size: int) -> float:
    coordinates = [
        (row, column)
        for row in range(0, raster.header.lines - patch_size + 1, patch_size)
        for column in range(0, raster.header.samples - patch_size + 1, patch_size)
    ]
    indices = np.linspace(0, len(coordinates) - 1, min(96, len(coordinates)), dtype=int)
    values = [
        raster.read_window(*coordinates[int(index)], patch_size, patch_size).reshape(-1)
        for index in indices
    ]
    scale = float(np.quantile(np.concatenate(values), 0.995))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"invalid radiance scale: {scale}")
    return scale


def collect_candidates(
    labels: EnviRaster, scene: str, patch_size: int, minimum_purity: float
) -> dict[str, list[dict[str, Any]]]:
    output = {"crop": [], "non_crop": []}
    for row in range(0, labels.header.lines - patch_size + 1, patch_size):
        for column in range(0, labels.header.samples - patch_size + 1, patch_size):
            patch = labels.read_window(row, column, patch_size, patch_size)[..., 0]
            counts = Counter(int(value) for value in patch.reshape(-1))
            class_id, count = counts.most_common(1)[0]
            purity = count / patch.size
            group = next(
                (name for name, ids in SCENE_GROUPS[scene].items() if class_id in ids),
                None,
            )
            if group is None or purity < minimum_purity:
                continue
            output[group].append(
                {
                    "sample_id": f"{scene.lower()}-{row:04d}-{column:04d}",
                    "pair_id": f"whu-transfer:{scene}:{row:04d}:{column:04d}",
                    "row": row,
                    "column": column,
                    "height": patch_size,
                    "width": patch_size,
                    "class_id": class_id,
                    "binary_group": group,
                    "answer": "yes" if group == "crop" else "no",
                    "purity": purity,
                }
            )
    return output


def source_metadata(paths: list[Path]) -> list[dict[str, Any]]:
    return [
        {
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in paths
    ]


def base_manifest(
    scene: str,
    image_header: Path,
    label_header: Path,
    raster: EnviRaster,
    labels: EnviRaster,
    patch_size: int,
    minimum_purity: float,
) -> dict[str, Any]:
    wavelengths = np.asarray(raster.header.wavelengths)
    rgb_targets = (665.0, 560.0, 490.0)
    rgb_indices = [int(np.abs(wavelengths - target).argmin()) for target in rgb_targets]
    return {
        "format_version": 1,
        "scene": scene,
        "scene_root": str(image_header.parent.resolve()),
        "shape_hwb": [raster.header.lines, raster.header.samples, raster.header.bands],
        "patch_size": patch_size,
        "minimum_purity": minimum_purity,
        "question": QUESTION,
        "task_id": 12,
        "radiance_scale_p995": estimate_scale(raster, patch_size),
        "wavelength_unit": "nm",
        "wavelength_range_nm": [min(wavelengths), max(wavelengths)],
        "pseudo_rgb": {
            "target_wavelengths_nm": rgb_targets,
            "band_indices_zero_based": rgb_indices,
            "actual_wavelengths_nm": [raster.header.wavelengths[index] for index in rgb_indices],
        },
        "source_files": source_metadata(
            [image_header, raster.data_path, label_header, labels.data_path]
        ),
    }


def build_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    patch_size = 16
    minimum_purity = 0.8
    generator = random.Random(args.seed)
    manifests = {}
    candidate_counts = {}
    for scene in SCENE_GROUPS:
        image_header, label_header, raster, labels = scene_files(args.whu_root, scene)
        candidates = collect_candidates(labels, scene, patch_size, minimum_purity)
        candidate_counts[scene] = {name: len(items) for name, items in candidates.items()}
        for items in candidates.values():
            generator.shuffle(items)
        manifest = base_manifest(
            scene,
            image_header,
            label_header,
            raster,
            labels,
            patch_size,
            minimum_purity,
        )
        if scene == "WHU-Hi-HongHu":
            # Train and calibration are disjoint selections from one non-overlapping grid.
            train = candidates["crop"][:48] + candidates["non_crop"][:48]
            calibration = candidates["crop"][48:64] + candidates["non_crop"][48:64]
            generator.shuffle(train)
            generator.shuffle(calibration)
            manifest.update(
                {
                    "protocol": "whu-honghu-spectral-transfer-development-v1",
                    "scope": "development train/calibration; previously consumed as external test",
                    "seed": args.seed,
                    "splits": {"train": train, "calibration": calibration},
                }
            )
        else:
            formal = candidates["crop"][:24] + candidates["non_crop"][:24]
            generator.shuffle(formal)
            manifest.update(
                {
                    "protocol": "whu-hanchuan-sealed-formal-test-v1",
                    "scope": "sealed formal test; do not encode or evaluate before authorization",
                    "seed": args.seed,
                    "splits": {"formal_test": formal},
                }
            )
        manifests[scene] = manifest

    development = manifests["WHU-Hi-HongHu"]
    formal = manifests["WHU-Hi-HanChuan"]
    development_ids = {
        record["sample_id"] for records in development["splits"].values() for record in records
    }
    formal_ids = {record["sample_id"] for record in formal["splits"]["formal_test"]}
    checks = {
        "development_scene_is_honghu": development["scene"] == "WHU-Hi-HongHu",
        "formal_scene_is_hanchuan": formal["scene"] == "WHU-Hi-HanChuan",
        "scene_sample_ids_are_disjoint": not development_ids.intersection(formal_ids),
        "development_counts_are_96_and_32": [
            len(development["splits"]["train"]),
            len(development["splits"]["calibration"]),
        ] == [96, 32],
        "formal_count_is_48": len(formal["splits"]["formal_test"]) == 48,
        "every_split_is_binary_balanced": all(
            Counter(record["answer"] for record in records)["yes"]
            == Counter(record["answer"] for record in records)["no"]
            for records in (
                *development["splits"].values(),
                formal["splits"]["formal_test"],
            )
        ),
        "all_patches_meet_purity": all(
            record["purity"] >= minimum_purity
            for manifest in manifests.values()
            for records in manifest["splits"].values()
            for record in records
        ),
        "physical_wavelengths_present": all(
            len(manifest["pseudo_rgb"]["band_indices_zero_based"]) == 3
            and manifest["shape_hwb"][2] in {270, 274}
            for manifest in manifests.values()
        ),
    }
    audit = {
        "format_version": 1,
        "candidate_counts": candidate_counts,
        "checks": checks,
        "passed": all(checks.values()),
    }
    if not audit["passed"]:
        raise ValueError(f"spectral transfer protocol audit failed: {checks}")
    return development, formal, audit


def main() -> None:
    args = parse_args()
    outputs = (args.development_output, args.formal_output, args.audit_output)
    if any(path.exists() for path in outputs):
        raise FileExistsError("spectral-transfer-v1 protocol outputs are immutable")
    development, formal, audit = build_protocol(args)
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    args.development_output.write_text(json.dumps(development, indent=2) + "\n")
    args.formal_output.write_text(json.dumps(formal, indent=2) + "\n")
    args.audit_output.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
