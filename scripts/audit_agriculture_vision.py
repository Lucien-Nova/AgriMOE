#!/usr/bin/env python3
"""Validate Agriculture-Vision alignment and create deterministic split manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from agrimoe.data import AGRICULTURE_VISION_CLASSES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--inspect-samples", type=int, default=32)
    return parser.parse_args()


def file_stems(directory: Path, suffix: str) -> set[str]:
    return {path.stem for path in directory.glob(f"*{suffix}")}


def inspect_shapes(root: Path, split: str, sample_ids: list[str], count: int) -> list[dict]:
    if count <= 0:
        return []
    stride = max(1, len(sample_ids) // count)
    selected = sample_ids[::stride][:count]
    records = []
    for sample_id in selected:
        paths = {
            "rgb": root / split / "images" / "rgb" / f"{sample_id}.jpg",
            "nir": root / split / "images" / "nir" / f"{sample_id}.jpg",
            "mask": root / split / "masks" / f"{sample_id}.png",
            "boundary": root / split / "boundaries" / f"{sample_id}.png",
        }
        with Image.open(paths["rgb"]) as rgb, Image.open(paths["nir"]) as nir:
            shapes = {"rgb": list(rgb.size), "nir": list(nir.size)}
            modes = {"rgb": rgb.mode, "nir": nir.mode}
        with Image.open(paths["mask"]) as mask, Image.open(paths["boundary"]) as boundary:
            shapes.update({"mask": list(mask.size), "boundary": list(boundary.size)})
        if len({tuple(shape) for shape in shapes.values()}) != 1:
            raise ValueError(f"spatial mismatch for {split}/{sample_id}: {shapes}")
        records.append({"sample_id": sample_id, "shapes": shapes, "modes": modes})
    return records


def audit_split(root: Path, split: str, inspect_count: int) -> dict:
    rgb = file_stems(root / split / "images" / "rgb", ".jpg")
    components = {
        "rgb": rgb,
        "nir": file_stems(root / split / "images" / "nir", ".jpg"),
        "mask": file_stems(root / split / "masks", ".png"),
        "boundary": file_stems(root / split / "boundaries", ".png"),
    }
    if split != "test":
        for class_name in AGRICULTURE_VISION_CLASSES:
            components[f"label:{class_name}"] = file_stems(
                root / split / "labels" / class_name, ".png"
            )
    mismatches = {
        name: {
            "missing_from_component": len(rgb.difference(stems)),
            "extra_in_component": len(stems.difference(rgb)),
        }
        for name, stems in components.items()
        if stems != rgb
    }
    if mismatches:
        raise ValueError(f"unaligned Agriculture-Vision {split} components: {mismatches}")
    sample_ids = sorted(rgb)
    return {
        "split": split,
        "sample_count": len(sample_ids),
        "component_counts": {name: len(stems) for name, stems in components.items()},
        "sample_ids": sample_ids,
        "inspected": inspect_shapes(root, split, sample_ids, inspect_count),
    }


def main() -> None:
    args = parse_args()
    if args.inspect_samples < 0:
        raise ValueError("inspect-samples must be non-negative")
    output_dir = args.output_dir or args.root / "manifests"
    output_dir.mkdir(parents=True, exist_ok=True)
    split_reports = [
        audit_split(args.root, split, args.inspect_samples)
        for split in ("train", "val", "test")
    ]
    for report in split_reports:
        (output_dir / f"{report['split']}.txt").write_text(
            "\n".join(report.pop("sample_ids")) + "\n"
        )
    payload = {
        "dataset": "Agriculture-Vision-2021",
        "root": str(args.root.resolve()),
        "modalities": ["RGB", "NIR"],
        "classes": list(AGRICULTURE_VISION_CLASSES),
        "splits": split_reports,
        "status": "aligned",
    }
    (output_dir / "audit.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
