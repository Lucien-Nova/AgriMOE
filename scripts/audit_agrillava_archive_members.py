#!/usr/bin/env python3
"""Compare Agri-LLaVA JSON image references with unrar member listings."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


IMAGE_MEMBER = re.compile(r"^\s+(?:Img_1|Img_2|Img)/([^/]+\.(?:jpg|jpeg|png))\s*$", re.IGNORECASE)


def annotation_images(path: Path) -> set[str]:
    """Return the set of image basenames referenced by an annotation file."""
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    return {record["image"] for record in records if isinstance(record.get("image"), str)}


def archive_images(paths: list[Path]) -> tuple[set[str], int, int]:
    """Parse image members and report duplicate names across archive manifests."""
    image_names: set[str] = set()
    total_members = 0
    duplicate_names = 0
    for path in paths:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = IMAGE_MEMBER.match(line)
                if not match:
                    continue
                total_members += 1
                image_name = match.group(1)
                if image_name in image_names:
                    duplicate_names += 1
                image_names.add(image_name)
    return image_names, total_members, duplicate_names


def compare(annotation: Path, manifests: list[Path]) -> dict[str, Any]:
    """Build a bidirectional coverage report for one training stage."""
    references = annotation_images(annotation)
    members, member_count, duplicate_names = archive_images(manifests)
    return {
        "annotation": str(annotation),
        "manifests": [str(path) for path in manifests],
        "unique_annotation_images": len(references),
        "archive_image_members": member_count,
        "unique_archive_image_names": len(members),
        "duplicate_archive_image_names": duplicate_names,
        "annotation_images_missing_from_archives": len(references - members),
        "archive_images_missing_from_annotations": len(members - references),
        "missing_annotation_examples": sorted(references - members)[:20],
        "unreferenced_archive_examples": sorted(members - references)[:20],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-json", required=True, type=Path)
    parser.add_argument("--feature-manifests", required=True, nargs="+", type=Path)
    parser.add_argument("--instruction-json", required=True, type=Path)
    parser.add_argument("--instruction-manifests", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    report = {
        "schema_version": 1,
        "feature_alignment": compare(args.feature_json, args.feature_manifests),
        "instruction_tuning": compare(args.instruction_json, args.instruction_manifests),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
