#!/usr/bin/env python3
"""Audit Agri-LLaVA annotations before extracting the downloaded archives."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any


def audit_annotation(path: Path) -> dict[str, Any]:
    """Load one official JSON file and summarize image/dialogue integrity."""
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)

    image_counts: Counter[str] = Counter()
    speaker_counts: Counter[str] = Counter()
    turn_counts: Counter[int] = Counter()
    malformed_records = 0
    unsafe_image_paths = 0

    for record in records:
        image = record.get("image")
        conversations = record.get("conversations")
        if not isinstance(image, str) or not isinstance(conversations, list):
            malformed_records += 1
            continue

        image_counts[image] += 1
        image_path = PurePosixPath(image)
        if image_path.is_absolute() or ".." in image_path.parts:
            unsafe_image_paths += 1

        turn_counts[len(conversations)] += 1
        for turn in conversations:
            if isinstance(turn, dict):
                speaker_counts[str(turn.get("from", "<missing>"))] += 1
            else:
                speaker_counts["<malformed>"] += 1

    duplicate_references = sum(count - 1 for count in image_counts.values() if count > 1)
    return {
        "path": str(path),
        "records": len(records),
        "unique_images": len(image_counts),
        "duplicate_image_references": duplicate_references,
        "images_referenced_more_than_once": sum(count > 1 for count in image_counts.values()),
        "maximum_references_to_one_image": max(image_counts.values(), default=0),
        "malformed_records": malformed_records,
        "unsafe_image_paths": unsafe_image_paths,
        "speaker_counts": dict(sorted(speaker_counts.items())),
        "turn_count_distribution": {str(key): value for key, value in sorted(turn_counts.items())},
        "top_repeated_images": image_counts.most_common(20),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    report = {"schema_version": 1, "annotations": [audit_annotation(path) for path in args.paths]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
