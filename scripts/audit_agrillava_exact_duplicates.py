#!/usr/bin/env python3
"""Find exact duplicate images in Stage 2 and across Agri-LLaVA stages."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def collect_images(root: Path, stage: str) -> list[tuple[Path, str, int]]:
    """Collect image paths and sizes without reading image contents."""
    images = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.append((path, stage, path.stat().st_size))
    return images


def sha256(path: Path) -> str:
    """Hash one candidate image using bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-root", required=True, type=Path)
    parser.add_argument("--instruction-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    feature_images = collect_images(args.feature_root, "feature_alignment")
    instruction_images = collect_images(args.instruction_root, "instruction_tuning")

    # Hash all Stage 2 images first.  Stage 1 files can only overlap when their
    # sizes occur in Stage 2, reducing the training-gate audit from 357k to about
    # 39k reads.  Full Stage 1 internal deduplication remains a separate offline task.
    instruction_by_digest: dict[tuple[int, str], list[Path]] = defaultdict(list)
    for index, (path, _, size) in enumerate(instruction_images, start=1):
        instruction_by_digest[(size, sha256(path))].append(path)
        if index % 5000 == 0:
            print(f"hashed instruction images: {index}", flush=True)

    instruction_sizes = {size for _, _, size in instruction_images}
    feature_candidates = [(path, size) for path, _, size in feature_images if size in instruction_sizes]
    cross_stage_matches: dict[tuple[int, str], list[Path]] = defaultdict(list)
    for index, (path, size) in enumerate(feature_candidates, start=1):
        key = (size, sha256(path))
        if key in instruction_by_digest:
            cross_stage_matches[key].append(path)
        if index % 10000 == 0:
            print(f"hashed feature candidates: {index}/{len(feature_candidates)}", flush=True)

    instruction_duplicate_groups = []
    for (_, digest), paths in instruction_by_digest.items():
        if len(paths) > 1:
            instruction_duplicate_groups.append(
                {"sha256": digest, "count": len(paths), "paths": [str(path) for path in paths]}
            )

    cross_stage_duplicate_groups = []
    for key, feature_paths in cross_stage_matches.items():
        _, digest = key
        instruction_paths = instruction_by_digest[key]
        cross_stage_duplicate_groups.append(
            {
                "sha256": digest,
                "feature_paths": [str(path) for path in feature_paths],
                "instruction_paths": [str(path) for path in instruction_paths],
            }
        )

    report = {
        "schema_version": 1,
        "feature_images": len(feature_images),
        "instruction_images": len(instruction_images),
        "hashed_instruction_images": len(instruction_images),
        "hashed_feature_size_candidates": len(feature_candidates),
        "instruction_exact_duplicate_groups": len(instruction_duplicate_groups),
        "cross_stage_exact_duplicate_groups": len(cross_stage_duplicate_groups),
        "instruction_duplicate_groups": instruction_duplicate_groups,
        "cross_stage_duplicate_groups": cross_stage_duplicate_groups,
        "feature_internal_exact_deduplication": "DEFERRED_OFFLINE_NOT_A_TRAINING_GATE",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
