#!/usr/bin/env python3
"""Extract a tile-disjoint BigEarthNet-S2 subset from a possibly truncated tar."""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path

BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
SPLIT_TILES = {
    "train": {"T33TWM", "T33TWN", "T33TXN"},
    "val": {"T33UUP", "T33UWP"},
    "test": {"T33UWQ", "T33UXP", "T33UXQ"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=32)
    parser.add_argument("--val-count", type=int, default=8)
    parser.add_argument("--test-count", type=int, default=8)
    return parser.parse_args()


def list_complete_patches(entries_path: Path) -> dict[str, list[str]]:
    """Use the audited tar listing and retain only patches with all twelve bands."""

    pattern = re.compile(
        r"^BigEarthNet_S2_AT/([^/]+)/\1_(B(?:0[1-9]|8A|1[12]))\.tif$"
    )
    patch_bands: dict[str, set[str]] = defaultdict(set)
    for name in entries_path.read_text().splitlines():
        match = pattern.match(name)
        if match:
            patch_bands[match.group(1)].add(match.group(2))
    complete = [patch for patch, bands in patch_bands.items() if bands == set(BANDS)]
    splits: dict[str, list[str]] = {split: [] for split in SPLIT_TILES}
    for patch in complete:
        tile_match = re.search(r"_(T\d{2}[A-Z]{3})_", patch)
        if tile_match is None:
            continue
        tile = tile_match.group(1)
        for split, tiles in SPLIT_TILES.items():
            if tile in tiles:
                splits[split].append(patch)
                break
    return splits


def stream_extract(archive: Path, output_dir: Path, selected: set[str]) -> None:
    """Stop after selected files are found, before the archive's damaged trailing record."""

    expected_members = {
        f"BigEarthNet_S2_AT/{patch}/{patch}_{band}.tif": (patch, band)
        for patch in selected
        for band in BANDS
    }
    remaining = set(expected_members)
    output_dir.mkdir(parents=True, exist_ok=True)
    with archive.open("rb") as archive_handle, tarfile.open(
        fileobj=archive_handle, mode="r|"
    ) as tar:
        for member in tar:
            if member.name not in remaining:
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"cannot extract tar member: {member.name}")
            patch, band = expected_members[member.name]
            patch_dir = output_dir / patch
            patch_dir.mkdir(exist_ok=True)
            (patch_dir / f"{patch}_{band}.tif").write_bytes(extracted.read())
            remaining.remove(member.name)
            if not remaining:
                break
    if remaining:
        raise RuntimeError(f"archive ended before {len(remaining)} selected band files were found")


def main() -> None:
    args = parse_args()
    # GNU tar can list every valid record before returning an error for the truncated tail.
    entries_path = Path("/tmp/bigearthnet_entries.txt")
    if not entries_path.is_file():
        raise FileNotFoundError("run archive audit first; /tmp/bigearthnet_entries.txt is missing")
    candidates = list_complete_patches(entries_path)
    requested = {
        "train": args.train_count,
        "val": args.val_count,
        "test": args.test_count,
    }
    records = []
    selected = set()
    for split, count in requested.items():
        if len(candidates[split]) < count:
            raise ValueError(f"not enough complete {split} patches")
        # Archive order is deterministic; split isolation comes from disjoint Sentinel tiles.
        for patch in candidates[split][:count]:
            tile = re.search(r"_(T\d{2}[A-Z]{3})_", patch).group(1)
            records.append({"patch_id": patch, "split": split, "tile": tile})
            selected.add(patch)
    stream_extract(args.archive, args.output_dir, selected)
    manifest = {
        "format_version": 1,
        "data_root": str(args.output_dir.resolve()),
        "bands": list(BANDS),
        "split_strategy": "disjoint Sentinel-2 tile groups",
        "split_tiles": {key: sorted(value) for key, value in SPLIT_TILES.items()},
        "split_counts": requested,
        "archive_note": "source tar has a truncated tail; only audited complete patches are used",
        "patches": records,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2))
    print(f"Extracted {len(records)} complete BigEarthNet patches to {args.output_dir}")


if __name__ == "__main__":
    main()
