#!/usr/bin/env python3
"""Filter official BigEarthNet V2 parquet metadata into a manifest-specific JSON index."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from agrimoe.data import BIGEARTHNET_V2_CLASSES


def file_md5(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - required to verify the publisher-provided checksum.
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(metadata_path: Path, manifest_path: Path) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text())
    patch_ids = {record["patch_id"] for record in manifest["patches"]}
    metadata = pd.read_parquet(metadata_path)
    selected = metadata[metadata["patch_id"].isin(patch_ids)]
    if len(selected) != len(patch_ids):
        found = set(selected["patch_id"])
        missing = sorted(patch_ids - found)
        raise ValueError(f"official metadata misses {len(missing)} patches: {missing[:5]}")

    records = {}
    for row in selected.itertuples(index=False):
        labels = [str(label) for label in row.labels]
        unknown = set(labels).difference(BIGEARTHNET_V2_CLASSES)
        if unknown:
            raise ValueError(f"unknown official V2 labels: {sorted(unknown)}")
        records[row.patch_id] = {
            "labels": labels,
            "official_split": row.split,
            "country": row.country,
            "contains_seasonal_snow": bool(row.contains_seasonal_snow),
            "contains_cloud_or_shadow": bool(row.contains_cloud_or_shadow),
        }
    return {
        "format_version": 1,
        "source": "BigEarthNet V2 metadata.parquet",
        "source_md5": file_md5(metadata_path),
        "classes": list(BIGEARTHNET_V2_CLASSES),
        "records": dict(sorted(records.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index = build_index(args.metadata, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(index, indent=2) + "\n")
    print(f"wrote {len(index['records'])} label records to {args.output}")


if __name__ == "__main__":
    main()
