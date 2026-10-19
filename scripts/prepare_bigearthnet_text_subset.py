#!/usr/bin/env python3
"""Filter BigEarthNet.txt annotations to locally available BigEarthNet V2 patches."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as compute
import pyarrow.parquet as parquet

EXPECTED_COLUMNS = (
    "ID",
    "s1_name",
    "patch_id",
    "input",
    "output",
    "type",
    "category",
    "split",
    "latitude",
    "longitude",
    "country",
    "season",
    "climate_zone",
)


def filter_annotations(
    text_parquet: Path,
    image_manifest: Path,
    output_parquet: Path,
    summary_path: Path,
) -> dict[str, object]:
    manifest = json.loads(image_manifest.read_text())
    patch_ids = sorted({record["patch_id"] for record in manifest["patches"]})
    source = parquet.ParquetFile(text_parquet)
    missing_columns = set(EXPECTED_COLUMNS).difference(source.schema.names)
    if missing_columns:
        raise ValueError(f"BigEarthNet.txt misses columns: {sorted(missing_columns)}")

    # Read one row group at a time so the 9.6M-row source never occupies memory as one table.
    selected_tables = []
    patch_id_set = pa.array(patch_ids)
    for row_group in range(source.num_row_groups):
        table = source.read_row_group(row_group, columns=EXPECTED_COLUMNS)
        selected = table.filter(compute.is_in(table["patch_id"], value_set=patch_id_set))
        if len(selected):
            selected_tables.append(selected)
    if not selected_tables:
        raise ValueError("no BigEarthNet.txt annotations match the image manifest")
    filtered = pa.concat_tables(selected_tables)
    covered_ids = set(filtered["patch_id"].to_pylist())
    missing_patch_ids = sorted(set(patch_ids).difference(covered_ids))

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    parquet.write_table(filtered, output_parquet, compression="zstd")
    type_counts = collections.Counter(filtered["type"].to_pylist())
    category_counts = collections.Counter(filtered["category"].to_pylist())
    split_counts = collections.Counter(filtered["split"].to_pylist())
    summary: dict[str, object] = {
        "format_version": 1,
        "source": str(text_parquet),
        "image_manifest": str(image_manifest),
        "image_patch_count": len(patch_ids),
        "covered_patch_count": len(covered_ids),
        "missing_patch_count": len(missing_patch_ids),
        "missing_patch_examples": missing_patch_ids[:20],
        "annotation_count": len(filtered),
        "type_counts": dict(sorted(type_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-parquet", type=Path, required=True)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--output-parquet", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    summary = filter_annotations(
        args.text_parquet,
        args.image_manifest,
        args.output_parquet,
        args.summary,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
