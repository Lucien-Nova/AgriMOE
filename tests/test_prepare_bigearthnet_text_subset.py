import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as parquet

from scripts.prepare_bigearthnet_text_subset import EXPECTED_COLUMNS, filter_annotations


def test_bigearthnet_text_filter_keeps_only_manifest_patch_ids(tmp_path: Path) -> None:
    rows = [
        {
            "ID": 1,
            "s1_name": "s1-a",
            "patch_id": "patch-a",
            "input": "Is arable land present?",
            "output": "yes",
            "type": "binary",
            "category": "presence",
            "split": "train",
            "latitude": 1.0,
            "longitude": 2.0,
            "country": "Austria",
            "season": "Summer",
            "climate_zone": "Temperate",
        },
        {
            "ID": 2,
            "s1_name": "s1-b",
            "patch_id": "patch-b",
            "input": "Describe this image.",
            "output": "A forested area.",
            "type": "captioning",
            "category": "captioning",
            "split": "validation",
            "latitude": 3.0,
            "longitude": 4.0,
            "country": "Finland",
            "season": "Winter",
            "climate_zone": "Cold",
        },
        {
            "ID": 3,
            "s1_name": "s1-c",
            "patch_id": "patch-c",
            "input": "Unused",
            "output": "Unused",
            "type": "mcq",
            "category": "area",
            "split": "test",
            "latitude": 5.0,
            "longitude": 6.0,
            "country": "Portugal",
            "season": "Spring",
            "climate_zone": "Warm",
        },
    ]
    source = tmp_path / "source.parquet"
    parquet.write_table(pa.Table.from_pylist(rows, schema=pa.schema([
        pa.field("ID", pa.int64()),
        pa.field("s1_name", pa.string()),
        pa.field("patch_id", pa.string()),
        pa.field("input", pa.string()),
        pa.field("output", pa.string()),
        pa.field("type", pa.string()),
        pa.field("category", pa.string()),
        pa.field("split", pa.string()),
        pa.field("latitude", pa.float64()),
        pa.field("longitude", pa.float64()),
        pa.field("country", pa.string()),
        pa.field("season", pa.string()),
        pa.field("climate_zone", pa.string()),
    ])), source, row_group_size=1)
    assert set(EXPECTED_COLUMNS) == set(parquet.ParquetFile(source).schema.names)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"patches": [
        {"patch_id": "patch-a"},
        {"patch_id": "patch-b"},
    ]}))
    output = tmp_path / "subset.parquet"
    summary_path = tmp_path / "summary.json"

    summary = filter_annotations(source, manifest, output, summary_path)
    selected = parquet.read_table(output)
    assert selected["patch_id"].to_pylist() == ["patch-a", "patch-b"]
    assert summary["covered_patch_count"] == 2
    assert summary["annotation_count"] == 2
    assert summary["type_counts"] == {"binary": 1, "captioning": 1}
