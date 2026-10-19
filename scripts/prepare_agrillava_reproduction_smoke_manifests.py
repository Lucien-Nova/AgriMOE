#!/usr/bin/env python3
"""Create deterministic non-evaluation subsets for Agri-LLaVA smoke tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def deterministic_subset(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Spread smoke samples across the source instead of taking one class prefix."""
    if count < 1 or count > len(records):
        raise ValueError(f"Invalid subset count {count} for {len(records)} records")
    if count == 1:
        return [records[0]]
    indices = [round(index * (len(records) - 1) / (count - 1)) for index in range(count)]
    return [records[index] for index in indices]


def write_json(path: Path, payload: Any) -> None:
    """Write one subset atomically."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--records", type=int, default=8)
    args = parser.parse_args()

    sources = {
        "feature_alignment_smoke.json": "feature_alignment_train_decontaminated.json",
        "instruction_tuning_smoke.json": "instruction_tuning_train.json",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"schema_version": 1, "records_per_stage": args.records, "files": {}}
    for output_name, source_name in sources.items():
        source = args.manifest_dir / source_name
        with source.open("r", encoding="utf-8") as handle:
            records = json.load(handle)
        subset = deterministic_subset(records, args.records)
        output = args.output_dir / output_name
        write_json(output, subset)
        summary["files"][output_name] = {
            "source": str(source),
            "source_records": len(records),
            "selected_images": [record["image"] for record in subset],
        }
    write_json(args.output_dir / "smoke_manifest_summary.json", summary)


if __name__ == "__main__":
    main()
