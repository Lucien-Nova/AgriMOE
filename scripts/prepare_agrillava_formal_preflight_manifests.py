#!/usr/bin/env python3
"""Build deterministic long-context manifests for Agri-LLaVA preflight runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-manifest", type=Path, required=True)
    parser.add_argument("--stage2-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage1-records", type=int, default=256)
    parser.add_argument("--stage2-records", type=int, default=128)
    return parser.parse_args()


def conversation_length(record: dict[str, Any]) -> int:
    """Use serialized conversation length as a deterministic context proxy."""
    conversations = record.get("conversations", [])
    return sum(len(str(turn.get("value", ""))) for turn in conversations)


def stable_record_id(record: dict[str, Any]) -> str:
    return f"{record.get('image', '')}\0{record.get('id', '')}"


def select_longest(path: Path, count: int) -> tuple[list[dict[str, Any]], int]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) < count:
        raise ValueError(f"{path} contains fewer than {count} records")

    # Long examples stress attention memory more reliably than random smoke data.
    ranked = sorted(
        records,
        key=lambda record: (-conversation_length(record), stable_record_id(record)),
    )
    return ranked[:count], len(records)


def write_json(path: Path, value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    stage1, stage1_source_records = select_longest(
        args.stage1_manifest, args.stage1_records
    )
    stage2, stage2_source_records = select_longest(
        args.stage2_manifest, args.stage2_records
    )

    stage1_path = args.output_dir / "stage1_long_context_preflight.json"
    stage2_path = args.output_dir / "stage2_long_context_preflight.json"
    stage1_sha256 = write_json(stage1_path, stage1)
    stage2_sha256 = write_json(stage2_path, stage2)

    summary = {
        "schema_version": 1,
        "selection": "longest_conversation_then_stable_record_id",
        "stage1": {
            "source": str(args.stage1_manifest.resolve()),
            "source_records": stage1_source_records,
            "selected_records": len(stage1),
            "minimum_conversation_characters": min(map(conversation_length, stage1)),
            "maximum_conversation_characters": max(map(conversation_length, stage1)),
            "sha256": stage1_sha256,
        },
        "stage2": {
            "source": str(args.stage2_manifest.resolve()),
            "source_records": stage2_source_records,
            "selected_records": len(stage2),
            "minimum_conversation_characters": min(map(conversation_length, stage2)),
            "maximum_conversation_characters": max(map(conversation_length, stage2)),
            "sha256": stage2_sha256,
        },
    }
    write_json(args.output_dir / "preflight_manifest_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
