#!/usr/bin/env python3
"""Derive an immutable visual-only AgroMind SC retained manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite derived manifest: {args.output}")

    source = json.loads(args.source.read_text())
    records = source["records"]
    retained = [record for record in records if record.get("images")]
    excluded = len(records) - len(retained)
    if excluded != 428 or len(retained) != 1229:
        raise ValueError(
            f"unexpected AgroMind SC partition: retained={len(retained)}, excluded={excluded}"
        )

    derived = dict(source)
    derived.update({
        "scope": "Derived visual-only retained manifest; source manifest remains immutable",
        "source_manifest": str(args.source.resolve()),
        "source_manifest_sha256": sha256_file(args.source),
        "source_retained_question_count": len(records),
        "retained_question_count": len(retained),
        "excluded_zero_image_count": excluded,
        "exclusion_reason": "The frozen visual evaluator rejects samples with zero images; no synthetic image is introduced.",
        "records": retained,
    })
    atomic_write_json(args.output, derived)
    print(json.dumps({
        "output": str(args.output),
        "sha256": sha256_file(args.output),
        "retained": len(retained),
        "excluded_zero_image": excluded,
    }, indent=2))


if __name__ == "__main__":
    main()
