#!/usr/bin/env python3
"""Exclude the one independently audited undecodable AgMMU visual record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file


BAD_IMAGE = Path("/home/remote/lichen/code/EarthGPT-main/Agri_model-main/dataset/AgMMU/images/copied_images/242912/242912_2.png")
BAD_IMAGE_SHA256 = "393166642b389df01daeff58d2727ff7618624f499bba7c59fa471a4e02896f6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite derived manifest: {args.output}")
    if sha256_file(BAD_IMAGE) != BAD_IMAGE_SHA256:
        raise ValueError("audited corrupt image bytes changed; a new decode audit is required")

    source = json.loads(args.source.read_text())
    affected = [
        record for record in source["records"]
        if any(Path(image["path"]) == BAD_IMAGE for image in record["images"])
    ]
    if len(source["records"]) != 769 or len(affected) != 1 or affected[0]["question_id"] != "242912":
        raise ValueError("unexpected AgMMU source manifest or affected record set")
    retained = [record for record in source["records"] if record not in affected]

    derived = dict(source)
    derived.update({
        "scope": "Derived decodable-image retained manifest; source manifest remains immutable",
        "source_manifest": str(args.source.resolve()),
        "source_manifest_sha256": sha256_file(args.source),
        "source_retained_question_count": len(source["records"]),
        "retained_question_count": len(retained),
        "excluded_undecodable_record_count": 1,
        "excluded_question_ids": ["242912"],
        "excluded_image_path": str(BAD_IMAGE),
        "excluded_image_sha256": BAD_IMAGE_SHA256,
        "exclusion_reason": "PIL full-decode audit raised OSError: image file is truncated.",
        "records": retained,
    })
    atomic_write_json(args.output, derived)
    print(json.dumps({
        "output": str(args.output),
        "sha256": sha256_file(args.output),
        "retained": len(retained),
        "excluded_question_ids": ["242912"],
    }, indent=2))


if __name__ == "__main__":
    main()
