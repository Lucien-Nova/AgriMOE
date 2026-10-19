#!/usr/bin/env python3
"""Engineering retry for the single registered truncated AgMMU PNG."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageFile

from agrimoe.data.stage4_cache import sha256_file
from scripts import evaluate_uft_r2s_w24_full_semantic_formal as base

EXPECTED_STATUS = "W24_V4_FULL_SEMANTIC_FORMAL_TRUNCATED_IMAGE_RETRY_PREREGISTERED"
_TOLERANT_SPECIFICATIONS: list[dict[str, Any]] = []


def _strict_decode_failures(dataset: Any) -> list[dict[str, str]]:
    failures = []
    for sample in dataset.samples:
        for path in sample.image_paths:
            try:
                with Image.open(path) as image:
                    image.convert("RGB").load()
            except (OSError, SyntaxError, ValueError) as error:
                failures.append(
                    {
                        "sample_id": str(sample.sample_id),
                        "question_id": str(sample.question_id),
                        "path": str(Path(path).resolve()),
                        "error_type": type(error).__name__,
                    }
                )
    return failures


def _verify_tolerant_specification(specification: dict[str, Any]) -> dict[str, Any]:
    path = Path(specification["path"]).resolve()
    if sha256_file(path) != specification["file_sha256"]:
        raise ValueError("registered truncated image file SHA-256 mismatch")
    previous = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            rgb.load()
            size = list(rgb.size)
            pixel_sha256 = hashlib.sha256(rgb.tobytes()).hexdigest()
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = previous
    if size != list(specification["decoded_size"]):
        raise ValueError("registered truncated image decoded size mismatch")
    if pixel_sha256 != specification["decoded_rgb_sha256"]:
        raise ValueError("registered truncated image decoded RGB SHA-256 mismatch")
    return {
        "path": str(path),
        "file_sha256": specification["file_sha256"],
        "decoded_size": size,
        "decoded_rgb_sha256": pixel_sha256,
    }


def tolerant_formal_samples(dataset: Any, embeddings: Any) -> list[Any]:
    expected_failures = [
        {
            "sample_id": str(specification["sample_id"]),
            "question_id": str(specification["question_id"]),
            "path": str(Path(specification["path"]).resolve()),
            "error_type": str(specification["strict_error_type"]),
        }
        for specification in _TOLERANT_SPECIFICATIONS
    ]
    observed_failures = _strict_decode_failures(dataset)
    if observed_failures != expected_failures:
        raise ValueError(
            "strict image-decode failure set differs from the registered retry"
        )
    for specification in _TOLERANT_SPECIFICATIONS:
        _verify_tolerant_specification(specification)
    previous = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        return base.retained_answer.formal_samples(dataset, embeddings)
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = previous


def main() -> None:
    global _TOLERANT_SPECIFICATIONS
    args = base.parse_args()
    protocol_path = args.protocol.resolve()
    if sha256_file(protocol_path) != args.protocol_sha256:
        raise ValueError("W24 formal retry protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize the truncated-image retry")
    retry = protocol.get("engineering_retry", {})
    if retry.get("dataset") != args.dataset:
        raise ValueError("truncated-image retry dataset differs from the protocol")
    _TOLERANT_SPECIFICATIONS = list(retry.get("tolerant_decode", []))
    if len(_TOLERANT_SPECIFICATIONS) != 1:
        raise ValueError("truncated-image retry requires exactly one registered image")

    original_status = base.EXPECTED_STATUS
    original_loader = base._formal_samples
    base.EXPECTED_STATUS = EXPECTED_STATUS
    base._formal_samples = tolerant_formal_samples
    try:
        base.main()
    finally:
        base.EXPECTED_STATUS = original_status
        base._formal_samples = original_loader


if __name__ == "__main__":
    main()
