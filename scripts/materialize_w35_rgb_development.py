"""Materialize only the pinned W35 RGB Development requests, without resizing images."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from scripts.build_stage4_resumable_cache import ImageResolver

ROOT = Path(__file__).resolve().parents[1]
REQUEST_SHA256 = "6e0d9822028b06508c2f769a80d9dc917a3d48c2264643322519fa22a713d0f4"
COUNTS = {"AgroInstruct": 1200, "CDDM": 1126, "EarthVQA": 1200, "PlantExpertVQA": 1157}
FIELDS = {
    "sample_id", "question_id", "dataset", "partition", "task_category", "answer_mode",
    "image_container", "image_reference", "prompt", "options", "valid_letters",
}


class DevelopmentImageResolver(ImageResolver):
    """Keep the historical RGB conversion but avoid eagerly reopening cached ZIPs."""

    def image(self, record: dict[str, Any]) -> Image.Image:
        container = record.get("image_container")
        if not container:
            return super().image(record)
        if container not in self.archives:
            self.archives[container] = zipfile.ZipFile(container)
        content = self.archives[container].read(record["image_reference"])
        with Image.open(io.BytesIO(content)) as image:
            return image.convert("RGB")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_request(row: dict[str, Any]) -> None:
    if set(row) != FIELDS or set(row["prompt"]) != {"system", "user", "max_new_tokens"}:
        raise ValueError("Unexpected request fields; references and annotations are forbidden")
    if row["partition"] != "development" or row["dataset"] not in COUNTS:
        raise PermissionError("Only the registered RGB Development datasets are allowed")
    if not row["prompt"]["user"].strip() or not 0 < row["prompt"]["max_new_tokens"] <= 96:
        raise ValueError("Invalid frozen prompt")


def pixel_digest(image: Image.Image) -> str:
    header = f"RGB:{image.width}:{image.height}:".encode()
    return hashlib.sha256(header + image.tobytes()).hexdigest()


def materialize(rows: list[dict[str, Any]], output: Path) -> dict[str, Any]:
    for row in rows:
        validate_request(row)
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate Development sample identity")
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    resolver = DevelopmentImageResolver()
    sources: dict[tuple[str | None, str], dict[str, Any]] = {}
    pixel_hashes = set()
    try:
        with (output / "requests.jsonl").open("x") as requests, (
            output / "image_sources.jsonl"
        ).open("x") as source_file:
            for index, row in enumerate(rows):
                container = row["image_container"]
                if container:
                    container = str((ROOT / container).resolve())
                    reference = row["image_reference"]
                else:
                    reference = str((ROOT / row["image_reference"]).resolve())
                key = (container, reference)
                if key not in sources:
                    image = resolver.image({
                        "image_container": container, "image_reference": reference,
                    })
                    pixels = pixel_digest(image)
                    destination = images / f"{pixels}.png"
                    if pixels not in pixel_hashes:
                        image.save(destination, format="PNG")
                        with Image.open(destination) as restored:
                            if restored.mode != "RGB" or pixel_digest(restored) != pixels:
                                raise ValueError("Materialized image pixels changed")
                        pixel_hashes.add(pixels)
                    if container:
                        content = resolver.archives[container].read(reference)
                        source_sha = hashlib.sha256(content).hexdigest()
                    else:
                        source_sha = digest(Path(reference))
                    entry = {
                        "source_container": container, "source_reference": reference,
                        "source_encoded_sha256": source_sha,
                        "image_path": str(destination.resolve()),
                        "image_sha256": digest(destination), "rgb_pixel_sha256": pixels,
                        "width": image.width, "height": image.height,
                    }
                    sources[key] = entry
                    source_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    image.close()
                entry = sources[key]
                clean = {k: v for k, v in row.items() if k not in {
                    "image_container", "image_reference"
                }}
                clean.update(image_paths=[entry["image_path"]],
                             image_sha256=[entry["image_sha256"]])
                requests.write(json.dumps(clean, ensure_ascii=False) + "\n")
                if (index + 1) % 500 == 0:
                    print(f"Materialized {index + 1}/{len(rows)} requests", flush=True)
    finally:
        resolver.close()
    return {
        "status": "W35_RGB_DEVELOPMENT_IMAGES_MATERIALIZED",
        "sample_count": len(rows), "dataset_counts": dict(Counter(r["dataset"] for r in rows)),
        "unique_source_count": len(sources), "unique_rgb_image_count": len(pixel_hashes),
        "requests": {"path": str((output / "requests.jsonl").resolve()),
                     "sha256": digest(output / "requests.jsonl")},
        "image_sources": {"path": str((output / "image_sources.jsonl").resolve()),
                          "sha256": digest(output / "image_sources.jsonl")},
        "transform": "PIL RGB conversion, native dimensions, lossless PNG; no resize or crop",
        "identity_scope": "Registered source references plus current encoded/RGB pixel hashes",
        "historical_cached_pixels_independently_verified": False,
        "model_forwards": 0, "parameter_updates": 0, "test_forwards": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.sha256 != REQUEST_SHA256 or digest(args.requests) != REQUEST_SHA256:
        raise PermissionError("Requires the exact audited 4683-row Development request artifact")
    rows = [json.loads(line) for line in args.requests.read_text().splitlines()]
    if dict(Counter(row["dataset"] for row in rows)) != COUNTS:
        raise ValueError("Complete RGB Development cohort changed")
    report = materialize(rows, args.output)
    report["source_requests"] = {"path": str(args.requests.resolve()), "sha256": REQUEST_SHA256}
    report["implementation"] = [
        {"path": str(path), "sha256": digest(path)} for path in (
            Path(__file__).resolve(), ROOT / "scripts/build_stage4_resumable_cache.py"
        )
    ]
    (args.output / "completion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
