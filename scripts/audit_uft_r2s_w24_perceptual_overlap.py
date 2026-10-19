#!/usr/bin/env python3
"""Audit W24 Train versus frozen AgMMU/AgroMind images for perceptual overlap."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile, ImageOps
from scipy.fft import dctn

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import train_uft_r2s_w24_progressive_unfreeze as w24

EXPECTED_STATUS = "W24_PERCEPTUAL_OVERLAP_AUDIT_PREREGISTERED"
RETRY_STATUS = "W24_PERCEPTUAL_OVERLAP_AUDIT_ENGINEERING_RETRY_PREREGISTERED"
EXPECTED_FORMAL_DATASETS = {"AgMMU", "AgroMind"}

# Match the frozen retained-evaluation decoder while still checking exact source bytes.
ImageFile.LOAD_TRUNCATED_IMAGES = True


@dataclass(frozen=True)
class ImageIdentity:
    dataset: str
    split: str
    image_id: str
    path: str | None = None
    archive: str | None = None
    member: str | None = None
    expected_sha256: str | None = None
    alias_paths: tuple[str, ...] = ()


class BKTree:
    """Deterministic metric tree for exact Hamming-radius searches."""

    def __init__(self) -> None:
        self._root: tuple[int, list[int], dict[int, Any]] | None = None

    def add(self, value: int, position: int) -> None:
        if self._root is None:
            self._root = (value, [position], {})
            return
        node = self._root
        while True:
            node_value, positions, children = node
            distance = hamming_distance(value, node_value)
            if distance == 0:
                positions.append(position)
                return
            child = children.get(distance)
            if child is None:
                children[distance] = (value, [position], {})
                return
            node = child

    def query(self, value: int, radius: int) -> list[tuple[int, int]]:
        if radius < 0:
            raise ValueError("Hamming search radius must be non-negative")
        if self._root is None:
            return []
        results: list[tuple[int, int]] = []
        pending = [self._root]
        while pending:
            node_value, positions, children = pending.pop()
            distance = hamming_distance(value, node_value)
            if distance <= radius:
                results.extend((distance, position) for position in positions)
            lower = distance - radius
            upper = distance + radius
            pending.extend(
                child
                for edge, child in sorted(children.items(), reverse=True)
                if lower <= edge <= upper
            )
        return sorted(results)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def hamming_distance(left: int, right: int) -> int:
    return bin(left ^ right).count("1")


def perceptual_hash(image: Image.Image, *, hash_size: int = 8, scale: int = 4) -> int:
    if hash_size <= 1 or scale <= 1:
        raise ValueError("pHash size and scale must be greater than one")
    side = hash_size * scale
    resampling = getattr(Image, "Resampling", Image)
    grayscale = ImageOps.exif_transpose(image).convert("L").resize(
        (side, side), resampling.LANCZOS
    )
    coefficients = dctn(np.asarray(grayscale, dtype=np.float32), type=2, norm="ortho")
    low_frequency = coefficients[:hash_size, :hash_size]
    median = float(np.median(low_frequency.reshape(-1)[1:]))
    value = 0
    for enabled in (low_frequency > median).reshape(-1):
        value = (value << 1) | int(enabled)
    return value


def hash_image_bytes(payload: bytes, *, hash_size: int, scale: int) -> tuple[str, int]:
    content_sha = hashlib.sha256(payload).hexdigest()
    with Image.open(io.BytesIO(payload)) as image:
        image.load()
        image_hash = perceptual_hash(image, hash_size=hash_size, scale=scale)
    return content_sha, image_hash


def _verify(specification: dict[str, Any], label: str) -> Path:
    path = w24.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return path


def apply_engineering_retry(
    parent: dict[str, Any], retry: dict[str, Any]
) -> dict[str, Any]:
    if parent.get("status") != EXPECTED_STATUS:
        raise ValueError("perceptual-overlap retry parent has the wrong status")
    if retry.get("status") != RETRY_STATUS:
        raise ValueError("perceptual-overlap retry has the wrong status")
    effective = dict(parent)
    effective["implementation_sha256"] = retry["implementation_sha256"]
    effective["execution"] = retry["execution"]
    effective["engineering_retry"] = retry["engineering_retry"]
    return effective


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    if sha256_file(protocol_path) != args.protocol_sha256:
        raise ValueError("W24 perceptual-overlap protocol SHA-256 mismatch")
    registered = json.loads(protocol_path.read_text())
    parent_audit = None
    if registered.get("status") == RETRY_STATUS:
        parent_specification = registered["parent_protocol"]
        parent_path = _verify(parent_specification, "perceptual-overlap retry parent")
        parent = json.loads(parent_path.read_text())
        protocol = apply_engineering_retry(parent, registered)
        parent_audit = {
            "path": str(parent_path),
            "sha256": parent_specification["sha256"],
        }
    else:
        protocol = registered
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize the W24 perceptual-overlap audit")
    boundary = protocol.get("data_boundary", {})
    if boundary.get("training_partition") != "train":
        raise ValueError("perceptual audit must use only the W24 Train partition")
    if set(boundary.get("formal_datasets", [])) != EXPECTED_FORMAL_DATASETS:
        raise ValueError("perceptual audit formal datasets must be AgMMU and AgroMind")
    if boundary.get("model_forwards") != 0 or boundary.get("test_forwards") != 0:
        raise ValueError("perceptual audit cannot authorize model or Test forwards")
    expected_output = w24.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("perceptual audit output differs from preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite perceptual audit output: {args.output}")

    implementation = protocol["implementation_sha256"]
    relative = "scripts/audit_uft_r2s_w24_perceptual_overlap.py"
    implementation_path = w24.CODE_ROOT / relative
    if sha256_file(implementation_path) != implementation[relative]:
        raise ValueError("perceptual-overlap implementation changed")
    artifacts = {
        group: {
            name: {
                "path": str(_verify(specification, f"{group}:{name}")),
                "sha256": specification["sha256"],
            }
            for name, specification in sorted(entries.items())
        }
        for group, entries in protocol["artifacts"].items()
    }
    audit = {
        "protocol": {"path": str(protocol_path), "sha256": args.protocol_sha256},
        "implementation": {
            "path": str(implementation_path.resolve()),
            "sha256": implementation[relative],
        },
        "artifacts": artifacts,
    }
    if parent_audit is not None:
        audit["engineering_retry_parent"] = parent_audit
        audit["engineering_retry"] = registered["engineering_retry"]
    return protocol, audit


def load_training_identities(manifest_paths: Iterable[Path]) -> list[ImageIdentity]:
    identities: dict[tuple[str, str], ImageIdentity] = {}
    for manifest_path in sorted(manifest_paths):
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("partition") != "train":
            raise ValueError(f"training manifest is not Train: {manifest_path}")
        dataset = str(manifest["dataset"])
        archives = [
            Path(path).resolve()
            for path in manifest.get("source_files", {})
            if Path(path).suffix.casefold() == ".zip"
        ]
        for record in manifest["records"]:
            image_id = str(record["image_key"])
            key = (dataset, image_id)
            reference = str(record["image_reference"])
            if archives:
                if len(archives) != 1:
                    raise ValueError(f"ambiguous training image archive: {manifest_path}")
                identity = ImageIdentity(
                    dataset=dataset,
                    split="train",
                    image_id=image_id,
                    archive=str(archives[0]),
                    member=reference,
                )
            else:
                identity = ImageIdentity(
                    dataset=dataset,
                    split="train",
                    image_id=image_id,
                    path=str(Path(reference).resolve()),
                )
            previous = identities.setdefault(key, identity)
            if previous != identity:
                raise ValueError(f"training image identity resolves inconsistently: {key}")
    return [identities[key] for key in sorted(identities)]


def load_formal_identities(manifest_paths: Iterable[Path]) -> list[ImageIdentity]:
    grouped: dict[tuple[str, str], dict[str, set[str]]] = {}
    for manifest_path in sorted(manifest_paths):
        manifest = json.loads(manifest_path.read_text())
        dataset = str(manifest["dataset"])
        if dataset not in EXPECTED_FORMAL_DATASETS:
            raise ValueError(f"unexpected formal perceptual-audit dataset: {dataset}")
        if manifest.get("role") != "independent_test_candidate":
            raise ValueError(f"formal manifest has the wrong role: {manifest_path}")
        split = str(manifest["split"])
        for record in manifest["records"]:
            for image in record["images"]:
                expected_sha = str(image["sha256"])
                key = (dataset, expected_sha)
                entry = grouped.setdefault(key, {"splits": set(), "paths": set()})
                entry["splits"].add(split)
                entry["paths"].add(str(Path(image["path"]).resolve()))
    identities = []
    for (dataset, expected_sha), entry in sorted(grouped.items()):
        paths = sorted(entry["paths"])
        identities.append(
            ImageIdentity(
                dataset=dataset,
                split=",".join(sorted(entry["splits"])),
                image_id=expected_sha,
                path=paths[0],
                expected_sha256=expected_sha,
                alias_paths=tuple(paths[1:]),
            )
        )
    return identities


def compute_hashes(
    identities: Iterable[ImageIdentity], *, hash_size: int, scale: int
) -> list[dict[str, Any]]:
    selected = list(identities)
    archives: dict[str, zipfile.ZipFile] = {}
    rows = []
    try:
        for identity in selected:
            if identity.archive is not None:
                archive = archives.get(identity.archive)
                if archive is None:
                    archive = zipfile.ZipFile(identity.archive)
                    archives[identity.archive] = archive
                payload = archive.read(str(identity.member))
                locator = f"{identity.archive}::{identity.member}"
            elif identity.path is not None:
                payload = Path(identity.path).read_bytes()
                locator = identity.path
            else:
                raise ValueError(f"image identity has no locator: {identity}")
            content_sha, image_hash = hash_image_bytes(
                payload, hash_size=hash_size, scale=scale
            )
            if identity.expected_sha256 is not None and content_sha != identity.expected_sha256:
                raise ValueError(f"formal image SHA-256 mismatch: {locator}")
            for alias in identity.alias_paths:
                alias_sha = hashlib.sha256(Path(alias).read_bytes()).hexdigest()
                if alias_sha != identity.expected_sha256:
                    raise ValueError(f"formal image alias SHA-256 mismatch: {alias}")
            rows.append(
                {
                    "dataset": identity.dataset,
                    "split": identity.split,
                    "image_id": identity.image_id,
                    "locator": locator,
                    "alias_paths": list(identity.alias_paths),
                    "sha256": content_sha,
                    "phash": f"{image_hash:0{hash_size * hash_size // 4}x}",
                    "phash_integer": image_hash,
                }
            )
    finally:
        for archive in archives.values():
            archive.close()
    return rows


def find_candidates(
    training_rows: list[dict[str, Any]],
    formal_rows: list[dict[str, Any]],
    *,
    radius: int,
) -> list[dict[str, Any]]:
    tree = BKTree()
    for position, row in enumerate(training_rows):
        tree.add(int(row["phash_integer"]), position)
    candidates = []
    for formal in formal_rows:
        for distance, position in tree.query(int(formal["phash_integer"]), radius):
            training = training_rows[position]
            candidates.append(
                {
                    "hamming_distance": distance,
                    "exact_sha256_match": training["sha256"] == formal["sha256"],
                    "training": {
                        key: training[key]
                        for key in ("dataset", "split", "image_id", "locator", "sha256", "phash")
                    },
                    "formal": {
                        key: formal[key]
                        for key in ("dataset", "split", "image_id", "locator", "sha256", "phash")
                    },
                }
            )
    return sorted(
        candidates,
        key=lambda row: (
            row["hamming_distance"],
            row["formal"]["dataset"],
            row["formal"]["image_id"],
            row["training"]["dataset"],
            row["training"]["image_id"],
        ),
    )


def summarize_candidates(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    by_formal_dataset: dict[str, int] = defaultdict(int)
    exact = 0
    for row in candidates:
        by_formal_dataset[row["formal"]["dataset"]] += 1
        exact += int(row["exact_sha256_match"])
    return {
        "candidate_pair_count": len(candidates),
        "exact_sha256_pair_count": exact,
        "candidate_pair_count_by_formal_dataset": dict(sorted(by_formal_dataset.items())),
        "requires_manual_review": bool(candidates),
    }


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    training_paths = [
        Path(specification["path"])
        for specification in artifact_audit["artifacts"]["training_manifests"].values()
    ]
    formal_paths = [
        Path(specification["path"])
        for specification in artifact_audit["artifacts"]["formal_manifests"].values()
    ]
    algorithm = protocol["algorithm"]
    hash_size = int(algorithm["hash_size"])
    scale = int(algorithm["scale"])
    radius = int(algorithm["maximum_hamming_distance"])
    training = compute_hashes(
        load_training_identities(training_paths), hash_size=hash_size, scale=scale
    )
    formal = compute_hashes(
        load_formal_identities(formal_paths), hash_size=hash_size, scale=scale
    )
    candidates = find_candidates(training, formal, radius=radius)
    summary = summarize_candidates(candidates)
    report = {
        "format_version": 1,
        "scope": "W24 Train versus AgMMU/AgroMind perceptual image-overlap audit",
        "status": (
            "W24_PERCEPTUAL_OVERLAP_AUDIT_PASSED"
            if not candidates
            else "W24_PERCEPTUAL_OVERLAP_AUDIT_REVIEW_REQUIRED"
        ),
        "artifact_audit": artifact_audit,
        "algorithm": algorithm,
        "training_image_count": len(training),
        "formal_image_count": len(formal),
        "summary": summary,
        "candidates": candidates,
        "policy_audit": {
            "training_partition": "train",
            "formal_datasets": sorted(EXPECTED_FORMAL_DATASETS),
            "model_forwards": 0,
            "test_forwards": 0,
            "parameter_updates": 0,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ("status", "summary")}, indent=2))


if __name__ == "__main__":
    main()
