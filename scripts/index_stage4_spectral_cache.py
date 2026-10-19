#!/usr/bin/env python3
"""Create integrity-checked read-only references to Stage-4 spectral caches."""

from __future__ import annotations

import argparse
import json
import typing
from pathlib import Path

import torch

from agrimoe.data.formal import formal_text_sha256
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

SOURCE_KEYS = {
    ("BigEarthNet-S2", "train"): ("train",),
    ("BigEarthNet-S2", "development"): ("val",),
    ("SICKLE", "train"): ("train_rgb", "train_msi"),
    ("SICKLE", "development"): ("calibration_rgb", "calibration_msi"),
    ("WHU-Hi-HongHu", "train"): ("train_rgb", "train_hsi"),
    ("WHU-Hi-HongHu", "development"): ("calibration_rgb", "calibration_hsi"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def modality_ids(sample: typing.Any) -> list[int]:
    return sorted(set(int(value) for value in sample.stage2.modality_ids.tolist()))


def verify_sample(
    sample: typing.Any, record: dict[str, typing.Any], expected_id: str
) -> None:
    if sample.stage2.sample_id != expected_id:
        raise ValueError(f"spectral sample ID mismatch: {expected_id}")
    if sample.stage2.semantics.task_id != record["task_id"]:
        raise ValueError(f"spectral task mismatch: {expected_id}")
    if formal_text_sha256(sample.question) != record["question_sha256"]:
        raise ValueError(f"spectral question mismatch: {expected_id}")
    if formal_text_sha256(sample.answer) != record["answer_sha256"]:
        raise ValueError(f"spectral answer mismatch: {expected_id}")


def source_for_dataset(manifest: dict[str, typing.Any], dataset: str) -> Path:
    marker = {
        "BigEarthNet-S2": "bigearthnet_vlm_cache.pt",
        "SICKLE": "train_calibration_test_cache.pt",
        "WHU-Hi-HongHu": "honghu_development_cache.pt",
    }[dataset]
    matches = [Path(path) for path in manifest["source_caches"] if path.endswith(marker)]
    if len(matches) != 1:
        raise ValueError(f"cannot identify source cache for {dataset}")
    return matches[0]


def build_index(manifest_path: Path) -> dict[str, typing.Any]:
    manifest = json.loads(manifest_path.read_text())
    index: dict[str, typing.Any] = {
        "format_version": 1,
        "scope": "Stage-4 read-only spectral cache references",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "sources": {},
        "partitions": {},
    }
    loaded: dict[Path, dict[str, typing.Any]] = {}
    try:
        for partition in ("train", "development"):
            index["partitions"][partition] = {}
            for dataset, records in manifest[partition].items():
                source_path = source_for_dataset(manifest, dataset)
                if source_path not in loaded:
                    loaded[source_path] = typing.cast(
                        dict[str, typing.Any],
                        torch.load(source_path, map_location="cpu", weights_only=False),
                    )
                payload = loaded[source_path]
                keys = SOURCE_KEYS[(dataset, partition)]
                if any(len(payload[key]) != len(records) for key in keys):
                    raise ValueError(f"spectral source count mismatch: {dataset}/{partition}")
                references = []
                for index_number, record in enumerate(records):
                    expected_ids = (
                        [record["sample_id"]]
                        if "sample_id" in record
                        else [view["sample_id"] for view in record["views"]]
                    )
                    for key, expected_id in zip(keys, expected_ids):
                        sample = payload[key][index_number]
                        verify_sample(sample, record, expected_id)
                        expected_modalities = (
                            record["modality_ids"]
                            if "sample_id" in record
                            else next(
                                view["modality_ids"]
                                for view in record["views"]
                                if view["sample_id"] == expected_id
                            )
                        )
                        if modality_ids(sample) != expected_modalities:
                            raise ValueError(f"spectral modality mismatch: {expected_id}")
                        references.append(
                            {
                                "source_key": key,
                                "source_index": index_number,
                                "sample_id": expected_id,
                                # Keep task identity per record because SICKLE interleaves
                                # crop-identification and temporal-growth tasks in one source.
                                "task_id": record["task_id"],
                            }
                        )
                index["partitions"][partition][dataset] = references
                index["sources"][str(source_path)] = {
                    "sha256": sha256_file(source_path),
                    "read_only": True,
                }
    finally:
        loaded.clear()
    index["passed"] = True
    return index


def main() -> None:
    args = parse_args()
    if args.output.exists():
        existing = json.loads(args.output.read_text())
        if existing["manifest_sha256"] == sha256_file(args.manifest) and all(
            Path(path).is_file() and sha256_file(Path(path)) == item["sha256"]
            for path, item in existing["sources"].items()
        ):
            print(json.dumps({"reused": True, "passed": existing["passed"]}, indent=2))
            return
        raise FileExistsError("spectral cache index exists but fails integrity checks")
    index = build_index(args.manifest)
    atomic_write_json(args.output, index)
    print(json.dumps({"reused": False, "passed": index["passed"]}, indent=2))


if __name__ == "__main__":
    main()
