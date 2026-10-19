#!/usr/bin/env python3
"""Audit extracted BigEarthNet-S2 V2 files, labels, splits and loader output."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from agrimoe.data import BIGEARTHNET_V2_CLASSES, BigEarthNetMSIPatchDataset

_LOCAL_TO_OFFICIAL_SPLIT = {"train": "train", "val": "validation", "test": "test"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    label_index = json.loads(args.labels.read_text())
    data_root = Path(manifest["data_root"])
    bands = tuple(manifest["bands"])
    records = manifest["patches"]
    missing_files: list[str] = []
    split_mismatches: list[str] = []
    class_counts = Counter()
    for record in records:
        patch_id = record["patch_id"]
        label_record = label_index["records"].get(patch_id)
        if label_record is None:
            raise KeyError(f"label index has no selected patch: {patch_id}")
        expected_official = _LOCAL_TO_OFFICIAL_SPLIT[record["split"]]
        if label_record["official_split"] != expected_official:
            split_mismatches.append(patch_id)
        class_counts.update(label_record["labels"])
        for band in bands:
            path = data_root / patch_id / f"{patch_id}_{band}.tif"
            if not path.is_file():
                missing_files.append(str(path))
    if missing_files:
        raise FileNotFoundError(f"missing {len(missing_files)} selected bands: {missing_files[:3]}")
    if split_mismatches:
        raise ValueError(f"official split mismatch for {split_mismatches[:3]}")

    split_reports = {}
    for split in ("train", "val", "test"):
        dataset = BigEarthNetMSIPatchDataset(
            args.manifest,
            split,
            include_derived_rgb=True,
            label_index_path=args.labels,
        )
        sample = dataset[0]
        if sample.target.shape != (len(BIGEARTHNET_V2_CLASSES),):
            raise ValueError(f"invalid V2 target shape for {sample.sample_id}")
        if not torch.isfinite(sample.msi).all() or not 0.0 <= float(sample.msi.min()):
            raise ValueError(f"invalid normalized MSI values for {sample.sample_id}")
        split_reports[split] = {
            "samples": len(dataset),
            "checked_patch": sample.sample_id,
            "msi_shape": list(sample.msi.shape),
            "rgb_shape": list(sample.rgb.shape),
            "positive_labels": int(sample.target.sum()),
            "wavelengths_nm": sample.wavelengths["msi"].tolist(),
        }

    missing_classes = sorted(set(BIGEARTHNET_V2_CLASSES).difference(class_counts))
    if missing_classes:
        raise ValueError(f"selected subset has no examples for classes: {missing_classes}")
    report = {
        "format_version": 1,
        "manifest": str(args.manifest.resolve()),
        "labels": str(args.labels.resolve()),
        "patch_count": len(records),
        "band_file_count": len(records) * len(bands),
        "missing_file_count": 0,
        "split_mismatch_count": 0,
        "class_counts": dict(class_counts),
        "splits": split_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
