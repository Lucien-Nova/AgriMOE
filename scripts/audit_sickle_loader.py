#!/usr/bin/env python3
"""Run a bounded SICKLE toy-loader audit without starting model training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agrimoe.data import MultimodalCollator, SickleTemporalDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-acquisitions", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report: dict[str, object] = {"root": str(args.root.resolve()), "splits": {}}
    for split in ("train", "val"):
        dataset = SickleTemporalDataset(
            args.root,
            split,
            max_acquisitions=args.max_acquisitions,
            quality_candidate_multiplier=1,
        )
        sample = dataset[0]
        optical = sample.to_unified("S2")
        # Collation verifies that a real SICKLE acquisition satisfies the Stage 1/2 MSI contract.
        batch = MultimodalCollator()([optical])
        report["splits"][split] = {
            "samples": len(dataset),
            "checked_sample_id": sample.sample_id,
            "sensor_shapes": {
                sensor: list(tensor.shape) for sensor, tensor in sample.sensor_data.items()
            },
            "raw_acquisition_counts": sample.metadata["raw_acquisition_counts"],
            "retained_acquisition_counts": sample.metadata["retained_acquisition_counts"],
            "s2_dates": [value.isoformat() if value else None for value in sample.dates["S2"]],
            "stage1_msi_modality_present": bool(batch.modality_mask[0, 1]),
            "target_crop": sample.target["crop"],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
