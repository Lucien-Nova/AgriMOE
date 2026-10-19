#!/usr/bin/env python3
"""Export one Stage 2 attention snapshot to JSON statistics and an SVG heatmap."""

from __future__ import annotations

import argparse
from pathlib import Path

from agrimoe.evaluation import export_attention_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-index", type=int, default=0)
    args = parser.parse_args()
    summary = export_attention_snapshot(
        args.snapshot,
        args.output_dir,
        args.sample_index,
    )
    print(f"exported attention for {len(summary['sample_ids'])} samples")


if __name__ == "__main__":
    main()
