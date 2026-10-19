#!/usr/bin/env python3
"""Wait for registered W24 v7 inputs, then finalize efficiency-v2 paper evidence."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from agrimoe.data.stage4_cache import sha256_file
from scripts import aggregate_uft_r2s_w24_v7_paper_evidence as base
from scripts import aggregate_uft_r2s_w24_v7_paper_evidence_v2 as aggregate
from scripts import train_uft_r2s_w24_progressive_unfreeze as workspace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    return parser.parse_args()


def required_outputs() -> list[Path]:
    paths = [
        workspace.resolve_workspace_path(specification["result"])
        for specification in base.FORMAL_SPECS.values()
    ]
    paths.extend(
        workspace.resolve_workspace_path(relative)
        for relative in (
            "AgriMoE/outputs/uft_r2s_w24_v7_development_robustness_v2/result.json",
            aggregate.V2_EFFICIENCY_PATH,
            "AgriMoE/outputs/uft_r2s_w24_v7_claim_boundaries_v1/result.json",
            "AgriMoE/outputs/uft_r2s_w24_v7_project_comparisons_v1/agromind_exact_retained.json",
        )
    )
    return paths


def main() -> None:
    args = parse_args()
    if args.poll_seconds <= 0 or sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("invalid paper-evidence v2 waiter arguments")
    protocol = json.loads(args.protocol.read_text())
    output = workspace.resolve_workspace_path(protocol["execution"]["output"])
    while not output.exists():
        missing = [path for path in required_outputs() if not path.exists()]
        if missing:
            print(f"waiting for {len(missing)} paper-evidence v2 inputs", flush=True)
            time.sleep(args.poll_seconds)
            continue
        command = [
            sys.executable,
            "-m",
            "scripts.aggregate_uft_r2s_w24_v7_paper_evidence_v2",
            "--protocol",
            str(args.protocol.resolve()),
            "--protocol-sha256",
            args.protocol_sha256,
            "--output",
            str(output),
            "--require-complete",
        ]
        completed = subprocess.run(command, cwd=workspace.CODE_ROOT)
        if completed.returncode:
            raise RuntimeError(
                f"paper-evidence v2 finalization failed with exit code {completed.returncode}"
            )
        return


if __name__ == "__main__":
    main()
