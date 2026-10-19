#!/usr/bin/env python3
"""Wait for an idle authorized A40, then launch the W24 v7 efficiency retry."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from agrimoe.data.stage4_cache import sha256_file
from scripts import benchmark_uft_r2s_w24_v7_efficiency as benchmark
from scripts import train_uft_r2s_w24_progressive_unfreeze as workspace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.poll_seconds <= 0 or sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("invalid efficiency retry waiter arguments")
    protocol = json.loads(args.protocol.read_text())
    output = workspace.resolve_workspace_path(protocol["execution"]["output"])
    allowed = protocol["hardware"]["allowed_physical_gpu_indices"]
    while not output.exists():
        selected = None
        for physical_index in allowed:
            gpu = benchmark.query_gpu(int(physical_index))
            if (
                gpu["name"] == protocol["hardware"]["required_gpu_name"]
                and gpu["utilization_percent"]
                <= int(protocol["hardware"]["maximum_preload_utilization_percent"])
                and gpu["memory_used_mib"]
                <= int(protocol["hardware"]["maximum_preload_memory_used_mib"])
            ):
                selected = int(physical_index)
                break
        if selected is None:
            print("waiting: no GPU satisfies the frozen idle gate", flush=True)
            time.sleep(args.poll_seconds)
            continue
        command = [
            sys.executable,
            "-m",
            "scripts.benchmark_uft_r2s_w24_v7_efficiency_v2",
            "--protocol",
            str(args.protocol.resolve()),
            "--protocol-sha256",
            args.protocol_sha256,
            "--output",
            str(output),
            "--physical-gpu-index",
            str(selected),
        ]
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = str(selected)
        completed = subprocess.run(command, cwd=workspace.CODE_ROOT, env=environment)
        if completed.returncode:
            raise RuntimeError(
                f"efficiency retry failed with exit code {completed.returncode}; automatic retry is disabled"
            )
        return


if __name__ == "__main__":
    main()
