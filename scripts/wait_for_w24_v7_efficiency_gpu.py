#!/usr/bin/env python3
"""Wait for an idle A40, then launch the frozen W24 v7 efficiency runner."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path


PROTOCOL = Path(
    "/home/remote/lichen/code/AgriMoE/实验方案/"
    "AgriMoE_UFT-R2-S_W24_v7非Test端到端效率预注册协议_v1.json"
)
PROTOCOL_SHA256 = "4fc16a720df559666253e191d52cbdc4039a981dc1600aac6709b8b762dbf6ab"
OUTPUT = Path(
    "/home/remote/lichen/code/AgriMoE/AgriMoE/outputs/"
    "uft_r2s_w24_v7_efficiency_v1/result.json"
)
PYTHON = Path("/home/remote/anaconda3/envs/GFM/bin/python")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=30)
    return parser.parse_args()


def idle_gpu() -> int | None:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    for line in completed.stdout.splitlines():
        index, name, used_mib, utilization = [value.strip() for value in line.split(",")]
        if (
            name == "NVIDIA A40"
            and int(used_mib) <= 2048
            and int(utilization) <= 5
        ):
            return int(index)
    return None


def run_benchmark(physical_gpu_index: int) -> int:
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(physical_gpu_index)
    command = [
        str(PYTHON),
        "-m",
        "scripts.benchmark_uft_r2s_w24_v7_efficiency",
        "--protocol",
        str(PROTOCOL),
        "--protocol-sha256",
        PROTOCOL_SHA256,
        "--output",
        str(OUTPUT),
        "--physical-gpu-index",
        str(physical_gpu_index),
    ]
    return subprocess.run(command, env=environment, check=False).returncode


def run_benchmark_once(physical_gpu_index: int) -> None:
    return_code = run_benchmark(physical_gpu_index)
    if return_code != 0:
        raise RuntimeError(
            f"frozen efficiency runner failed with exit code {return_code}; "
            "refusing an automatic measurement retry"
        )


def main() -> None:
    args = parse_args()
    if args.poll_seconds <= 0:
        raise ValueError("poll interval must be positive")
    while not OUTPUT.exists():
        physical_gpu_index = idle_gpu()
        if physical_gpu_index is not None:
            print(f"launching on physical GPU {physical_gpu_index}", flush=True)
            run_benchmark_once(physical_gpu_index)
            return
        elif args.once:
            print("waiting: no GPU satisfies the frozen idle gate", flush=True)
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
