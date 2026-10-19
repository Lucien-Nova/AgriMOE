#!/usr/bin/env python3
"""Wait for all frozen W24 v7 evidence, then run the registered aggregator."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any


WORKSPACE_ROOT = Path("/home/remote/lichen/code/AgriMoE")
CODE_ROOT = WORKSPACE_ROOT / "AgriMoE"
REGISTRY = (
    WORKSPACE_ROOT
    / "实验方案/AgriMoE_UFT-R2-S_W24_v7论文证据聚合冻结注册表_v1.json"
)
REGISTRY_SHA256 = "9f397dadaf266c579ed94af647c238f790b809c18a455b156732c5c1579f5852"
PYTHON = Path("/home/remote/anaconda3/envs/GFM/bin/python")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=60)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def workspace_path(relative: str) -> Path:
    return WORKSPACE_ROOT / relative


def load_registry() -> dict[str, Any]:
    observed = sha256_file(REGISTRY)
    if observed != REGISTRY_SHA256:
        raise RuntimeError(f"paper evidence registry SHA changed: {observed}")
    registry = json.loads(REGISTRY.read_text())
    if registry.get("status") != "W24_V7_PAPER_EVIDENCE_AGGREGATION_FROZEN":
        raise RuntimeError("paper evidence registry status changed")
    for label, specification in registry["implementation"].items():
        path = workspace_path(specification["path"])
        if sha256_file(path) != specification["sha256"]:
            raise RuntimeError(f"registered implementation changed: {label}")
    return registry


def required_outputs(registry: dict[str, Any]) -> list[Path]:
    paths = [workspace_path(value) for value in registry["required_v7_formal_results"].values()]
    paths.extend(
        workspace_path(specification["path"])
        for specification in registry["required_supporting_results"].values()
    )
    return paths


def finalize(registry: dict[str, Any]) -> int:
    output = workspace_path(registry["execution"]["output"])
    command = [
        str(PYTHON),
        "-m",
        "scripts.aggregate_uft_r2s_w24_v7_paper_evidence",
        "--require-complete",
        "--output",
        str(output),
    ]
    return subprocess.run(command, cwd=CODE_ROOT, check=False).returncode


def main() -> None:
    args = parse_args()
    if args.poll_seconds <= 0:
        raise ValueError("poll interval must be positive")
    while True:
        registry = load_registry()
        output = workspace_path(registry["execution"]["output"])
        if output.exists():
            print(f"paper evidence already finalized: {output}", flush=True)
            return
        missing = [path for path in required_outputs(registry) if not path.exists()]
        if not missing:
            print("all registered files exist; running strict final aggregation", flush=True)
            if finalize(registry) == 0:
                return
            print("strict aggregation is not ready; retaining all inputs", flush=True)
        elif args.once:
            print(
                "waiting for registered outputs: "
                + ", ".join(str(path) for path in missing),
                flush=True,
            )
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
