#!/usr/bin/env python3
"""GPU4-only entry point for newly registered native Dense joint experiments."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts import native_dense_joint_pilot_gpu5 as joint

GPU4_UUID = "GPU-a680361b-b871-e0f3-0e03-2e317749d1b6"


def validate_gpu4(config: dict, visible_gpu: str | None):
    if config.get("gpu_uuid") != GPU4_UUID or visible_gpu != GPU4_UUID:
        raise PermissionError("Subsequent tuning experiments may run only on physical GPU4")
    if (
        config.get("status") != "NATIVE_DENSE_JOINT_PILOT_REGISTERED"
        or config.get("test_allowed") is not False
    ):
        raise PermissionError("A new Train-only registered joint experiment is required")
    if not isinstance(config.get("data_manifest"), dict):
        raise ValueError("GPU4 experiment must bind its data manifest SHA-256")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if joint.digest(args.config) != args.sha256:
        raise ValueError("GPU4 experiment configuration changed")
    config = json.loads(args.config.read_text())
    validate_gpu4(config, os.environ.get("CUDA_VISIBLE_DEVICES"))
    manifest = joint.checked(config["data_manifest"])
    if manifest != (joint.ROOT / config["data_output"] / "manifest.json").resolve():
        raise ValueError("Registered GPU4 source data/output paths differ")
    for spec in config["implementation"]:
        joint.checked(spec)
    config["config_sha256"] = args.sha256
    # Hardware-only, subprocess-local binding. Do not edit the source used by
    # the still-running GPU5 experiment or override a registered checkpoint.
    joint.native.GPU5_UUID = GPU4_UUID
    joint.train(config)


if __name__ == "__main__":
    main()
