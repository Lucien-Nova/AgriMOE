"""GPU5 relocation of the registered accumulation-32/128 blind output run.

The training lineage, candidate tensors, 332-row input plan, decoder, seed, and
review gates are inherited unchanged from the independently audited GPU2
runner.  Only the execution GPU and fresh output/log paths differ.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from scripts import evaluate_w35_accum32_horizon128_outputs as original
from scripts.w35_summary_lr_resource_v2 import (
    process_with_ancestry,
    resource_readiness,
    root_identity,
)


GPU_INDEX = "5"
GPU_UUID = "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82"
HISTORICAL_GPU_UUID = original.FIXED["gpu_uuid"]
OUTPUT = "outputs/w35_accum32_horizon128_monitor_outputs_gpu5_20260911_v1"
LOGDIR = "logs/w35_accum32_horizon128_monitor_outputs_gpu5_20260911_v1"
SCRIPT = "scripts/evaluate_w35_accum32_horizon128_outputs_gpu5_v1.py"
TEST = "tests/test_w35_accum32_horizon128_outputs_gpu5_v1.py"

_historical_public_loader = original.shared.load_registration


def relocated_fixed(fixed: dict) -> dict:
    """Return the original contract with only device and artifact paths moved."""

    return {
        **fixed,
        "gpu_uuid": GPU_UUID,
        "output": OUTPUT,
        "logdir": LOGDIR,
        "gpu_lock": LOGDIR + "/run.lock",
    }


def relocated_implementation(implementation: tuple[str, ...]) -> tuple[str, ...]:
    return (SCRIPT, TEST, *implementation)


def ensure_gpu5(config: dict, *, starting: bool) -> dict:
    """Require the registered physical GPU5 and reject unknown cotenants."""

    uuid, free = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                GPU_INDEX,
                "--query-gpu=uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .split(",")
    )
    if uuid.strip() != config["gpu_uuid"] or config["gpu_uuid"] != GPU_UUID:
        raise PermissionError("Wrong physical GPU5")
    processes = []
    lines = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    for line in lines:
        process_gpu, pid_text = (value.strip() for value in line.split(","))
        if process_gpu == config["gpu_uuid"]:
            processes.append(process_with_ancestry(int(pid_text)))
    snapshot = resource_readiness(
        config,
        int(free),
        processes,
        suite_root=root_identity(config["allowed_cotenant_suite"]),
        own_pid=os.getpid(),
        starting=starting,
    )
    if not snapshot["ready"]:
        raise RuntimeError(f"GPU5 no longer safely available to this experiment: {snapshot}")
    return snapshot


def require_historical_training_exited(entry: dict) -> None:
    """The consumed training launch remains a historical GPU2 artifact."""

    launch = original.source.read_bound(entry)
    original.source.require_fields(
        launch, {"gpu_uuid": HISTORICAL_GPU_UUID}, "Bound training process"
    )
    original.terminal.wait_for_exit(launch, False)


def load_historical_public_registration(path: Path, digest: str, mode: str):
    """Validate the immutable GPU2 public source without changing CUDA visibility.

    The historical loader only compares the environment string and performs no
    CUDA operation.  Restore GPU5 visibility before model imports or execution.
    """

    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if mode == "cpu" else HISTORICAL_GPU_UUID
    try:
        return _historical_public_loader(path, digest, mode)
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous


def activate_relocation() -> None:
    """Install process-local overrides; no bound source file is modified."""

    original.FIXED = relocated_fixed(original.FIXED)
    original.IMPLEMENTATION = relocated_implementation(original.IMPLEMENTATION)
    original.require_exited = require_historical_training_exited
    original.shared.load_registration = load_historical_public_registration
    original.training_runner.ensure_gpu = ensure_gpu5


def main(argv=None) -> None:
    activate_relocation()
    original.main(argv)


if __name__ == "__main__":
    main()
