"""Corrected GPU5 relocation for the accumulation-32/128 blind output run.

V1 safely stopped during registration because it wrapped the intermediate
loader rather than the public-source loader used by the original runner.  This
version keeps every scientific setting unchanged and corrects only that
process-local registration adapter.
"""

from __future__ import annotations

import os
from pathlib import Path

from scripts import evaluate_w35_accum32_horizon128_outputs as original
from scripts import evaluate_w35_accum32_horizon128_outputs_gpu5_v1 as prior


GPU_INDEX = prior.GPU_INDEX
GPU_UUID = prior.GPU_UUID
HISTORICAL_GPU_UUID = prior.HISTORICAL_GPU_UUID
OUTPUT = "outputs/w35_accum32_horizon128_monitor_outputs_gpu5_20260911_v2"
LOGDIR = "logs/w35_accum32_horizon128_monitor_outputs_gpu5_20260911_v2"
SCRIPT = "scripts/evaluate_w35_accum32_horizon128_outputs_gpu5_v2.py"
TEST = "tests/test_w35_accum32_horizon128_outputs_gpu5_v2.py"
PRIOR_SCRIPT = prior.SCRIPT

_historical_public_loader = original.source.load_registration


def relocated_fixed(fixed: dict) -> dict:
    return {
        **fixed,
        "gpu_uuid": GPU_UUID,
        "output": OUTPUT,
        "logdir": LOGDIR,
        "gpu_lock": LOGDIR + "/run.lock",
    }


def relocated_implementation(implementation: tuple[str, ...]) -> tuple[str, ...]:
    return (SCRIPT, TEST, PRIOR_SCRIPT, *implementation)


def load_historical_public_registration(path: Path, digest: str, mode: str):
    """Validate immutable GPU2 inputs, then restore GPU5 before any CUDA use."""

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
    original.FIXED = relocated_fixed(original.FIXED)
    original.IMPLEMENTATION = relocated_implementation(original.IMPLEMENTATION)
    original.require_exited = prior.require_historical_training_exited
    original.source.load_registration = load_historical_public_registration
    original.training_runner.ensure_gpu = prior.ensure_gpu5


def main(argv=None) -> None:
    activate_relocation()
    original.main(argv)


if __name__ == "__main__":
    main()
