#!/usr/bin/env python3
"""UUID representation compatibility only; scientific E2 pilot unchanged."""
from __future__ import annotations
import os
import fcntl
import re
import uuid
from contextlib import contextmanager
from pathlib import Path
from scripts import tune_agrimoe_adaptation_warmup_dev as original


def normalized_gpu_uuid(value):
    if hasattr(value, "bytes"):
        result = str(uuid.UUID(bytes=bytes(value.bytes)))
    elif isinstance(value, str):
        result = value.removeprefix("GPU-")
        result = str(uuid.UUID(result))
    else:
        raise ValueError("CUDA UUID cannot be normalized")
    return "GPU-" + result


@contextmanager
def compatible_gpu_lease(device_uuid):
    original.require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == device_uuid,
        "CUDA_VISIBLE_DEVICES must equal registered UUID",
    )
    lock = Path("/tmp") / f"agrimoe-warmup-dev-{device_uuid}.lock"
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original.assert_exclusive(device_uuid, initial=True)
        torch = original.torch
        original.require(
            torch.cuda.is_available() and torch.cuda.device_count() == 1, "one CUDA GPU required"
        )
        original.require(
            torch.cuda.is_bf16_supported(), "registered BF16 training requires hardware support"
        )
        observed = normalized_gpu_uuid(getattr(torch.cuda.get_device_properties(0), "uuid", None))
        original.require(observed == device_uuid, "PyTorch GPU UUID differs")
        yield


# Register the compatibility source as an additional pinned input; never alter old registrations.
original.FILES = {
    **original.FILES,
    "uuid_compatibility_api": Path("scripts/tune_agrimoe_adaptation_warmup_dev_v2.py"),
}
original.exclusive_gpu = compatible_gpu_lease

if __name__ == "__main__":
    original.main()
