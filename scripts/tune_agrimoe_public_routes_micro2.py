#!/usr/bin/env python3
"""Registered micro2/accum64 profile: same32 updates and4096 exposures per arm."""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
from scripts import tune_agrimoe_public_routes_dev as pilot


@contextmanager
def micro2_profile():
    budget, files = pilot.BUDGET, pilot.FILES
    pilot.BUDGET = {**budget, "micro_batch": 2, "accumulation": 64}
    pilot.FILES = {
        **files,
        "microbatch_resource_api": Path("scripts/tune_agrimoe_public_routes_micro2.py"),
    }
    try:
        yield pilot
    finally:
        pilot.BUDGET, pilot.FILES = budget, files


if __name__ == "__main__":
    with micro2_profile() as runner:
        runner.main()
