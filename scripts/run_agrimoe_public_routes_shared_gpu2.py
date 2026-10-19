#!/usr/bin/env python3
"""Registered shared-GPU2 launcher for the public-route development experiment."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path

from scripts import run_gpu2_shared_agrimoe_v2 as shared
from scripts import tune_agrimoe_public_routes_dev as pilot
from scripts.prepare_w35_candidate_head_pilot import digest
from scripts.tune_agrimoe_adaptation_warmup_dev import write_json

ROOT = pilot.ROOT
GPU2 = shared.base.GPU2


def checked(spec):
    p = Path(spec["path"])
    p = p if p.is_absolute() else ROOT / p
    if p.is_symlink() or digest(p) != spec["sha256"]:
        raise ValueError(f"Registered artifact changed: {p}")
    return p


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execution-config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    execution = json.loads(
        checked({"path": str(a.execution_config.resolve()), "sha256": a.sha256}).read_text()
    )
    if (
        execution.get("status") != "PUBLIC_ROUTES_GPU2_SHARED_REGISTERED"
        or execution.get("gpu_uuid") != GPU2
        or execution.get("user_authorized_sharing") is not True
        or execution.get("memory_fraction") != 0.4
        or execution.get("load_min_free_mib") != 24000
        or execution.get("resident_min_free_mib") != 6000
        or not execution.get("approved_owner_uids")
    ):
        raise PermissionError("Explicit bounded GPU2 shared execution required")
    for spec in execution["implementation"]:
        checked(spec)
    scientific = execution["scientific_registration"]
    path = checked(scientific)
    config = json.loads(path.read_text())
    output = Path(config["output_dir"])
    pilot.validate_registration(config, output, GPU2)
    resources = shared.check_resources(execution)
    if a.check:
        print(
            json.dumps({"status": "PUBLIC_ROUTES_SHARED_PREFLIGHT_PASS", "resources": resources}),
            flush=True,
        )
        return
    receipt = {
        "execution_registration_path": str(a.execution_config.resolve()),
        "execution_registration_sha256": a.sha256,
        "user_authorized_sharing": True,
        "gpu_uuid": GPU2,
        "memory_fraction": 0.4,
        "approved_owner_uids": execution["approved_owner_uids"],
    }
    lock = ROOT / "logs/.agrimoe_public_routes_gpu2.lock"
    with lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        shared.check_resources(execution)
        import torch

        torch.cuda.set_per_process_memory_fraction(execution["memory_fraction"])
        resource_before = pilot.resource_check
        arm_before = pilot._run_arm

        def resource(*, initial=False):
            return shared.check_resources(execution, resident=not initial)

        def arm(name, paths, parent, train, calibration, out):
            resource(initial=True)
            if not (out / "resource_amendment.json").exists():
                write_json(out / "resource_amendment.json", receipt)
            return arm_before(name, paths, parent, train, calibration, out)

        pilot.resource_check = resource
        pilot._run_arm = arm
        try:
            pilot.main(
                [
                    "--mode",
                    "run",
                    "--verify-data",
                    "--config",
                    str(path),
                    "--config-sha256",
                    scientific["sha256"],
                    "--output-dir",
                    str(output),
                    "--gpu-uuid",
                    GPU2,
                    "--authorize-gpu-uuid",
                    GPU2,
                ]
            )
        except Exception as error:
            if output.exists():
                write_json(
                    output / "failure.json",
                    {
                        "status": "FAILED_NO_RESULT_CLAIM",
                        "error_type": type(error).__name__,
                        "automatic_retry": False,
                    },
                )
            raise
        finally:
            pilot.resource_check = resource_before
            pilot._run_arm = arm_before


if __name__ == "__main__":
    main()
