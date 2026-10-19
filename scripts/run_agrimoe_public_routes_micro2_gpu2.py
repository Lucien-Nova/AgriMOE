#!/usr/bin/env python3
"""Bounded GPU2 sharing for the same-budget micro2 public-route pilot."""
from __future__ import annotations
import argparse
import fcntl
import json
from pathlib import Path
from scripts import run_gpu2_shared_agrimoe_v2 as resource
from scripts import tune_agrimoe_public_routes_micro2 as profile
from scripts.prepare_w35_candidate_head_pilot import digest
from scripts.tune_agrimoe_adaptation_warmup_dev import write_json

ROOT = profile.pilot.ROOT
GPU2 = resource.base.GPU2


def checked(spec):
    path = Path(spec["path"])
    path = path if path.is_absolute() else ROOT / path
    if path.is_symlink() or digest(path) != spec["sha256"]:
        raise ValueError(f"Execution artifact changed: {path}")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execution-config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    c = json.loads(
        checked({"path": str(a.execution_config.resolve()), "sha256": a.sha256}).read_text()
    )
    if (
        c.get("status") != "PUBLIC_ROUTES_MICRO2_GPU2_SHARED_REGISTERED"
        or c.get("gpu_uuid") != GPU2
        or c.get("user_authorized_sharing") is not True
        or c.get("memory_fraction") != 0.28
        or c.get("load_min_free_mib") != 17500
        or c.get("resident_min_free_mib") != 4000
    ):
        raise PermissionError("Bounded registered micro2 GPU2 execution required")
    for spec in c["implementation"]:
        checked(spec)
    spec = c["scientific_registration"]
    scientific = checked(spec)
    config = json.loads(scientific.read_text())
    with profile.micro2_profile() as pilot:
        out = Path(config["output_dir"])
        pilot.validate_registration(config, out, GPU2)
        observed = resource.check_resources(c)
        if a.check:
            print(
                json.dumps({"status": "MICRO2_SHARED_PREFLIGHT_PASS", "resources": observed}),
                flush=True,
            )
            return
        with (ROOT / "logs/.agrimoe_public_routes_gpu2.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            import torch

            torch.cuda.set_per_process_memory_fraction(c["memory_fraction"])
            resource_before, arm_before = pilot.resource_check, pilot._run_arm

            def gate(*, initial=False):
                return resource.check_resources(c, resident=not initial)

            def run_arm(arm, paths, parent, train, calibration, output):
                gate(initial=True)
                receipt = {
                    "execution_config_sha256": a.sha256,
                    "micro_batch": 2,
                    "accumulation": 64,
                    "effective_batch": 128,
                    "memory_fraction": 0.28,
                    "user_authorized_sharing": True,
                }
                if not (output / "resource_amendment.json").exists():
                    write_json(output / "resource_amendment.json", receipt)
                return arm_before(arm, paths, parent, train, calibration, output)

            pilot.resource_check, pilot._run_arm = gate, run_arm
            try:
                pilot.main(
                    [
                        "--mode",
                        "run",
                        "--verify-data",
                        "--config",
                        str(scientific),
                        "--config-sha256",
                        spec["sha256"],
                        "--output-dir",
                        str(out),
                        "--gpu-uuid",
                        GPU2,
                        "--authorize-gpu-uuid",
                        GPU2,
                    ]
                )
            except Exception as error:
                if out.exists():
                    write_json(
                        out / "failure.json",
                        {
                            "status": "FAILED_NO_RESULT_CLAIM",
                            "error_type": type(error).__name__,
                            "automatic_retry": False,
                        },
                    )
                raise
            finally:
                pilot.resource_check, pilot._run_arm = resource_before, arm_before


if __name__ == "__main__":
    main()
