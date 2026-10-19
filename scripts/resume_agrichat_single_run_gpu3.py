#!/usr/bin/env python3
"""Hardware-only AgriChat Test continuation on GPU3; retain the original Test identity."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts import run_external_single_run_formal_test as runner

ROOT = Path(__file__).resolve().parents[1]
GPU3_UUID = "GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75"
MODEL_ID = "agrichat_7b"


def validate_config(config: dict, script: Path):
    if (
        config.get("status") != "AGRICHAT_GPU3_HARDWARE_ONLY_RESUME_REGISTERED"
        or config.get("model_id") != MODEL_ID
        or config.get("execution_gpu_uuid") != GPU3_UUID
        or config.get("test_allowed") is not True
        or config.get("holdout_allowed") is not False
        or config.get("implementation")
        != {
            "path": "scripts/resume_agrichat_single_run_gpu3.py",
            "sha256": runner.digest(script),
        }
    ):
        raise PermissionError("AgriChat GPU3 continuation contract differs")


def verify_lock(config: dict):
    path = ROOT / config["parent_lock"]
    if runner.digest(path) != config["parent_lock_sha256"]:
        raise ValueError("Original external Test lock changed")
    script = ROOT / "scripts/run_external_single_run_formal_test.py"
    if runner.digest(script) != config["current_runner_sha256"]:
        raise ValueError("Registered hardware-override runner changed")
    old_entry = {
        "path": "scripts/run_external_single_run_formal_test.py",
        "sha256": config["old_runner_sha256"],
    }
    if old_entry not in json.loads(path.read_text())["implementation"]:
        raise ValueError("Parent implementation registration differs")
    original = runner.checked

    def amended(item):
        return script if item == old_entry else original(item)

    runner.checked = amended
    lock, sha = runner.load_lock(path, config["parent_lock_sha256"])
    job = lock["jobs"][MODEL_ID]
    output = runner.resolve(job["output"])
    identity = {
        "lock_sha256": sha,
        "model_id": MODEL_ID,
        "seed": runner.SEED,
        "checkpoint_sha256": job["checkpoint_artifact"]["sha256"],
        "gpu_uuid": job["gpu_uuid"],
    }
    if json.loads((output / "execution_identity.json").read_text()) != identity:
        raise ValueError("Original checkpoint/prefix execution identity changed")
    return lock, sha


def install_existing_timm_import_compatibility():
    import timm.data

    # Same discovery-only shim used by the previous frozen AgriChat worker.
    if not hasattr(timm.data, "ImageNetInfo"):
        timm.data.ImageNetInfo = type("ImageNetInfo", (), {})
    if not hasattr(timm.data, "infer_imagenet_subset"):
        timm.data.infer_imagenet_subset = lambda *args, **kwargs: None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("run", "finalize"), required=True)
    args = parser.parse_args()
    if runner.digest(args.config) != args.sha256:
        raise ValueError("AgriChat hardware resume registration changed")
    config = json.loads(args.config.read_text())
    validate_config(config, Path(__file__))
    lock, sha = verify_lock(config)
    job = lock["jobs"][MODEL_ID]
    output = runner.resolve(job["output"])
    if args.mode == "run":
        if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU3_UUID:
            raise PermissionError("Only authorized GPU3 may run this continuation")
        records = runner.load_test_job(lock)["records"]
        prefix = runner.read_resume(
            output / "predictions.jsonl",
            records,
            model_id=MODEL_ID,
            checkpoint_sha256=job["checkpoint_artifact"]["sha256"],
        )
        if len(prefix) < config["minimum_registered_prefix"]:
            raise ValueError("AgriChat Test prefix unexpectedly shrank")
        runner.atomic_json(
            output / "hardware_resume_gpu3_20261004_v1.json",
            {
                "status": "HARDWARE_ONLY_RESUME",
                "original_lock_sha256": sha,
                "resume_config_sha256": args.sha256,
                "registered_gpu_uuid": job["gpu_uuid"],
                "execution_gpu_uuid": GPU3_UUID,
                "resumed_predictions": len(prefix),
                "parameter_updates": 0,
            },
        )
        print(f"AGRICHAT_GPU3_RESUMING {len(prefix)}/{len(records)}", flush=True)
        install_existing_timm_import_compatibility()
        runner.run_job(lock, sha, MODEL_ID, execution_gpu_uuid=GPU3_UUID)
    else:
        if not (output / "predictions_complete.json").is_file():
            raise RuntimeError("AgriChat scoring requires complete sealed predictions")
        runner.finalize_job(lock, sha, MODEL_ID)


if __name__ == "__main__":
    main()
