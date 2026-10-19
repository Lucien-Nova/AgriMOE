#!/usr/bin/env python3
"""Resume the frozen RSGPT Test prefix on its original GPU2 and finalize offline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts import run_external_single_run_formal_test as runner

ROOT = Path(__file__).resolve().parents[1]
GPU2_UUID = "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0"
MODEL_ID = "rsgpt_reproduction_track_b"


def validate_config(config: dict, script: Path) -> None:
    if (
        config.get("status") != "RSGPT_SINGLE_RUN_GPU2_RESUME_REGISTERED"
        or config.get("model_id") != MODEL_ID
        or config.get("gpu_uuid") != GPU2_UUID
        or config.get("test_allowed") is not True
        or config.get("holdout_allowed") is not False
        or config.get("implementation")
        != {
            "path": "scripts/resume_rsgpt_single_run_gpu2.py",
            "sha256": runner.digest(script),
        }
    ):
        raise PermissionError("RSGPT GPU2 Test resume contract differs")


def verify_lock(config: dict) -> tuple[dict, str]:
    """Permit only the registered runner code SHA amendment, retaining old Test identity."""
    path = ROOT / config["parent_lock"]
    if runner.digest(path) != config["parent_lock_sha256"]:
        raise ValueError("Frozen Test lock changed")
    runner_path = ROOT / "scripts/run_external_single_run_formal_test.py"
    if runner.digest(runner_path) != config["current_runner_sha256"]:
        raise ValueError("Runner SHA-256 changed")
    entry = {
        "path": "scripts/run_external_single_run_formal_test.py",
        "sha256": config["old_runner_sha256"],
    }
    if entry not in json.loads(path.read_text())["implementation"]:
        raise ValueError("Original runner was not locked in Test protocol")
    original = runner.checked

    def checked(item: dict) -> Path:
        return runner_path if item == entry else original(item)

    runner.checked = checked
    lock, sha = runner.load_lock(path, config["parent_lock_sha256"])
    job = lock["jobs"][MODEL_ID]
    if job["gpu_uuid"] != GPU2_UUID:
        raise ValueError("RSGPT physical GPU changed in original Test lock")
    output = runner.resolve(job["output"])
    expected = {
        "lock_sha256": sha,
        "model_id": MODEL_ID,
        "seed": runner.SEED,
        "checkpoint_sha256": job["checkpoint_artifact"]["sha256"],
        "gpu_uuid": GPU2_UUID,
    }
    if json.loads((output / "execution_identity.json").read_text()) != expected:
        raise ValueError("RSGPT checkpoint/prefix identity changed")
    if not (output / "predictions.jsonl").is_file():
        raise FileNotFoundError("Original RSGPT prediction prefix missing")
    return lock, sha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("run", "finalize"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if runner.digest(args.config) != args.sha256:
        raise ValueError("RSGPT resume config changed")
    config = json.loads(args.config.read_text())
    validate_config(config, Path(__file__))
    lock, sha = verify_lock(config)
    job = lock["jobs"][MODEL_ID]
    output = runner.resolve(job["output"])
    if args.mode == "run":
        if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU2_UUID:
            raise PermissionError("RSGPT continuation may run only on registered GPU2")
        records = runner.load_test_job(lock)["records"]
        prefix = runner.read_resume(
            output / "predictions.jsonl",
            records,
            model_id=MODEL_ID,
            checkpoint_sha256=job["checkpoint_artifact"]["sha256"],
        )
        if len(prefix) < config["minimum_registered_prefix"]:
            raise ValueError("RSGPT resume prefix unexpectedly shrank")
        print(f"RSGPT_GPU2_RESUMING {len(prefix)}/{len(records)}", flush=True)
        runner.run_job(lock, sha, MODEL_ID)
    else:
        if not (output / "predictions_complete.json").is_file():
            raise RuntimeError("Cannot score RSGPT before full predictions are sealed")
        runner.finalize_job(lock, sha, MODEL_ID)


if __name__ == "__main__":
    main()
