#!/usr/bin/env python3
"""Queue one frozen SkyEyeGPT Test resume behind SkySenseGPT on physical GPU0."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts import run_external_single_run_formal_test as runner

ROOT = Path(__file__).resolve().parents[1]


def gpu_state(uuid: str) -> tuple[int, set[int]]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    matches = [line.split(",", 1) for line in output.splitlines() if line.strip()]
    free = [int(value.strip()) for gpu, value in matches if gpu.strip() == uuid]
    if len(free) != 1:
        raise RuntimeError("Expected exactly one registered GPU0 UUID")
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
    )
    pids = {
        int(pid.strip())
        for line in apps.splitlines()
        if "," in line
        for gpu, pid in [line.split(",", 1)]
        if gpu.strip() == uuid
    }
    return free[0], pids


def ready_to_start(
    *,
    complete: bool,
    skysense_pid_alive: bool,
    skysense_on_gpu: bool,
    free_mib: int,
    minimum_free_mib: int,
) -> bool:
    return (
        complete and not skysense_pid_alive and not skysense_on_gpu and free_mib >= minimum_free_mib
    )


def verify_resume(config: dict) -> tuple[dict, str]:
    """Verify the frozen lock; allow only the registered runner script SHA amendment."""
    expected_lock = config["parent_lock_sha256"]
    lock_path = ROOT / config["parent_lock"]
    if runner.digest(lock_path) != expected_lock:
        raise ValueError("Parent Test lock changed")
    original_checked = runner.checked
    expected_old = config["old_runner_sha256"]
    expected_current = config["current_runner_sha256"]
    runner_path = runner.resolve("scripts/run_external_single_run_formal_test.py")
    if runner.digest(runner_path) != expected_current:
        raise ValueError("Amended runner code changed")
    lock_raw = json.loads(lock_path.read_text())
    if lock_raw["implementation"][0] != {
        "path": "scripts/run_external_single_run_formal_test.py",
        "sha256": expected_old,
    }:
        raise ValueError("Unexpected locked implementation entry")

    def checked_amendment(entry: dict) -> Path:
        if entry == lock_raw["implementation"][0]:
            return runner_path
        return original_checked(entry)

    runner.checked = checked_amendment
    lock, sha = runner.load_lock(lock_path, expected_lock)
    target = config["model_id"]
    job = lock["jobs"][target]
    output = runner.resolve(job["output"])
    identity = json.loads((output / "execution_identity.json").read_text())
    if identity != {
        "lock_sha256": sha,
        "model_id": target,
        "seed": runner.SEED,
        "checkpoint_sha256": job["checkpoint_artifact"]["sha256"],
        "gpu_uuid": job["gpu_uuid"],
    }:
        raise ValueError("SkyEyeGPT resume identity changed")
    if not (output / "predictions.jsonl").is_file():
        raise FileNotFoundError("SkyEyeGPT registered prefix is missing")
    if job["gpu_uuid"] != config["registered_gpu_uuid"]:
        raise ValueError("Registered SkyEyeGPT GPU identity changed")
    return lock, sha


def run(config: dict, lock: dict, sha: str) -> None:
    uuid = config["execution_gpu_uuid"]
    skysense_output = ROOT / lock["jobs"][config["wait_for_model_id"]]["output"]
    done = skysense_output / "predictions_complete.json"
    skysense_pid = config["wait_for_pid"]
    while True:
        free, pids = gpu_state(uuid)
        alive = Path(f"/proc/{skysense_pid}").exists()
        complete = done.is_file()
        if complete:
            marker = json.loads(done.read_text())
            if (
                marker.get("status") != "PREDICTIONS_COMPLETE"
                or marker.get("sample_count") != 188743
            ):
                raise ValueError("SkySenseGPT completion marker is invalid")
        if not alive and not complete:
            raise RuntimeError("SkySenseGPT exited without completed predictions; fail closed")
        if ready_to_start(
            complete=complete,
            skysense_pid_alive=alive,
            skysense_on_gpu=skysense_pid in pids,
            free_mib=free,
            minimum_free_mib=config["minimum_free_mib"],
        ):
            break
        print(
            f"WAITING skysense_complete={complete} skysense_pid_alive={alive} gpu0_free_mib={free}",
            flush=True,
        )
        time.sleep(config["poll_seconds"])

    # Validate the reference-free prefix before loading any model or reading references.
    job = lock["jobs"][config["model_id"]]
    records = runner.load_test_job(lock)["records"]
    prefix = runner.read_resume(
        runner.resolve(job["output"]) / "predictions.jsonl",
        records,
        model_id=config["model_id"],
        checkpoint_sha256=job["checkpoint_artifact"]["sha256"],
    )
    print(f"SKYEYE_START gpu0 resume={len(prefix)}/188743", flush=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["AGRIMOE_INFERENCE_ONLY"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    root = "/home/remote/lichen/code/AgriMoE"
    source = f"{root}/third_party/baselines/stage2_vlm/minigpt4_skyeye_clean"
    sys.path.insert(0, source)
    runner.run_job(lock, sha, config["model_id"], execution_gpu_uuid=uuid)
    # CPU scoring only after predictions are sealed; no extra Test model forwards.
    runner.finalize_job(lock, sha, config["model_id"])
    runner.finalize_job(lock, sha, config["wait_for_model_id"])
    print("SKYEYE_AND_SKYSENSE_COMPLETED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if runner.digest(args.config) != args.sha256:
        raise ValueError("Waiter config SHA-256 differs")
    config = json.loads(args.config.read_text())
    if config.get("implementation") != {
        "path": "scripts/wait_skyeye_after_skysense_gpu0.py",
        "sha256": runner.digest(Path(__file__)),
    }:
        raise ValueError("Waiter implementation SHA-256 changed")
    if (
        config.get("status") != "SKYEYE_AFTER_SKYSENSE_GPU0_WAITER"
        or config.get("model_id") != "skyeyegpt"
        or config.get("wait_for_model_id") != "skysensegpt_7b"
        or config.get("execution_gpu_uuid") != "GPU-cda6fe81-63da-c256-362d-226bd355b6e1"
        or config.get("wait_for_pid") != 1899254
        or config.get("minimum_free_mib", 0) < 26000
        or config.get("poll_seconds", 0) < 30
    ):
        raise PermissionError("Hardware-only queue contract differs")
    lock, sha = verify_resume(config)
    run(config, lock, sha)


if __name__ == "__main__":
    main()
