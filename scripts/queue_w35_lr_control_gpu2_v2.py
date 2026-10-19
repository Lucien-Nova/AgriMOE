"""Wait without preemption for the registered GPU2 LR-only experiment; run once."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.evaluate_w35_label_blind_development import sha256, write_json
from scripts.queue_w35_external_gpu1 import process_start_ticks
from scripts.run_w35_lr_control_gpu2_v2 import verify_config
from scripts.w35_frozen_runtime import ROOT


def readiness(config: dict, free_mib: int, processes: list[dict]) -> dict:
    allowed = config["allowed_cotenant"]
    unknown = []
    for row in processes:
        argv = row["argv"]
        is_known = (
            row["pid"] == allowed["pid"]
            and row["start_ticks"] == str(allowed["start_ticks"])
            and allowed["script"] in argv
            and any(argv[i:i + 2] == ["--job", allowed["job"]]
                    for i in range(len(argv) - 1))
        )
        if not is_known:
            unknown.append(row["pid"])
    return {"ready": not unknown and free_mib >= config["minimum_free_mib_at_launch"],
            "free_mib": free_mib, "unknown_pids": unknown,
            "active_pids": [r["pid"] for r in processes]}


def inspect_gpu(config: dict) -> dict:
    uuid, free = subprocess.check_output(
        ["nvidia-smi", "-i", "2", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    if uuid.strip() != config["gpu_uuid"]:
        raise PermissionError("Physical GPU2 identity changed")
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()
    processes = []
    for line in lines:
        gpu, pid_text = (v.strip() for v in line.split(","))
        if gpu != config["gpu_uuid"]:
            continue
        pid = int(pid_text)
        ticks = process_start_ticks(pid)
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")
        except FileNotFoundError:
            argv = []
        processes.append({"pid": pid, "start_ticks": ticks, "argv": argv})
    return readiness(config, int(free), processes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--self-sha256", required=True)
    args = parser.parse_args()
    if sha256(Path(__file__)) != args.self_sha256:
        raise ValueError("Queue implementation changed")
    config = verify_config(args.config, args.sha256)
    logdir = ROOT / config["logdir"]
    logdir.mkdir(parents=True, exist_ok=True)
    guard = (ROOT / config["gpu_lock"]).open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (logdir / "queue_state.json").exists() or (ROOT / config["output"]).exists():
        raise FileExistsError("No implicit restart or output overwrite")

    def status(phase, **values):
        payload = {"phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(),
                   "config_sha256": args.sha256, "queue_sha256": args.self_sha256,
                   "development_forwards": 0, "test_forwards": 0, **values}
        write_json(logdir / "queue_state.json", payload)
        print(json.dumps(payload), flush=True)

    try:
        started = time.monotonic()
        while True:
            snapshot = inspect_gpu(config)
            if snapshot["ready"]:
                break
            status("WAITING_FOR_GPU2_NO_PREEMPTION", **snapshot)
            if time.monotonic() - started >= 43200:
                raise TimeoutError("12h queue deadline; no automatic requeue")
            time.sleep(30)
        verify_config(args.config, args.sha256)
        audit_state = json.loads((ROOT / config["audit_output"] / "state.json").read_text())
        if (audit_state["phase"] != "CPU_PREFLIGHT_PASS"
                or audit_state["config_sha256"] != args.sha256):
            raise ValueError("Matching CPU preflight required")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": config["gpu_uuid"], "PYTHONPATH": str(ROOT),
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "2",
               "MKL_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}
        command = ["/home/remote/anaconda3/envs/GFM/bin/python", "-u",
                   "scripts/run_w35_lr_control_gpu2_v2.py", "--config", str(args.config.resolve()),
                   "--sha256", args.sha256, "--mode", "gpu"]
        with (logdir / "run.log").open("x") as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True, pass_fds=(guard.fileno(),))
        write_json(logdir / "launch.json", {
            "pid": child.pid, "start_ticks": process_start_ticks(child.pid),
            "launched_at": datetime.now(timezone.utc).isoformat(), "command": command,
            "config_sha256": args.sha256, "gpu_uuid": config["gpu_uuid"],
            "readiness_at_launch": snapshot, "queue_sha256": args.self_sha256,
        })
        status("RUNNING_LR_ONLY_CONTROL", child_pid=child.pid, **snapshot)
        code = child.wait()
        if code != 0:
            raise RuntimeError(f"Child exited {code}; no automatic retry or budget change")
        out = ROOT / config["output"]
        completion = json.loads((out / "completion.json").read_text())
        expected = {"status": "TRAIN_LR_ONLY_CONTROLLED_COMPLETED",
                    "config_sha256": args.sha256, "development_forwards": 0, "test_forwards": 0,
                    "result_sha256": sha256(out / "result.json")}
        if any(completion.get(k) != v for k, v in expected.items()):
            raise ValueError("Child completion identity/hash mismatch")
        status("COMPLETED_REQUIRES_SCIENTIFIC_REVIEW", completion=completion)
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
