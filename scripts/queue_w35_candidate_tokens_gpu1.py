"""Wait without preemption for GPU1, then run the registered token diagnosis once."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.diagnose_w35_candidate_tokens import check_registration
from scripts.evaluate_w35_label_blind_development import sha256, write_json
from scripts.queue_w35_external_gpu1 import process_start_ticks
from scripts.w35_frozen_runtime import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--wait-pid", type=int, required=True)
    parser.add_argument("--wait-start-ticks", required=True)
    args = parser.parse_args()
    config = check_registration(args.config, args.sha256)
    preflight = json.loads((ROOT / config["preflight_output"] / "state.json").read_text())
    if preflight["phase"] != "CPU_PREFLIGHT_PASS" or preflight["config_sha256"] != args.sha256:
        raise ValueError("The exact registered CPU preflight must pass before queueing")
    logdir = ROOT / config["logdir"]
    logdir.mkdir(parents=True, exist_ok=True)
    guard = (logdir / "queue.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = logdir / "queue_state.json"
    if state_path.exists() or (ROOT / config["output"]).exists():
        raise FileExistsError("Refuse automatic restart or overwrite")

    def status(phase, **values):
        state = {
            "phase": phase,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "config_sha256": args.sha256,
            "queue_pid": os.getpid(),
            "wait_pid": args.wait_pid,
            "wait_start_ticks": args.wait_start_ticks,
            "gpu_uuid": config["gpu_uuid"],
            "parameter_updates": 0,
            "test_forwards": 0,
            **values,
        }
        write_json(state_path, state)
        print(json.dumps(state), flush=True)

    try:
        while process_start_ticks(args.wait_pid) == args.wait_start_ticks:
            status("WAITING_FOR_IDENTIFIED_OTHER_PROCESS")
            time.sleep(30)
        gpu_guard = (ROOT / config["gpu_lock"]).open("a")
        while True:
            uuid = subprocess.check_output(
                ["nvidia-smi", "-i", "1", "--query-gpu=uuid", "--format=csv,noheader"], text=True
            ).strip()
            if uuid != config["gpu_uuid"]:
                raise PermissionError("Physical GPU1 identity changed")
            try:
                fcntl.flock(gpu_guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                status("WAITING_FOR_GPU1_LOCK")
                time.sleep(30)
                continue
            active = subprocess.check_output(
                ["nvidia-smi", "-i", "1", "--query-compute-apps=pid", "--format=csv,noheader"],
                text=True,
            ).strip()
            used = int(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        "1",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip()
            )
            if not active and used < 512:
                break
            fcntl.flock(gpu_guard, fcntl.LOCK_UN)
            status("WAITING_FOR_GPU1_IDLE", active_pids=active, used_mib=used)
            time.sleep(30)
        check_registration(args.config, args.sha256)
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": config["gpu_uuid"],
            "PYTHONPATH": str(ROOT),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
        }
        command = [
            "/home/remote/anaconda3/envs/GFM/bin/python",
            "-u",
            "scripts/diagnose_w35_candidate_tokens.py",
            "--config",
            str(args.config.resolve()),
            "--sha256",
            args.sha256,
        ]
        with (logdir / "diagnosis.log").open("x") as stream:
            child = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT
            )
            status("RUNNING_TOKEN_DIAGNOSIS", child_pid=child.pid)
            code = child.wait()
            if code:
                raise RuntimeError(f"Token diagnosis exited with code {code}")
        completion = json.loads((ROOT / config["output"] / "completion.json").read_text())
        if (
            completion.get("sample_count") != 1018
            or completion.get("config_sha256") != args.sha256
            or completion.get("status") != "DEVELOPMENT_TOKEN_EOS_CASE_DIAGNOSIS_COMPLETED"
            or completion.get("result_sha256") != sha256(ROOT / config["output"] / "result.json")
        ):
            raise ValueError("Incomplete or unverified child result")
        status("COMPLETED")
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
