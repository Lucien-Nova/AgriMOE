"""Wait for one identified W35 process, then run the frozen external Development queue."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.run_w35_external_development import (
    MODELS,
    ROOT,
    digest,
    validate_policy,
    write_json,
)

W35_CONFIG_SHA = "425597d178e876b3ecc0f0832255223f7ddf1e5e002f29147e1c10e08cb5c5b5"
W35_CHECKPOINT_SHA = "02d0297401f3a3a5158adcfd6ec81d89010b95aa60b2a6a0182d8e1469974b01"


def process_start_ticks(pid: int) -> str | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return None
    # comm may contain spaces or parentheses; field 22 is offset 19 after the final ')'.
    return stat.rsplit(")", 1)[1].split()[19]


def require_w35_completion(output: Path) -> None:
    completion = json.loads((output / "completion.json").read_text())
    result_path = output / "result.json"
    if (completion.get("status") != "W35_FROZEN_LABEL_BLIND_DEVELOPMENT_COMPLETED"
            or completion.get("sample_count") != 4867
            or completion.get("parameter_updates") != 0 or completion.get("test_forwards") != 0
            or completion.get("result_sha256") != digest(result_path)):
        raise ValueError("W35 is not a complete, intact frozen Development run")
    result = json.loads(result_path.read_text())
    predictions = result.get("composite_predictions", [])
    if len(predictions) != 4867 or len({row["sample_id"] for row in predictions}) != 4867:
        raise ValueError("W35 completion lacks the full unique prediction cohort")
    identity = result["identity"]
    if (identity["config_sha256"] != W35_CONFIG_SHA
            or identity["checkpoint"]["sha256"] != W35_CHECKPOINT_SHA
            or result["sample_count"] != 4867 or result["candidate_sample_count"] != 1018):
        raise ValueError("W35 completion identity/cohort mismatch")
    policy = result["policy_audit"]
    fixed = {"parameter_updates": 0, "test_forwards": 0, "reference_passed_to_model": False,
             "input_concepts": "unavailable", "w36_used": False, "parameters_unchanged": True}
    if any(policy.get(k) != v for k, v in fixed.items()):
        raise PermissionError("W35 result does not preserve the intended input/parameter boundary")
    replay = json.loads((output / "replay.json").read_text())
    if (replay.get("status") != "PASS" or replay.get("sample_count") != 26
            or len(replay.get("rows", [])) != 26 or not all(r["match"] for r in replay["rows"])):
        raise ValueError("W35 historical replay is not verified")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--w35-pid", type=int, required=True)
    parser.add_argument("--w35-start-ticks", required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    if digest(config_path) != args.sha256:
        raise ValueError("External queue config hash mismatch")
    config = json.loads(config_path.read_text())
    validate_policy(config)
    queue_sha = digest(Path(__file__).resolve())
    logdir = ROOT / "logs/w35_external_rgb_development_20260906_v1"
    logdir.mkdir(parents=True, exist_ok=True)
    guard = (logdir / "queue.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = logdir / "queue_state.json"
    if state_path.exists():
        raise FileExistsError("An existing queue is never silently restarted")

    def status(phase, **values):
        state = {"phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(),
                 "config_sha256": args.sha256, "w35_pid": args.w35_pid,
                 "queue_implementation_sha256": queue_sha,
                 "w35_start_ticks": args.w35_start_ticks, "test_forwards": 0, **values}
        write_json(state_path, state)
        print(json.dumps(state), flush=True)

    try:
        status("WAITING_FOR_IDENTIFIED_W35_PROCESS")
        while process_start_ticks(args.w35_pid) == args.w35_start_ticks:
            time.sleep(30)
            status("WAITING_FOR_IDENTIFIED_W35_PROCESS")
        require_w35_completion(ROOT / "outputs/w35_label_blind_development_20260906_v1")
        gpu_guard = (ROOT / "logs/w35_label_blind_development_20260906_v1/gpu1.lock").open("a")
        fcntl.flock(gpu_guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        uuid = subprocess.check_output(
            ["nvidia-smi", "-i", "1", "--query-gpu=uuid", "--format=csv,noheader"], text=True
        ).strip()
        if uuid != config["gpu_uuid"]:
            raise PermissionError("Physical GPU1 identity changed")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "PYTHONPATH": str(ROOT),
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        for model_id in MODELS:
            active = subprocess.check_output(
                ["nvidia-smi", "-i", "1", "--query-compute-apps=pid", "--format=csv,noheader"],
                text=True,
            ).strip()
            if active:
                raise RuntimeError("GPU1 has another process; queue will not compete or kill it")
            status("RUNNING_EXTERNAL_DEVELOPMENT", model_id=model_id)
            with (logdir / f"{model_id}.log").open("x") as stream:
                subprocess.run(
                    ["/home/remote/anaconda3/envs/GFM/bin/python", "-u",
                     "scripts/run_w35_external_development.py", "--config", str(config_path),
                     "--sha256", args.sha256, "--model", model_id],
                    cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True,
                )
            output = ROOT / config["models"][model_id]["output"]
            report = json.loads((output / "completion.json").read_text())
            expected_identity = {"config_sha256": args.sha256, "model_id": model_id}
            if (report.get("status") != "EXTERNAL_RGB_DEVELOPMENT_COMPLETED"
                    or report.get("sample_count") != 4683
                    or report.get("identity") != expected_identity
                    or report.get("result_sha256") != digest(output / "result.json")):
                raise ValueError("External child did not produce the complete locked result")
        status("ALL_FOUR_EXTERNAL_DEVELOPMENT_JOBS_COMPLETED")
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
