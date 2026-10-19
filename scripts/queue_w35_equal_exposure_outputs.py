"""Single registered Train-terminal -> CPU audit -> GPU outputs -> CPU report chain."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts import evaluate_w35_equal_exposure_outputs as runner
from scripts.evaluate_w35_label_blind_development import checked, sha256, write_json
from scripts.queue_w35_external_gpu1 import process_start_ticks
from scripts.w35_frozen_runtime import ROOT

REQUEST = ROOT / "configs/formal_comparisons/stage3/w35_equal_exposure_followup_gpu2_v1.json"
OUTPUT_CONFIG = ROOT / "configs/formal_comparisons/stage3/w35_equal_exposure_outputs_gpu2_v1.json"
LOGDIR = ROOT / "logs/w35_equal_exposure_monitor_outputs_20260908_v1"
PYTHON = "/home/remote/anaconda3/envs/GFM/bin/python"
FIXED = {
    "status": "EQUAL_EXPOSURE_SINGLE_FOLLOWUP_REGISTERED",
    "training_pid": 3041929,
    "training_start_ticks": "338372230",
    "maximum_training_wait_seconds": 21600,
    "poll_seconds": 30,
    "automatic_restart": False,
    "automatic_training": False,
    "automatic_promotion": False,
    "stops_other_processes": False,
    "resource_wait_after_training": False,
    "case_policy": "parent_and_all_common_exposures",
    "output_config_path": str(OUTPUT_CONFIG),
    "python": PYTHON,
    **runner.ZERO_WORK,
}


def process_identity(pid: int) -> dict | None:
    try:
        tail = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")
    except FileNotFoundError:
        return None
    return {"state": tail[0], "start_ticks": tail[19], "argv": argv}


def training_still_running(actual: dict | None, launch: dict) -> bool:
    if actual is None:
        return False
    if actual["start_ticks"] != str(launch["start_ticks"]):
        raise ValueError("Training PID was reused; do not follow a different process")
    if actual["state"] == "Z":
        return False
    if actual["argv"] != launch["command"]:
        raise ValueError("Training command identity changed")
    return True


def bind(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def load_request(path: Path, digest: str) -> tuple[dict, dict]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("Followup coordinator must remain CPU-only")
    if path.resolve() != REQUEST:
        raise ValueError("Wrong fixed followup registration path")
    request = runner.source.read_bound({"path": str(path), "sha256": digest})
    runner.source.require_fields(request, FIXED, "Single bounded followup")
    required = {
        Path(__file__).resolve(),
        ROOT / "tests/test_w35_equal_exposure_queue.py",
        ROOT / "scripts/evaluate_w35_equal_exposure_outputs.py",
        ROOT / "scripts/w35_equal_exposure_outputs.py",
        ROOT / "tests/test_w35_equal_exposure_outputs.py",
        ROOT / "tests/test_w35_equal_exposure_output_runner.py",
        ROOT / "scripts/report_w35_equal_exposure_outputs.py",
        ROOT / "scripts/w35_equal_exposure_report.py",
        ROOT / "tests/test_w35_equal_exposure_report.py",
        ROOT / "tests/test_w35_equal_exposure_report_runner.py",
        ROOT / "scripts/report_w35_lora_rollback.py",
        ROOT / "scripts/evaluate_w35_lora_rollback.py",
        ROOT / "scripts/w35_lora_rollback.py",
        ROOT / "scripts/w35_delta_tensor_audit.py",
    }
    if not required <= runner.source.check_implementation(request):
        raise ValueError("All followup implementation and tests must be registered")
    for key, expected, expected_sha in (
        ("training_config", runner.TRAIN_CONFIG, runner.TRAIN_SHA),
        ("public_source_config", runner.PUBLIC_CONFIG, runner.PUBLIC_SHA),
    ):
        if checked(request[key]).resolve() != expected or request[key]["sha256"] != expected_sha:
            raise ValueError("Followup source chain changed")
    if checked(request["protocol"]).resolve() != (
        ROOT / "outputs/w35_equal_exposure_audit_20260908_v1/protocol.md"
    ):
        raise ValueError("Bind the declared complete-output protocol")
    if checked(request["training_launch"]).resolve() != (
        ROOT / "logs/w35_equal_exposure_gpu2_20260908_v1/launch.json"
    ):
        raise ValueError("Wrong source launch artifact")
    launch = runner.source.read_bound(request["training_launch"])
    runner.source.require_fields(
        launch,
        {
            "pid": FIXED["training_pid"],
            "start_ticks": FIXED["training_start_ticks"],
            "config_sha256": runner.TRAIN_SHA,
        },
        "Original running training identity",
    )
    if request["output_fixed"] != runner.FIXED:
        raise ValueError("Registered output/CE review recipe changed")
    runner.training_runner.verify_config(runner.TRAIN_CONFIG, runner.TRAIN_SHA)
    return request, launch


def build_output_registration(request: dict, request_digest: str) -> dict:
    train = runner.training_runner.verify_config(runner.TRAIN_CONFIG, runner.TRAIN_SHA)
    out = ROOT / train["output"]
    training = json.loads((out / "result.json").read_text())
    cases = runner.contract.build_output_cases(training, runner.TRAIN_SHA, out)
    public = runner.source.read_bound(request["public_source_config"])
    files = {}
    for arm in runner.ARMS:
        suffixes = {
            "phase": "model_audit.json",
            "training": "training.jsonl",
            "plan": "exposure_plan.json",
            "snapshots": "snapshots.json",
            "step0": "step_0000_delta.pt",
            "monitor_before": "monitor_before.json",
            "monitor_history": "monitor_history.jsonl",
            "cleanup": "cleanup.json",
        }
        files[arm] = {key: bind(out / f"{arm}_{suffix}") for key, suffix in suffixes.items()}
        files[arm]["monitor_reports"] = {
            str(s["step"]): bind(out / f"{arm}_monitor_step_{s['step']:04d}.json")
            for s in training["arms"][arm]["snapshots"][1:]
        }
    return {
        **runner.FIXED,
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "followup_request": {"path": str(REQUEST), "sha256": request_digest},
        "protocol": request["protocol"],
        "training_config": request["training_config"],
        "public_source_config": request["public_source_config"],
        "training_result": bind(out / "result.json"),
        "training_completion": bind(out / "completion.json"),
        "training_cpu_audit": bind(ROOT / train["audit_output"] / "audit.json"),
        "training_pack": bind(ROOT / train["audit_output"] / "small_train_pack.pt"),
        "training_files": files,
        "cases": cases,
        "sample_request_budget": 332 * len(cases),
        "allowed_cotenant": train["allowed_cotenant"],
        "parent_predictions": public["baseline_predictions"]["parent"],
        "parent_metrics_result": public["source_result"],
        "output": "outputs/w35_equal_exposure_monitor_outputs_20260908_v1",
        "logdir": str(LOGDIR.relative_to(ROOT)),
        "gpu_lock": str((LOGDIR / "run.lock").relative_to(ROOT)),
        "implementation": request["implementation"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    request, launch = load_request(args.request, args.sha256)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with (LOGDIR / "followup.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (LOGDIR / "followup_state.json").exists() or OUTPUT_CONFIG.exists():
            raise FileExistsError("Single followup cannot restart or replace a registration")

        def status(phase: str, **values):
            value = {
                "phase": phase,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "request_sha256": args.sha256,
                **runner.ZERO_WORK,
                **values,
            }
            write_json(LOGDIR / "followup_state.json", value)
            print(json.dumps(value), flush=True)

        def run_once(script: str, mode: str | None, phase: str, gpu: bool = False):
            load_request(args.request, args.sha256)
            command = [
                PYTHON,
                "-u",
                script,
                "--config",
                str(OUTPUT_CONFIG),
                "--sha256",
                output_digest,
            ]
            if mode is not None:
                command += ["--mode", mode]
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": runner.FIXED["gpu_uuid"] if gpu else "",
                "PYTHONPATH": str(ROOT),
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
            with (LOGDIR / f"{phase}.log").open("x") as stream:
                child = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=(guard.fileno(),),
                )
            identity = {
                "pid": child.pid,
                "start_ticks": process_start_ticks(child.pid),
                "launched_at": datetime.now(timezone.utc).isoformat(),
                "command": command,
                "config_sha256": output_digest,
                "request_sha256": args.sha256,
                "gpu_uuid": runner.FIXED["gpu_uuid"] if gpu else None,
            }
            write_json(LOGDIR / f"{phase}_launch.json", identity)
            status(phase, **identity)
            code = child.wait()
            if code != 0:
                raise RuntimeError(f"{phase} exited {code}; no retry or changed budget")

        try:
            start = time.monotonic()
            while training_still_running(process_identity(launch["pid"]), launch):
                status("WAITING_FOR_REGISTERED_TRAINING_EXIT", training_pid=launch["pid"])
                if time.monotonic() - start >= request["maximum_training_wait_seconds"]:
                    raise TimeoutError("Training wait deadline; no requeue or process termination")
                time.sleep(request["poll_seconds"])
            request, launch = load_request(args.request, args.sha256)
            config = build_output_registration(request, args.sha256)
            if (ROOT / config["output"]).exists():
                raise FileExistsError("Never overwrite previous output-stage artifacts")
            with OUTPUT_CONFIG.open("x") as stream:
                json.dump(config, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            output_digest = sha256(OUTPUT_CONFIG)
            runner.load_registration(OUTPUT_CONFIG, output_digest, "cpu")
            status(
                "TERMINAL_SOURCES_BOUND",
                config_sha256=output_digest,
                common_exposures=[
                    c["sample_exposures"] for c in config["cases"] if c["arm"] == runner.ARMS[0]
                ],
                sample_request_budget=config["sample_request_budget"],
            )
            run_once("scripts/evaluate_w35_equal_exposure_outputs.py", "cpu", "CPU_PREFLIGHT")
            if training_still_running(process_identity(launch["pid"]), launch):
                raise RuntimeError("Registered training still active before output launch")
            readiness = runner.training_runner.ensure_gpu(config, starting=True)
            write_json(LOGDIR / "output_readiness.json", readiness)
            run_once(
                "scripts/evaluate_w35_equal_exposure_outputs.py", "gpu", "GPU_OUTPUTS", gpu=True
            )
            run_once("scripts/report_w35_equal_exposure_outputs.py", None, "CPU_REPORT")
            report = ROOT / config["output"] / "report_completion.json"
            runner.source.require_fields(
                json.loads(report.read_text()),
                {
                    "status": "LOCAL_CPU_TERMINAL_REPORT_COMPLETED",
                    "config_sha256": output_digest,
                    "automatic_promotion": False,
                    "automatic_training": False,
                    **runner.ZERO_WORK,
                },
                "Single followup report completion",
            )
            status(
                "COMPLETED_REQUIRES_SCIENTIFIC_REVIEW",
                config_sha256=output_digest,
                report_completion=bind(report),
                automatic_promotion=False,
            )
        except Exception as error:
            status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
            raise


if __name__ == "__main__":
    main()
