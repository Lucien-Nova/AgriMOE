#!/usr/bin/env python3
"""CPU-only orchestration: sealed features -> corrected head trial -> conditional Dense pilot."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from scripts.prepare_w35_candidate_head_pilot import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
GPU5 = "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82"
PYTHON = "/home/remote/anaconda3/envs/GFM/bin/python"


def alive(pid: int) -> bool:
    p = Path(f"/proc/{pid}/stat")
    if not p.exists():
        return False
    return p.read_text().split(") ", 1)[1][0] != "Z"


def free_mib() -> int:
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], text=True
    ).splitlines()
    values = [
        int(line.split(",")[1].strip()) for line in lines if line.split(",")[0].strip() == GPU5
    ]
    if len(values) != 1:
        raise RuntimeError("Registered GPU5 disappeared")
    return values[0]


def verified(spec: dict) -> Path:
    p = Path(spec["path"])
    if not p.is_absolute():
        p = ROOT / p
    if digest(p) != spec["sha256"]:
        raise ValueError(f"Queue dependency changed: {p}")
    return p


def run_mode(module: str, path: Path, sha: str, mode: str):
    command = [PYTHON, "-u", "-m", module, "--config", str(path), "--sha256", sha, "--mode", mode]
    print("RUN", command, flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("Queue registration changed")
    config = json.loads(args.config.read_text())
    for entry in config["implementation"]:
        verified(entry)
    template_path = verified(config["corrected_template"])
    fallback_path = verified(config["fallback_config"])
    out = ROOT / config["feature_output"]
    marker = out / "cache_completion.json"
    status_path = ROOT / config["state_output"]
    while alive(config["feature_pid"]) or not marker.exists():
        if not alive(config["feature_pid"]) and not marker.exists():
            raise RuntimeError(
                "Feature worker exited without sealed cache; no fallback on engineering failure"
            )
        write_json(
            status_path,
            {"phase": "WAITING_SEALED_FEATURE_CACHE", "feature_pid": config["feature_pid"]},
        )
        print("WAITING_SEALED_FEATURE_CACHE", flush=True)
        time.sleep(60)
    from scripts.run_w35_candidate_head_corrected_phase_gpu5 import verify_cache

    template = json.loads(template_path.read_text())
    verify_cache(out, template)
    template["source_cache_completion_sha256"] = digest(marker)
    path = ROOT / config["published_corrected_config"]
    if path.exists():
        raise FileExistsError(path)
    write_json(path, template)
    sha = digest(path)
    write_json(
        status_path, {"phase": "CORRECTED_CONTROL_REGISTERED", "path": str(path), "sha256": sha}
    )
    while free_mib() < template["minimum_free_mib"]:
        print("WAITING_GPU5_FOR_CORRECTED_CONTROL", free_mib(), flush=True)
        time.sleep(60)
    run_mode("scripts.run_w35_candidate_head_corrected_phase_gpu5", path, sha, "control")
    run_mode("scripts.run_w35_candidate_head_corrected_phase_gpu5", path, sha, "train")
    report_path = ROOT / template["output"] / "pilot_report.json"
    report = json.loads(report_path.read_text())
    if report.get("status") != "W35_CANDIDATE_HEAD_PILOT_COMPLETE":
        raise RuntimeError("Primary trial did not finish; no architecture fallback")
    if report.get("promote") is True:
        write_json(
            status_path,
            {
                "phase": "HEAD_PILOT_PASSED_INDEPENDENT_CONFIRMATION_REQUIRED",
                "report": str(report_path),
                "native_fallback_started": False,
            },
        )
        print("HEAD_PILOT_PASSED_NO_FALLBACK", flush=True)
        return
    if (
        report.get("promote") is not False
        or report.get("next_action") != "NATIVE_DENSE_FALLBACK_REQUIRED"
    ):
        raise RuntimeError("Unexpected primary decision; fail closed")
    write_json(
        status_path,
        {"phase": "WAITING_GPU5_NATIVE_DENSE_FALLBACK", "primary_report": str(report_path)},
    )
    while free_mib() < 30000:
        print("WAITING_GPU5_NATIVE_DENSE_FALLBACK", free_mib(), flush=True)
        time.sleep(60)
    run_mode(
        "scripts.run_w35_native_dense_fallback_gpu5", fallback_path, digest(fallback_path), "run"
    )
    write_json(
        status_path,
        {
            "phase": "NATIVE_DENSE_FIRST_STAGE_FINISHED_NO_AUTOMATIC_MOE",
            "primary_report": str(report_path),
            "fallback_config": str(fallback_path),
        },
    )


if __name__ == "__main__":
    main()
