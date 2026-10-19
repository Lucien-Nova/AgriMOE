"""Explicit, non-overwriting recovery of the duplicate-image-marker failure."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from scripts.aggregate_w35_development_comparison import result_after_completion
from scripts.queue_w35_external_gpu1 import process_start_ticks, require_w35_completion
from scripts.run_w35_external_development import (
    MODELS,
    ROOT,
    checked,
    digest,
    resolve,
    resume_rows,
    validate_policy,
    write_json,
)

LOGDIR = ROOT / "logs/w35_external_rgb_development_recovery_20260907_v1"
PARENT_SHA = "fbac07171d1aa0cf1a2446738481990e26f4a413eb4ce4802e450b14f0ad9421"


def validate_recovery(config):
    validate_policy(config)
    recovery = config["single_image_recovery"]
    if recovery["parent_protocol"]["sha256"] != PARENT_SHA:
        raise ValueError("Unexpected recovery parent")
    old = json.loads(checked(recovery["parent_protocol"]).read_text())
    allowed = {"registered_at", "models", "implementation", "single_image_runtime",
               "single_image_recovery", "claims"}
    if {k: v for k, v in config.items() if k not in allowed} != {
        k: v for k, v in old.items() if k not in allowed
    }:
        raise ValueError("Recovery changed frozen cohort, decoder, seed or runtime contract")
    for key, value in old["claims"].items():
        if config["claims"].get(key) != value:
            raise ValueError("Recovery changed pre-existing comparison claims")
    if config["implementation"][:len(old["implementation"])] != old["implementation"]:
        raise ValueError("Recovery discarded a frozen implementation dependency")
    for entry in config["implementation"]:
        checked(entry)
    checked(config["single_image_runtime"])
    for model_id in MODELS:
        before, after = old["models"][model_id], config["models"][model_id]
        if {k: v for k, v in before.items() if k != "output"} != {
            k: v for k, v in after.items() if k != "output"
        }:
            raise ValueError("Recovery changed native weights or model policy")
        same = resolve(before["output"]) == resolve(after["output"])
        if same != (model_id == MODELS[0]):
            raise ValueError("Only completed Qwen is reused; native models need new directories")
    audit = json.loads(checked(recovery["cpu_audit"]).read_text())
    prefix = checked(recovery["llava_prefix"])
    if (audit["status"] != "SINGLE_IMAGE_FULL_COHORT_CPU_AUDIT_PASS"
            or audit["runtime_sha256"] != config["single_image_runtime"]["sha256"]
            or audit["prefix_sha256"] != digest(prefix)
            or audit["requests_sha256"] != config["requests"]["sha256"]
            or any(audit[k] != 0 for k in
                   ("model_forwards", "test_forwards", "parameter_updates"))):
        raise ValueError("Recovery lacks the complete label-free CPU input audit")
    for model_id in MODELS[1:]:
        value = audit["models"][model_id]
        if (value["sample_count"] != 4683 or value["fixed_duplicate_placeholders"] != 415
                or value["prefix_identical_native_text_and_tokens"] != 1203):
            raise ValueError("Recovery input audit cohort mismatch")
    expected_prefix = resolve(old["models"][MODELS[1]]["output"]) / "predictions.jsonl"
    if prefix != expected_prefix:
        raise ValueError("Prefix is not the identified failed LLaVA run")
    for entry in recovery["failure_evidence"]:
        checked(entry)
    for entry in recovery["qwen_completed_artifacts"]:
        checked(entry)
    qwen_output = resolve(old["models"][MODELS[0]]["output"])
    result_after_completion(
        qwen_output, status="EXTERNAL_RGB_DEVELOPMENT_COMPLETED",
        identity={"config_sha256": PARENT_SHA, "model_id": MODELS[0]}, count=4683,
    )
    requests = [json.loads(line) for line in checked(config["requests"]).read_text().splitlines()]
    if len(resume_rows(prefix, requests, MODELS[1])) != 1203:
        raise ValueError("Recovery prefix identity/length mismatch")
    return recovery, prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("Recovery config hash mismatch")
    config = json.loads(args.config.read_text())
    recovery, prefix = validate_recovery(config)
    require_w35_completion(ROOT / "outputs/w35_label_blind_development_20260906_v1")
    if args.audit_only:
        print("PASS: recovery lineage verified; no model/Test forwards or output migration")
        return
    for job in recovery["terminated_jobs"]:
        if process_start_ticks(job["pid"]) == job["start_ticks"]:
            raise RuntimeError("Identified old job is still alive; recovery refuses competition")
    LOGDIR.mkdir(parents=True, exist_ok=True)
    guard = (LOGDIR / "queue.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (LOGDIR / "queue_state.json").exists():
        raise FileExistsError("Recovery queue cannot be silently restarted")
    gpu_guard = (ROOT / "logs/w35_label_blind_development_20260906_v1/gpu1.lock").open("a")
    fcntl.flock(gpu_guard, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def status(phase, **fields):
        value = {"phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(),
                 "config_sha256": args.sha256, "test_forwards": 0, **fields}
        write_json(LOGDIR / "queue_state.json", value)
        print(json.dumps(value), flush=True)

    try:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": config["gpu_uuid"], "PYTHONPATH": str(ROOT),
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        for model_id in MODELS[1:]:
            uuid = subprocess.check_output(
                ["nvidia-smi", "-i", "1", "--query-gpu=uuid", "--format=csv,noheader"], text=True,
            ).strip()
            active = subprocess.check_output(
                ["nvidia-smi", "-i", "1", "--query-compute-apps=pid", "--format=csv,noheader"],
                text=True,
            ).strip()
            if uuid != config["gpu_uuid"] or active:
                raise RuntimeError("Authorized GPU1 is not idle or its identity changed")
            output = resolve(config["models"][model_id]["output"])
            extra = []
            if model_id == MODELS[1]:
                validate_recovery(config)
                output.mkdir(parents=True, exist_ok=False)
                with (output / "predictions.jsonl").open("xb") as stream:
                    stream.write(prefix.read_bytes())
                write_json(output / "identity.json", {
                    "config_sha256": args.sha256, "model_id": model_id,
                })
                write_json(output / "inherited_prefix.json", {
                    "source": recovery["llava_prefix"], "sample_count": 1203,
                    "audit": recovery["cpu_audit"], "model_forwards": 0, "test_forwards": 0,
                })
                extra = ["--resume"]
            status("RUNNING_EXTERNAL_DEVELOPMENT", model_id=model_id)
            with (LOGDIR / f"{model_id}.log").open("x") as stream:
                subprocess.run(
                    ["/home/remote/anaconda3/envs/GFM/bin/python", "-u",
                     str(checked(config["single_image_runtime"])),
                     "--config", str(args.config.resolve()), "--sha256", args.sha256,
                     "--model", model_id, *extra],
                    cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True,
                )
            result_after_completion(
                output, status="EXTERNAL_RGB_DEVELOPMENT_COMPLETED",
                identity={"config_sha256": args.sha256, "model_id": model_id}, count=4683,
            )
        status("ALL_FOUR_EXTERNAL_DEVELOPMENT_JOBS_COMPLETED", qwen_reused_protocol=PARENT_SHA)
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
