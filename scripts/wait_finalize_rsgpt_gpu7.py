#!/usr/bin/env python3
"""Finish registered RSGPT shards once, then refresh the frozen CPU comparison."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/formal_comparisons/stage2/rsgpt_shard1_gpu7_handoff_20261008_v4.json"
CONFIG_SHA = "4c1ee40829552872c38a92b330e0f0f979f6f4f9395246f59bb66e6dc09c87c6"
ENTRY = "scripts.run_rsgpt_shard1_gpu7_handoff"
PYTHON = "/home/remote/anaconda3/envs/GFM/bin/python"
AUDIT_OUTPUT = ROOT / "outputs/agrimoe_formal_comparison_audit_20261010_v2"
WORKER_MODULES = {
    ENTRY,
    "scripts.run_rsgpt_parallel_gpu245_resume",
    "scripts.run_rsgpt_parallel_gpu245_resume_v2",
    "scripts.run_rsgpt_shard1_gpu5_handoff",
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2 ** 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(path, expected):
    if path.is_symlink() or sha(path) != expected:
        raise ValueError(f"Frozen artifact changed: {path}")
    return path


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def active_writers(proc=Path("/proc")):
    writers = []
    for folder in proc.iterdir():
        if not folder.name.isdigit():
            continue
        try:
            argv = (folder / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as error:
            raise RuntimeError("Cannot verify process identity; refuse automatic merge") from error
        if not argv or not Path(argv[0]).name.startswith("python"):
            continue
        if "-m" not in argv or "--mode" not in argv:
            continue
        module_index, mode_index = argv.index("-m") + 1, argv.index("--mode") + 1
        if module_index < len(argv) and mode_index < len(argv):
            if argv[module_index] in WORKER_MODULES and argv[mode_index] in {
                "shard0",
                "shard1",
                "shard2",
            }:
                writers.append(int(folder.name))
    return writers


def shard_ready(config, name):
    folder = resolve(config["shard_outputs"][name])
    marker = folder / "completion.json"
    if not marker.exists():
        return False
    complete = read(marker)
    start, end = config["ranges"][name]
    expected_config = (
        config["config_sha256"] if name == "shard1" else config["inherited_v1_config_sha256"]
    )
    if (
        complete.get("status") != f"RSGPT_GPU245_{name.upper()}_COMPLETE"
        or complete.get("row_count") != end - start
        or complete.get("parameter_updates") != 0
        or complete.get("config_sha256") != expected_config
    ):
        raise ValueError(f"{name} completion contract differs")
    checked(folder / "predictions.jsonl", complete["predictions_sha256"])
    return True


def verify_parts(config, lock):
    from scripts import run_rsgpt_shard1_gpu7_handoff as entry

    entry.validate_config(config, ROOT / "scripts/run_rsgpt_shard1_gpu7_handoff.py")
    _, _, job, records = entry.base.load_identity(config)
    for name in ("shard0", "shard1", "shard2"):
        if not shard_ready(config, name):
            raise RuntimeError(f"Cannot merge incomplete {name}")
        folder, raw = entry.base.shard_paths(config, name)
        start, end = config["ranges"][name]
        expected_config = (
            config["config_sha256"] if name == "shard1" else config["inherited_v1_config_sha256"]
        )
        expected_identity = {
            "config_sha256": expected_config,
            "model_id": config["model_id"],
            "checkpoint_sha256": job["checkpoint_artifact"]["sha256"],
            "gpu_uuid": config["gpu_uuids"][name],
            "start": start,
            "end": end,
        }
        if read(folder / "identity.json") != expected_identity:
            raise ValueError(f"{name} identity differs")
        rows = entry.base.read_jsonl(raw)
        if len(rows) != end - start:
            raise ValueError(f"{name} actual row count differs")
        entry.base.validate_range_rows(rows, records, start, job["checkpoint_artifact"]["sha256"])
    # Existing merge validates prefix, tail, order, counts and hashes before publishing.
    return resolve(job["output"])


def verify_main(folder, config):
    seal = read(folder / "predictions_complete.json")
    if (
        seal.get("sample_count") != config["total_count"]
        or seal.get("parallel_config_sha256") != config["config_sha256"]
        or seal.get("parameter_updates") != 0
    ):
        raise ValueError("Merged prediction seal differs")
    checked(folder / "predictions.jsonl", seal["predictions_sha256"])
    return seal


def run_command(command):
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": str(ROOT),
    }
    print("RUN", command, flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def finish(config):
    lock = read(checked(resolve(config["parent_lock"]), config["parent_lock_sha256"]))
    folder = verify_parts(config, lock)
    base_command = [PYTHON, "-u", "-m", ENTRY, "--config", str(CONFIG), "--sha256", CONFIG_SHA]
    if not (folder / "predictions_complete.json").exists():
        run_command(base_command + ["--mode", "merge"])
    seal = verify_main(folder, config)
    report_path = folder / "formal_test_summary.json"
    completion = folder / "completion.json"
    if report_path.exists() != completion.exists():
        raise RuntimeError("Partial scoring artifacts; manual audit required before retry")
    if not report_path.exists():
        run_command(base_command + ["--mode", "finalize"])
    report, done = read(report_path), read(completion)
    if (
        report.get("status") != "EXTERNAL_SINGLE_RUN_RETAINED_COMPLETED"
        or report.get("sample_count") != config["total_count"]
        or report.get("predictions_sha256") != seal["predictions_sha256"]
        or done.get("status") != "COMPLETED"
        or done.get("formal_summary_sha256") != sha(report_path)
    ):
        raise ValueError("Final RSGPT scoring receipts differ")
    if not AUDIT_OUTPUT.exists():
        run_command(
            [
                PYTHON,
                "-u",
                "-m",
                "scripts.audit_agrimoe_formal_comparison",
                "--output",
                str(AUDIT_OUTPUT),
                "--bootstrap-repeats",
                "2000",
                "--seed",
                "20261008",
            ]
        )
    audit = read(AUDIT_OUTPUT / "comparison_report.json")
    if (
        audit.get("baseline_suite_complete") is not True
        or audit.get("existing_metrics_reproduced") is not True
        or config["model_id"] not in audit.get("sources", {})
        or audit["sources"][config["model_id"]]["prediction_sha256"] != seal["predictions_sha256"]
    ):
        raise ValueError("Updated comparison does not verify all registered baselines")
    print("RSGPT_MERGE_SEAL_SCORE_AND_COMPARISON_COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--timeout-hours", type=int, default=12)
    args = parser.parse_args()
    if args.interval <= 0 or args.timeout_hours <= 0:
        raise ValueError("Positive wait limits required")
    config = read(checked(CONFIG, CONFIG_SHA))
    config["config_sha256"] = CONFIG_SHA
    lock_path = ROOT / "logs/.rsgpt_gpu7_auto_finalize.lock"
    with lock_path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic() + args.timeout_hours * 3600
        while time.monotonic() < deadline:
            ready = {name: shard_ready(config, name) for name in ("shard0", "shard1", "shard2")}
            writers = active_writers()
            print(
                json.dumps(
                    {
                        "timestamp": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                        "shards_ready": ready,
                        "active_writers": writers,
                    }
                ),
                flush=True,
            )
            if all(ready.values()) and not writers:
                finish(config)
                return 0
            if not writers and not all(ready.values()):
                raise RuntimeError(
                    "No live shard worker but completion missing; do not restart blindly"
                )
            time.sleep(args.interval)
    raise TimeoutError("Finalize watcher wait expired; no automatic prediction rerun")


if __name__ == "__main__":
    sys.exit(main())
