#!/usr/bin/env python3
"""User-authorized shared GPU7 shard1 handoff, preserving sealed GPU5 shard2."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts import run_rsgpt_parallel_gpu245_resume_v2 as base

ROOT = base.ROOT
GPU5 = base.GPU_UUIDS["shard2"]
GPU7 = "GPU-1de8deba-8f38-86a3-1300-f9fbf0d5527b"
PARENT_PATH = (
    "configs/formal_comparisons/stage2/rsgpt_parallel_gpu245_resume_gpu4fix_20261008_v2.json"
)
PARENT_SHA = "7575b7baa82a182d9dcaf2dd51328de84a38ac73011ad5659285fcf929b5db5b"
STATUS = "RSGPT_SHARD1_GPU7_SHARED_HANDOFF_REGISTERED"


def validate_config(config, script):
    parent_path = ROOT / PARENT_PATH
    if base.runner.digest(parent_path) != PARENT_SHA:
        raise ValueError("Registered parent changed")
    parent = json.loads(parent_path.read_text())
    mutable = {"status", "scope", "gpu_uuids", "implementation", "shard_outputs", "merge_policy"}
    for key, value in parent.items():
        if key not in mutable and config.get(key) != value:
            raise PermissionError(f"Frozen RSGPT contract changed: {key}")
    expected_gpus = {**parent["gpu_uuids"], "shard1": GPU7}
    if config.get("status") != STATUS or config.get("gpu_uuids") != expected_gpus:
        raise PermissionError("Only shard1 GPU7 hardware handoff is allowed")
    if config.get("parent_registration") != {"path": PARENT_PATH, "sha256": PARENT_SHA}:
        raise PermissionError("Parent registration differs")
    if config.get("implementation") != {
        "path": "scripts/run_rsgpt_shard1_gpu7_handoff.py",
        "sha256": base.runner.digest(script),
    }:
        raise ValueError("Handoff entry source changed")
    for name in ("shard0", "shard2"):
        if config["shard_outputs"][name] != parent["shard_outputs"][name]:
            raise PermissionError("Inherited running shard output changed")
    if config["shard_outputs"]["shard1"] in parent["shard_outputs"].values():
        raise PermissionError("Handoff must use a new shard1 directory")
    if (
        config.get("shared_gpu_allowed") is not True
        or config.get("minimum_free_mib") != 34000
        or config.get("memory_fraction") != 0.67
        or config.get("approved_existing_pids") != [2038138]
        or config.get("user_authorized_gpu7_sharing") is not True
    ):
        raise PermissionError("Explicit user-authorized GPU7 sharing contract required")
    for entry in config["dependencies"]:
        path = ROOT / entry["path"]
        if base.runner.digest(path) != entry["sha256"]:
            raise ValueError(f"Handoff dependency changed: {path}")


def verify_upstream(config, job, records):
    folder, raw = base.shard_paths(config, "shard2")
    marker = folder / "completion.json"
    if not marker.is_file():
        raise RuntimeError("GPU5 shard2 has not completed; no handoff")
    completed = json.loads(marker.read_text())
    identity = json.loads((folder / "identity.json").read_text())
    start, end = config["ranges"]["shard2"]
    expected = {
        "config_sha256": config["inherited_v1_config_sha256"],
        "model_id": base.MODEL_ID,
        "checkpoint_sha256": job["checkpoint_artifact"]["sha256"],
        "gpu_uuid": GPU5,
        "start": start,
        "end": end,
    }
    if identity != expected:
        raise ValueError("Upstream checkpoint/range/hardware identity differs")
    rows = base.read_jsonl(raw)
    if (
        completed.get("status") != "RSGPT_GPU245_SHARD2_COMPLETE"
        or completed.get("config_sha256") != config["inherited_v1_config_sha256"]
        or completed.get("parameter_updates") != 0
        or len(rows) != end - start
        or completed.get("row_count") != len(rows)
        or completed.get("predictions_sha256") != base.runner.digest(raw)
    ):
        raise ValueError("Upstream completion seal differs")
    base.validate_range_rows(rows, records, start, job["checkpoint_artifact"]["sha256"])
    return completed


def resources(config):
    from scripts import run_w35_native_dense_fallback_gpu5 as resource

    resource.require_offline_environment()
    resource.GPU5_UUID = GPU7
    uuid, free, pids = resource._gpu_query()
    foreign = [pid for pid in pids if pid != os.getpid()]
    if any(pid not in config["approved_existing_pids"] for pid in foreign):
        raise RuntimeError(f"Unregistered extra GPU7 processes: {foreign}")
    return resource.require_gpu5(config)


def refuse_duplicate_shard1(proc_root=Path("/proc")):
    old_modules = {
        "scripts.run_rsgpt_parallel_gpu245_resume",
        "scripts.run_rsgpt_parallel_gpu245_resume_v2",
    }
    for folder in proc_root.iterdir():
        if not folder.name.isdigit() or int(folder.name) == os.getpid():
            continue
        try:
            argv = (folder / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if not argv or not Path(argv[0]).name.startswith("python"):
            continue
        if any(module in argv for module in old_modules) and "--mode" in argv:
            index = argv.index("--mode")
            if index + 1 < len(argv) and argv[index + 1] == "shard1":
                raise PermissionError(f"Old shard1 worker still live: PID {folder.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("check", "shard1", "merge", "finalize"), required=True)
    args = parser.parse_args()
    if base.runner.digest(args.config) != args.sha256:
        raise ValueError("Handoff registration changed")
    config = json.loads(args.config.read_text())
    validate_config(config, Path(__file__))
    config["config_sha256"] = args.sha256
    lock, lock_sha, job, records = base.load_identity(config)
    verify_upstream(config, job, records)
    if args.mode in ("check", "shard1"):
        if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU7:
            raise PermissionError("Physical GPU7 handoff required")
        gate = resources(config)
        if args.mode == "check":
            print(
                json.dumps(
                    {"status": "RSGPT_GPU7_SHARED_HANDOFF_PREFLIGHT_PASS", "resources": gate}
                ),
                flush=True,
            )
        else:
            # Old empty GPU4 shard1 namespaces must never have become active in parallel.
            parent = json.loads((ROOT / PARENT_PATH).read_text())
            old = ROOT / parent["shard_outputs"]["shard1"] / "predictions.jsonl"
            if old.exists() and old.stat().st_size:
                raise PermissionError("GPU4 shard1 now has predictions; refuse duplicate range")
            refuse_duplicate_shard1()
            import torch

            torch.cuda.set_per_process_memory_fraction(config["memory_fraction"], device=0)
            base.run_shard(config, "shard1", job, records)
    elif args.mode == "merge":
        base.merge(config, job, records)
    else:
        output = base.runner.resolve(job["output"])
        if not (output / "predictions_complete.json").is_file():
            raise RuntimeError("Cannot score incomplete RSGPT predictions")
        base.runner.finalize_job(lock, lock_sha, base.MODEL_ID)


if __name__ == "__main__":
    main()
