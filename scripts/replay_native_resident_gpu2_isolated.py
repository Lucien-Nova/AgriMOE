#!/usr/bin/env python3
"""Reference-free transport replay, with each resident model in a separate process."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.prepare_w35_candidate_head_pilot import digest
from scripts import replay_native_streaming_gpu3_v2 as archived
from scripts.resume_native_dense_gpu4_confirmation import atomic_json

ROOT = archived.ROOT
GPU2 = "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0"
PARENT = "configs/formal_comparisons/stage3/native_bf16_streaming_replay_gpu3_20261008_v2.json"
PARENT_SHA = "f8275f87a2d44625e8e9cf600679fa300e4fd0f4224b6e9c801c5e73729d710b"


def checked(spec):
    path = Path(spec["path"])
    path = path if path.is_absolute() else ROOT / path
    if path.is_symlink() or digest(path) != spec["sha256"]:
        raise ValueError(f"Frozen replay artifact changed: {path}")
    return path


def validate(config):
    if (
        config.get("status") != "NATIVE_RESIDENT_GPU2_ISOLATED_REPLAY_REGISTERED"
        or config.get("gpu_uuid") != GPU2
        or os.environ.get("CUDA_VISIBLE_DEVICES") != GPU2
        or config.get("test_allowed") is not False
        or config.get("shared_gpu_allowed") is not False
    ):
        raise PermissionError("Exclusive registered GPU2 reference-free replay required")
    parent = json.loads(checked({"path": PARENT, "sha256": PARENT_SHA}).read_text())
    for key in ["public_requests", "freeze_manifest", "archived_predictions"]:
        if config[key] != parent[key]:
            raise ValueError("Archived replay inputs changed")
    if config.get("minimum_free_mib") != 30000 or config.get("memory_fraction") != 0.4:
        raise ValueError("Resident replay budget changed")
    for spec in config["implementation"]:
        checked(spec)
    reference = json.loads(checked(config["streaming_equivalence_report"]).read_text())
    if (
        reference.get("passed") is not True
        or reference.get("reference_answers_read") is not False
        or reference.get("config_sha256") != PARENT_SHA
    ):
        raise PermissionError("Archived streaming replay must PASS")
    return reference


def resource_gate(config, *, resident=False):
    from scripts import run_w35_native_dense_fallback_gpu5 as resources

    resources.require_offline_environment()
    resources.GPU5_UUID = GPU2
    return resources.require_gpu5(
        {**config, "minimum_free_mib": 6000 if resident else 30000, "shared_gpu_allowed": False}
    )


def arm_worker(config, config_sha, arm):
    reference = validate(config)
    resource_gate(config)
    out = ROOT / config["output"]
    path = out / f"{arm}_replay.json"
    if path.exists():
        raise FileExistsError("Replay arm already completed")
    public = json.loads(checked(config["public_requests"]).read_text())["records"]
    output = json.loads(checked(config["archived_predictions"][arm]).read_text())["records"]
    if [r["sample_id"] for r in output] != [r["sample_id"] for r in public]:
        raise ValueError("Archived request IDs/order differ")
    selected = [public[i] for i in archived.positions(public)]
    if len(selected) != 5:
        raise ValueError("Expected fixed5 archived public requests")
    freeze = json.loads(checked(config["freeze_manifest"]).read_text())
    for spec in freeze["files"].values():
        checked(spec)
    for name, sha in freeze["official_model_files"].items():
        checked({"path": str(Path(freeze["model_root"]) / name), "sha256": sha})
    import torch
    from scripts.native_bf16_resident import load_native_bf16_resident
    from scripts.native_streaming_frozen_guard import FrozenStreamingGuard
    from scripts.confirm_native_dense_gpu4 import generate

    torch.cuda.set_per_process_memory_fraction(config["memory_fraction"])
    resource_gate(config)
    adapter = load_native_bf16_resident(
        Path(freeze["model_root"]), None if arm == "native" else Path(freeze["adapter_dir"])
    )
    guard = FrozenStreamingGuard(adapter.model)
    if guard.sha256 != reference["results"][arm]["frozen_weight_fingerprint_sha256"]:
        raise ValueError("Resident weights differ from archived streaming weights")
    resource_gate(config, resident=True)
    print("GPU2_ISOLATED_REPLAY", arm, len(selected), flush=True)
    pred = generate(adapter, selected)
    guard.check(full=True)
    by_id = {r["sample_id"]: r["prediction"] for r in output}
    rows = [
        {
            **r,
            "archived_prediction": by_id[r["sample_id"]],
            "exact_match_to_archived": r["prediction"] == by_id[r["sample_id"]],
        }
        for r in pred
    ]
    result = {
        "arm": arm,
        "config_sha256": config_sha,
        "n": len(rows),
        "exact_matches": sum(r["exact_match_to_archived"] for r in rows),
        "frozen_weights_unchanged": True,
        "frozen_weight_fingerprint_sha256": guard.sha256,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20,
        "rows": rows,
        "reference_answers_read": False,
        "new_confirmation_cohort_consumed": False,
    }
    atomic_json(path, result)
    print("GPU2_ISOLATED_ARM_COMPLETE", arm, result["exact_matches"], flush=True)
    # Process exit releases all model/hook references; no second model in this worker.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=["run", "native", "native_lora"], default="run")
    args = parser.parse_args()
    config = json.loads(
        checked({"path": str(args.config.resolve()), "sha256": args.sha256}).read_text()
    )
    validate(config)
    if args.mode != "run":
        arm_worker(config, args.sha256, args.mode)
        return
    resource_gate(config)
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=False)
    for arm in ["native", "native_lora"]:
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.replay_native_resident_gpu2_isolated",
                "--config",
                str(args.config.resolve()),
                "--sha256",
                args.sha256,
                "--mode",
                arm,
            ],
            cwd=ROOT,
            check=True,
        )
        resource_gate(config)
    results = {
        arm: json.loads((out / f"{arm}_replay.json").read_text())
        for arm in ["native", "native_lora"]
    }
    report = {
        "status": "NATIVE_RESIDENT_GPU2_ISOLATED_ENGINEERING_REPLAY_COMPLETE",
        "config_sha256": args.sha256,
        "gpu_uuid": GPU2,
        "results": results,
        "passed": all(
            r["n"] == 5 and r["exact_matches"] == 5 and r["frozen_weights_unchanged"]
            for r in results.values()
        ),
        "reference_answers_read": False,
        "performance_metric_computed": False,
        "new_confirmation_cohort_consumed": False,
        "parameter_updates": 0,
        "original_checkpoint_precision": "bf16, no quantization",
        "execution_device": "GPU2 only",
        "isolated_model_processes": True,
    }
    atomic_json(out / "replay_report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
