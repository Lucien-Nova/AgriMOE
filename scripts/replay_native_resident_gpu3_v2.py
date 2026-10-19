#!/usr/bin/env python3
"""GPU3 CPU-initialized resident replay; no confirmation inputs or reference scoring."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

from scripts.prepare_w35_candidate_head_pilot import digest, write_json
from scripts.native_streaming_frozen_guard import FrozenStreamingGuard

ROOT = Path(__file__).resolve().parents[1]
GPU3 = "GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75"


def checked(spec):
    p = Path(spec["path"])
    p = p if p.is_absolute() else ROOT / p
    if digest(p) != spec["sha256"]:
        raise ValueError(f"Engineering replay artifact changed: {p}")
    return p


def positions(rows):
    by_group = {}
    for i, row in enumerate(rows):
        key = (row["source_category"], row["answer_mode"])
        old = by_group.get(key)
        if old is None or row["sample_id"] < rows[old]["sample_id"]:
            by_group[key] = i
    return [by_group[key] for key in sorted(by_group)]


def require_gpu3(config):
    from scripts import run_w35_native_dense_fallback_gpu5 as resources

    resources.require_offline_environment()
    resources.GPU5_UUID = GPU3
    try:
        return resources.require_gpu5({**config, "shared_gpu_allowed": False})
    except RuntimeError as error:
        raise RuntimeError(str(error).replace("GPU5", "GPU3")) from error


def validate_registration(config):
    if (
        config.get("status") != "NATIVE_BF16_RESIDENT_REPLAY_REGISTERED"
        or config.get("test_allowed") is not False
        or config.get("gpu_uuid") != GPU3
        or os.environ.get("CUDA_VISIBLE_DEVICES") != GPU3
    ):
        raise PermissionError("Explicit reference-free GPU3 engineering replay required")
    checked(config["parent_registration"])
    for entry in config["implementation"]:
        checked(entry)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    if digest(a.config) != a.sha256:
        raise ValueError("Engineering replay config changed")
    c = json.loads(a.config.read_text())
    validate_registration(c)
    require_gpu3(c)
    if (ROOT / c["output"]).exists():
        raise FileExistsError("Engineering replay output already consumed")
    import torch

    free = torch.cuda.mem_get_info()[0] / 2 ** 20
    if free < c["minimum_free_mib"]:
        raise RuntimeError(f"GPU3 replay capacity low: {free}")
    torch.cuda.set_per_process_memory_fraction(c["memory_fraction"])
    rows = json.loads(checked(c["public_requests"]).read_text())["records"]
    idx = positions(rows)
    freeze = json.loads(checked(c["freeze_manifest"]).read_text())
    for spec in freeze["files"].values():
        checked(spec)
    for name, sha in freeze["official_model_files"].items():
        if digest(Path(freeze["model_root"]) / name) != sha:
            raise ValueError("Native base changed")
    archived = {}
    for name, spec in c["archived_predictions"].items():
        expected = json.loads(checked(spec).read_text())["records"]
        if [r["sample_id"] for r in expected] != [r["sample_id"] for r in rows]:
            raise ValueError("Archived/public request identities differ")
        archived[name] = {r["sample_id"]: r["prediction"] for r in expected}
    out = ROOT / c["output"]
    require_gpu3(c)
    out.mkdir(parents=True, exist_ok=False)
    from scripts.native_bf16_resident import load_native_bf16_resident
    from scripts.confirm_native_dense_gpu4 import generate

    selected = [rows[i] for i in idx]
    results = {}
    for name, adapter_path in [("native", None), ("native_lora", Path(freeze["adapter_dir"]))]:
        write_json(
            out / "progress.json",
            {
                "phase": "PUBLIC_REQUEST_ENGINEERING_REPLAY",
                "arm": name,
                "reference_answers_read": False,
            },
        )
        print("ENGINEERING_STREAM_REPLAY", name, len(selected), flush=True)
        require_gpu3(c)
        adapter = load_native_bf16_resident(Path(freeze["model_root"]), adapter_path)
        guard = FrozenStreamingGuard(adapter.model)
        predictions = generate(adapter, selected)
        guard.check(full=True)
        values = [
            {
                **r,
                "archived_prediction": archived[name][r["sample_id"]],
                "exact_match_to_archived": r["prediction"] == archived[name][r["sample_id"]],
            }
            for r in predictions
        ]
        results[name] = {
            "frozen_weight_fingerprint_sha256": guard.sha256,
            "frozen_weights_unchanged": True,
            "n": len(values),
            "exact_matches": sum(r["exact_match_to_archived"] for r in values),
            "rows": values,
        }
        write_json(out / f"{name}_replay.json", results[name])
        del guard, adapter
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        print(
            "RESIDENT_RELEASE_MIB",
            torch.cuda.memory_allocated() / 2 ** 20,
            torch.cuda.memory_reserved() / 2 ** 20,
            flush=True,
        )
        time.sleep(2)
    report = {
        "status": "NATIVE_BF16_RESIDENT_ENGINEERING_REPLAY_COMPLETE",
        "passed": all(
            r["exact_matches"] == r["n"] and r["frozen_weights_unchanged"] for r in results.values()
        ),
        "results": results,
        "reference_answers_read": False,
        "performance_metric_computed": False,
        "original_checkpoint_precision": "bf16, no quantization",
        "execution_device": "GPU3 only",
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20,
        "config_sha256": a.sha256,
        "parent_registration_sha256": c["parent_registration"]["sha256"],
        "gpu_uuid": GPU3,
        "parameter_updates": 0,
        "new_confirmation_cohort_consumed": False,
    }
    streaming_report = json.loads(checked(c["streaming_equivalence_report"]).read_text())
    fingerprints_equal = all(
        result["frozen_weight_fingerprint_sha256"]
        == streaming_report["results"][arm]["frozen_weight_fingerprint_sha256"]
        for arm, result in results.items()
    )
    report["fingerprints_equal_to_streaming"] = fingerprints_equal
    report["passed"] = report["passed"] and fingerprints_equal
    report["cpu_weight_offload"] = False
    report["loader"] = "archived pilot CPU-initialized GPU-resident BF16"
    write_json(out / "replay_report.json", report)
    write_json(out / "progress.json", {"phase": "FINISHED", "passed": report["passed"]})
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
