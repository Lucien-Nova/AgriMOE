#!/usr/bin/env python3
"""Registered GPU2 resident continuation of immutable GPU4/GPU3 predictions."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import tempfile
from pathlib import Path

from scripts import resume_native_dense_gpu4_confirmation as core
from scripts import resume_native_dense_gpu3_confirmation as source_entry
from scripts import replay_native_resident_gpu2_isolated as transport
from scripts.prepare_w35_candidate_head_pilot import digest

ROOT = core.ROOT
GPU2 = transport.GPU2
SOURCE_CONFIG = (
    "configs/formal_comparisons/stage3/native_dense_gpu3_confirmation_continuation_20261008_v1.json"
)
SOURCE_SHA = "2603eff96fe8ba46b0cbb9267ef17bf0b93f541a2c936e60ba6fb24b71943a80"


def artifact(spec):
    path = Path(spec["path"])
    return core.checked(path if path.is_absolute() else ROOT / path, spec["sha256"])


def validate_config(config):
    if (
        config.get("status") != "NATIVE_DENSE_GPU2_RESIDENT_CONTINUATION_REGISTERED"
        or config.get("gpu_uuid") != GPU2
        or os.environ.get("CUDA_VISIBLE_DEVICES") != GPU2
        or config.get("shared_gpu_allowed") is not False
    ):
        raise PermissionError("Exclusive registered GPU2 continuation required")
    parent = core.read_json(core.checked(ROOT / SOURCE_CONFIG, SOURCE_SHA))
    for key in [
        "seed",
        "test_allowed",
        "freeze_manifest",
        "cohort_manifest",
        "arms",
        "gate_thresholds",
        "memory_fraction",
        "minimum_free_mib",
        "model_update_policy",
        "next_policy",
    ]:
        if config.get(key) != parent[key]:
            raise ValueError(f"Frozen confirmation contract changed: {key}")
    if config.get("source_registration") != {"path": SOURCE_CONFIG, "sha256": SOURCE_SHA}:
        raise ValueError("GPU3 source registration changed")
    if config.get("source_output") != parent["output"] or config["output"] in [
        parent["output"],
        parent["source_output"],
    ]:
        raise PermissionError("New continuation cannot overwrite prior predictions")
    expected_files = {
        *core.INITIAL,
        "progress.json",
        "streaming_resume.json",
        "adapted_checkpoint.json",
    }
    if set(config["source_files"]) != expected_files or config.get("source_adapted_count") != 169:
        raise ValueError("Expected registered169-sample source snapshot")
    expected_hardware = {
        "native": {"gpu_uuid": core.original.GPU4, "range": [0, 400]},
        "adapted": [
            {"gpu_uuid": source_entry.GPU3, "range": [0, 169]},
            {"gpu_uuid": GPU2, "range": [169, 400]},
        ],
        "adapted_no_image": {"gpu_uuid": GPU2, "range": [0, 400]},
        "adapted_wrong_image": {"gpu_uuid": GPU2, "range": [0, 400]},
    }
    if config.get("hardware_amendment", {}).get("arm_execution_segments") != expected_hardware:
        raise ValueError("Mixed-hardware execution must be explicitly registered")
    for spec in parent["implementation"] + config["implementation"]:
        artifact(spec)
    replay = core.read_json(artifact(config["engineering_replay"]))
    if (
        replay.get("status") != "NATIVE_RESIDENT_GPU2_ISOLATED_ENGINEERING_REPLAY_COMPLETE"
        or replay.get("gpu_uuid") != GPU2
        or replay.get("passed") is not True
        or replay.get("reference_answers_read") is not False
        or replay.get("new_confirmation_cohort_consumed") is not False
        or replay.get("config_sha256") != config["engineering_replay_registration"]["sha256"]
        or set(replay["results"]) != {"native", "native_lora"}
        or any(
            r["n"] != 5 or r["exact_matches"] != 5 or r["frozen_weights_unchanged"] is not True
            for r in replay["results"].values()
        )
    ):
        raise PermissionError("GPU2 frozen-weight reference-free engineering replay must PASS")
    artifact(config["engineering_replay_registration"])
    return parent, replay


def source_records(config, parent, rows):
    folder = ROOT / config["source_output"]
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != set(config["source_files"]):
        raise ValueError("GPU3 source snapshot differs")
    for name, sha in config["source_files"].items():
        core.checked(folder / name, sha)
    if core.read_json(folder / "progress.json").get("references_read") is not False:
        raise PermissionError("Source references already opened")
    with source_entry.configured_core(parent, ROOT / SOURCE_CONFIG, SOURCE_SHA):
        core.validate_state(parent, rows)
        records = core.load_checkpoint(folder / "adapted_checkpoint.json", "adapted", rows)
    if len(records) != 169:
        raise ValueError("Source checkpoint length differs")
    return records


def identity(config, config_sha):
    return {
        "config_sha256": config_sha,
        "entry_source_sha256": digest(Path(__file__)),
        "source_config_sha256": SOURCE_SHA,
        "source_checkpoint_sha256": config["source_files"]["adapted_checkpoint.json"],
        "engineering_replay_sha256": config["engineering_replay"]["sha256"],
        "precision": "bf16, no quantization",
        "parameter_updates": 0,
    }


def payload(config, config_sha, arm, records):
    return {
        "status": "REFERENCE_FREE_CHECKPOINT",
        "references_read": False,
        "arm": arm,
        "identity": identity(config, config_sha),
        "records": records,
        "records_sha256": core.records_hash(records),
    }


def checkpoint(path, config, config_sha, arm, rows):
    value = core.read_json(path)
    if (
        value.get("identity") != identity(config, config_sha)
        or value.get("references_read") is not False
        or value.get("arm") != arm
    ):
        raise ValueError("Checkpoint provenance differs")
    records = core.prediction_records(value, rows, partial=True)
    if value.get("records_sha256") != core.records_hash(records):
        raise ValueError("Checkpoint digest differs")
    if arm == "adapted":
        source = core.read_json(
            core.checked(
                ROOT / config["source_output"] / "adapted_checkpoint.json",
                config["source_files"]["adapted_checkpoint.json"],
            )
        )["records"]
        if len(records) < len(source) or records[: len(source)] != source:
            raise ValueError("Immutable GPU3 adapted prefix changed")
    return records


def state(config, config_sha, rows, replay):
    out = ROOT / config["output"]
    allowed = {
        "native_predictions.json",
        "donors.json",
        "migration.json",
        "progress.json",
        "prediction_seal.json",
        "scoring_started.json",
        "confirmation_report.json",
    }
    allowed |= {
        f"{arm}_{kind}.json" for arm in core.ARMS[1:] for kind in ["predictions", "checkpoint"]
    }
    if out.is_symlink() or any(
        p.is_symlink() or not p.is_file() or p.name not in allowed for p in out.iterdir()
    ):
        raise ValueError("Unexpected continuation artifacts")
    if core.read_json(out / "migration.json") != identity(config, config_sha):
        raise ValueError("Migration identity differs")
    core.checked(out / "native_predictions.json", core.INITIAL["native_predictions.json"])
    core.checked(out / "donors.json", core.INITIAL["donors.json"])
    donors = core.original.blind_donors(rows, config["seed"])
    donorfile = core.read_json(out / "donors.json")
    ids = [r["sample_id"] for r in rows]
    if donorfile["recipient_ids"] != ids or donorfile["donor_ids"] != [ids[i] for i in donors]:
        raise ValueError("Frozen donor map differs")
    predictions = {}
    for i, arm in enumerate(core.ARMS):
        complete = out / f"{arm}_predictions.json"
        part = out / f"{arm}_checkpoint.json"
        if complete.exists():
            value = core.read_json(complete)
            predictions[arm] = core.prediction_records(value, rows)
            if arm != "native":
                if (
                    value.get("identity") != identity(config, config_sha)
                    or value.get("frozen_weight_fingerprint_sha256")
                    != replay["results"]["native_lora"]["frozen_weight_fingerprint_sha256"]
                    or value.get("records_sha256") != core.records_hash(predictions[arm])
                ):
                    raise ValueError("Completed arm provenance/weights/digest differ")
            if arm == "adapted":
                original = core.read_json(
                    core.checked(
                        ROOT / config["source_output"] / "adapted_checkpoint.json",
                        config["source_files"]["adapted_checkpoint.json"],
                    )
                )["records"]
                if predictions[arm][: len(original)] != original:
                    raise ValueError("Completed adapted prefix differs from original")
            if (
                part.exists()
                and checkpoint(part, config, config_sha, arm, rows) != predictions[arm]
            ):
                raise ValueError("Checkpoint and completed arm differ")
        elif part.exists():
            checkpoint(part, config, config_sha, arm, rows)
        if (complete.exists() or part.exists()) and any(
            previous not in predictions for previous in core.ARMS[:i]
        ):
            raise ValueError("Arms are not a sequential prefix")
    progress = core.read_json(out / "progress.json")
    if (out / "prediction_seal.json").exists():
        core.validate_seal(out, predictions)
    elif (
        progress.get("references_read") is not False
        or (out / "scoring_started.json").exists()
        or (out / "confirmation_report.json").exists()
    ):
        raise PermissionError("Reference/scoring activity before seal")
    scoring = out / "scoring_started.json"
    if scoring.exists() and core.read_json(scoring) != {"config_sha256": config_sha}:
        raise ValueError("Scoring registration differs")
    return out, donors, predictions


def initialize(config, config_sha, records):
    out = ROOT / config["output"]
    if out.exists():
        return
    source = ROOT / config["source_output"]
    staged = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        for name in ["native_predictions.json", "donors.json"]:
            shutil.copyfile(source / name, staged / name)
            core.checked(staged / name, core.INITIAL[name])
        core.atomic_json(staged / "migration.json", identity(config, config_sha))
        core.atomic_json(
            staged / "adapted_checkpoint.json", payload(config, config_sha, "adapted", records)
        )
        core.atomic_json(
            staged / "progress.json",
            {"phase": "FROZEN_CONFIRM_PREDICT", "arm": "adapted", "references_read": False},
        )
        if out.exists():
            raise FileExistsError("Continuation output appeared")
        os.rename(staged, out)
    finally:
        if staged.exists():
            shutil.rmtree(staged)


def run(config, config_sha, *, check=False):
    parent, replay = validate_config(config)
    freeze, cohort, rows = source_entry.frozen_inputs(config)
    records = source_records(config, parent, rows)
    out = ROOT / config["output"]
    if out.exists():
        out, donors, predictions = state(config, config_sha, rows, replay)
    else:
        predictions = {
            "native": core.prediction_records(
                core.read_json(ROOT / config["source_output"] / "native_predictions.json"), rows
            )
        }
    if (out / "confirmation_report.json").exists():
        raise FileExistsError("Confirmation already completed")
    if len(predictions) < 4:
        transport.resource_gate(config)
    if check:
        print("GPU2_PREFLIGHT_PASS_SOURCE169_REFERENCE_FILE_NOT_OPENED", flush=True)
        return
    initialize(config, config_sha, records)
    out, donors, predictions = state(config, config_sha, rows, replay)
    if len(predictions) < 4:
        import torch
        from scripts.native_bf16_resident import load_native_bf16_resident
        from scripts.native_streaming_frozen_guard import FrozenStreamingGuard

        torch.cuda.set_per_process_memory_fraction(config["memory_fraction"])
        transport.resource_gate(config)
        adapter = load_native_bf16_resident(Path(freeze["model_root"]), Path(freeze["adapter_dir"]))
        guard = FrozenStreamingGuard(adapter.model)
        if guard.sha256 != replay["results"]["native_lora"]["frozen_weight_fingerprint_sha256"]:
            raise ValueError("Resident adapted weights differ from registered replay")
        for arm in core.ARMS[1:]:
            if arm in predictions:
                continue
            transport.resource_gate(config, resident=True)
            part = out / f"{arm}_checkpoint.json"
            values = checkpoint(part, config, config_sha, arm, rows) if part.exists() else []
            core.atomic_json(
                out / "progress.json",
                {"phase": "FROZEN_CONFIRM_PREDICT", "arm": arm, "references_read": False},
                replace=True,
            )

            def save(current):
                guard.check()
                transport.resource_gate(config, resident=True)
                core.atomic_json(part, payload(config, config_sha, arm, current), replace=True)

            print("GPU2_CONFIRM_ARM", arm, "resume", len(values), flush=True)
            core.generate_resume(
                adapter,
                rows,
                values,
                save,
                no_image=arm == "adapted_no_image",
                donors=donors if arm == "adapted_wrong_image" else None,
            )
            guard.check(full=True)
            completed = {
                "status": "SEALED_REFERENCE_FREE",
                "records": values,
                "records_sha256": core.records_hash(values),
                "identity": identity(config, config_sha),
                "frozen_weight_fingerprint_sha256": guard.sha256,
            }
            core.prediction_records(completed, rows)
            core.atomic_json(out / f"{arm}_predictions.json", completed)
        del guard, adapter
        torch.cuda.empty_cache()
    out, donors, predictions = state(config, config_sha, rows, replay)
    if set(predictions) != set(core.ARMS):
        raise PermissionError("Four completed arms required")
    seal = out / "prediction_seal.json"
    if not seal.exists():
        core.atomic_json(
            seal,
            {
                "status": "ALL_FOUR_ARMS_SEALED",
                "sha256": {
                    f"{a}_predictions.json": digest(out / f"{a}_predictions.json")
                    for a in core.ARMS
                },
            },
        )
    core.validate_seal(out, predictions)
    if not (out / "scoring_started.json").exists():
        core.atomic_json(out / "scoring_started.json", {"config_sha256": config_sha})
    core.atomic_json(
        out / "progress.json",
        {"phase": "FROZEN_CONFIRM_SCORE", "references_read": True},
        replace=True,
    )
    reference_rows = core.read_json(artifact(cohort["files"]["references"]))["records"]
    refs = {r["sample_id"]: r for r in reference_rows}
    if len(refs) != 400 or len(reference_rows) != 400:
        raise ValueError("Reference count differs")
    report = core.confirmation_result(rows, refs, predictions, donors, config, config_sha)
    report.update(
        {
            "status": "NATIVE_DENSE_GPU2_RESIDENT_CONTINUATION_CONFIRMATION_COMPLETE",
            "candidate_only_not_final_model": True,
            "hardware_amendment": config["hardware_amendment"],
            "original_gpu4_only_confirmation_completed": False,
            "source_config_sha256": SOURCE_SHA,
            "migration_identity": identity(config, config_sha),
        }
    )
    core.atomic_json(out / "confirmation_report.json", report)
    core.atomic_json(
        out / "progress.json",
        {"phase": "FINISHED", "passed": report["passed"], "references_read": True},
        replace=True,
    )
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    config = core.read_json(core.checked(args.config, args.sha256))
    if args.check:
        run(config, args.sha256, check=True)
        return
    # Lock both migration source and destination to exclude concurrent resumption.
    source = ROOT / config["source_output"]
    out = ROOT / config["output"]
    with (source.parent / f".{source.name}.streaming.lock").open("a") as source_lock, (
        out.parent / f".{out.name}.resident.lock"
    ).open("a") as target_lock:
        fcntl.flock(source_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(target_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(config, args.sha256)


if __name__ == "__main__":
    main()
