#!/usr/bin/env python3
"""Registered GPU3 continuation; preserve the GPU4 native arm and declare mixed hardware."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from scripts import resume_native_dense_gpu4_confirmation as core
from scripts.prepare_w35_candidate_head_pilot import digest

ROOT = core.ROOT
GPU3 = "GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75"
PARENT_SHA = "9b9e65b7e6ae9934b51e5515c6e00550790be6f9256aa69d5eb167c9bdbe75e3"
PARENT_PATH = "configs/formal_comparisons/stage3/native_dense_gpu4_confirmation_20261004_v3.json"
SOURCE_FILES = {**core.INITIAL, "progress.json": core.INITIAL_PROGRESS_SHA}
REPLAY_CONFIG_SHA = "f8275f87a2d44625e8e9cf600679fa300e4fd0f4224b6e9c801c5e73729d710b"


def artifact(spec):
    path = Path(spec["path"])
    return core.checked(path if path.is_absolute() else ROOT / path, spec["sha256"])


def validate_registration(path, sha):
    config = core.read_json(core.checked(path, sha))
    if (
        config.get("status") != "NATIVE_DENSE_GPU3_CONTINUATION_REGISTERED"
        or config.get("gpu_uuid") != GPU3
        or os.environ.get("CUDA_VISIBLE_DEVICES") != GPU3
        or config.get("test_allowed") is not False
        or config.get("shared_gpu_allowed") is not False
    ):
        raise PermissionError("Explicit reference-free GPU3 continuation registration required")
    if config.get("source_config_sha256") != PARENT_SHA:
        raise ValueError("Parent confirmation SHA differs")
    parent = core.read_json(core.checked(ROOT / PARENT_PATH, PARENT_SHA))
    if config.get("parent_registration") != {"path": PARENT_PATH, "sha256": PARENT_SHA}:
        raise ValueError("Parent registration differs")
    mutable = {
        "status",
        "gpu_uuid",
        "output",
        "shared_gpu_allowed",
        "loader_policy",
        "implementation",
    }
    for key, value in parent.items():
        if key not in mutable and config.get(key) != value:
            raise ValueError(f"Frozen confirmation contract changed: {key}")
    if config["implementation"][: len(parent["implementation"])] != parent["implementation"]:
        raise ValueError("Frozen implementation pins changed")
    if (
        config.get("source_output") != parent["output"]
        or config.get("source_files") != SOURCE_FILES
    ):
        raise ValueError("Frozen source snapshot registration differs")
    if (ROOT / config["output"]).resolve() == (ROOT / parent["output"]).resolve():
        raise PermissionError("Cannot write to the original GPU4 confirmation")
    amendment = config.get("hardware_amendment", {})
    expected_arms = {a: parent["gpu_uuid"] if a == "native" else GPU3 for a in core.ARMS}
    if (
        amendment.get("arm_gpu_uuids") != expected_arms
        or amendment.get("same_gpu4_only_confirmation") is not False
        or amendment.get("native_predictions_reused_without_generation") is not True
        or amendment.get("reference_answers_opened_at_registration") is not False
    ):
        raise PermissionError("Hardware amendment must explicitly declare mixed hardware")
    for spec in config["implementation"]:
        artifact(spec)
    replay = core.read_json(artifact(config["engineering_replay"]))
    if (
        replay.get("passed") is not True
        or replay.get("gpu_uuid") != GPU3
        or replay.get("config_sha256") != REPLAY_CONFIG_SHA
        or replay.get("reference_answers_read") is not False
        or replay.get("new_confirmation_cohort_consumed") is not False
        or set(replay.get("results", {})) != {"native", "native_lora"}
        or any(
            r.get("n") != 5
            or r.get("exact_matches") != 5
            or r.get("frozen_weights_unchanged") is not True
            for r in replay.get("results", {}).values()
        )
    ):
        raise PermissionError("GPU3 reference-free, frozen-weight engineering replay must PASS")
    return config


def frozen_inputs(config):
    freeze = core.read_json(artifact(config["freeze_manifest"]))
    if freeze.get("status") != "NATIVE_DENSE_JOINT_CANDIDATE_FROZEN":
        raise PermissionError("Dense adapter is not frozen")
    for spec in freeze["files"].values():
        artifact(spec)
    for name, sha in freeze["official_model_files"].items():
        core.checked(Path(freeze["model_root"]) / name, sha)
    cohort = core.read_json(artifact(config["cohort_manifest"]))
    if (
        cohort.get("status") != "NATIVE_DENSE_CONFIRMATION_COHORT_FROZEN"
        or cohort.get("passed") is not True
    ):
        raise PermissionError("Cohort is not frozen and approved")
    if (
        cohort["files"]["public"]["sha256"] != core.PUBLIC_SHA
        or cohort["files"]["references"]["sha256"] != core.REFERENCES_SHA
    ):
        raise ValueError("Cohort public/reference registration changed")
    # Only inspect the reference SHA registered in the frozen manifest, not the file.
    rows = core.read_json(artifact(cohort["files"]["public"]))["records"]
    if (
        len(rows) != 400
        or len({r["sample_id"] for r in rows}) != 400
        or len({r["image_sha256"] for r in rows}) != 400
    ):
        raise ValueError("Expected 400 distinct registered samples/images")
    if any(
        r.get("dataset") != "PlantDoc"
        or r.get("split") != "train"
        or "answer" in r
        or "semantic_label" in r
        for r in rows
    ):
        raise PermissionError("Public confirmation inputs contain labels or wrong data role")
    return freeze, cohort, rows


def source_snapshot(config):
    source = ROOT / config["source_output"]
    if (
        source.is_symlink()
        or not source.is_dir()
        or {p.name for p in source.iterdir()} != set(SOURCE_FILES)
    ):
        raise ValueError("Original GPU4 source must remain exactly the native-only snapshot")
    for name, sha in SOURCE_FILES.items():
        core.checked(source / name, sha)
    progress = core.read_json(source / "progress.json")
    if progress.get("references_read") is not False or progress.get("arm") != "native":
        raise PermissionError("GPU4 source is no longer the reference-free native-only snapshot")
    return source


def initialize(config, rows):
    out = ROOT / config["output"]
    if out.exists():
        core.validate_state(config, rows)
        return
    source = source_snapshot(config)
    core.validate_state({**config, "output": config["source_output"]}, rows)
    staged = Path(tempfile.mkdtemp(prefix=f".{out.name}.init.", dir=out.parent))
    try:
        for name, sha in SOURCE_FILES.items():
            shutil.copyfile(source / name, staged / name)
            core.checked(staged / name, sha)
            with (staged / name).open("rb") as stream:
                os.fsync(stream.fileno())
        source_snapshot(config)
        if out.exists():
            raise FileExistsError("GPU3 output appeared during initialization")
        os.rename(staged, out)
        fd = os.open(out.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if staged.exists():
            shutil.rmtree(staged)
    core.validate_state(config, rows)


def resource_gate(config):
    from scripts import run_w35_native_dense_fallback_gpu5 as resources

    resources.require_offline_environment()
    resources.GPU5_UUID = GPU3
    try:
        return resources.require_gpu5({**config, "shared_gpu_allowed": False})
    except RuntimeError as error:
        reason = str(error).replace("GPU5", "GPU3")
        if "foreign processes" in reason or "MiB free; need" in reason:
            raise core.original.ResourceUnavailable(reason) from error
        raise RuntimeError(reason) from error


@contextmanager
def configured_core(config, path, sha):
    names = (
        "CONFIG",
        "CONFIG_SHA",
        "REPLAY",
        "REPLAY_SHA",
        "recovery_identity",
        "preflight",
        "resource_gate",
        "confirmation_result",
    )
    saved = {name: getattr(core, name) for name in names}
    core.CONFIG = str(path)
    core.CONFIG_SHA = sha
    core.REPLAY = config["engineering_replay"]["path"]
    core.REPLAY_SHA = config["engineering_replay"]["sha256"]

    def identity():
        amendment_hash = hashlib.sha256(
            json.dumps(config["hardware_amendment"], sort_keys=True,).encode()
        ).hexdigest()
        return {
            **saved["recovery_identity"](),
            "entry_source_sha256": digest(Path(__file__)),
            "source_config_sha256": PARENT_SHA,
            "hardware_amendment_sha256": amendment_hash,
            "weight_storage": "validated CPU storage with GPU3-only adapted/control execution",
            "loader_policy_change": "registered mixed GPU4-native / GPU3-adapted continuation",
            "arm_gpu_uuids": config["hardware_amendment"]["arm_gpu_uuids"],
        }

    def preflight():
        current = validate_registration(path, sha)
        freeze, cohort, rows = frozen_inputs(current)
        source_snapshot(current)
        out, donors, predictions = core.validate_state(current, rows)
        return current, freeze, cohort, rows, out, donors, predictions

    def result(*args):
        report = saved["confirmation_result"](*args)
        report["status"] = "NATIVE_DENSE_GPU3_CONTINUATION_CONFIRMATION_COMPLETE"
        report["candidate_only_not_final_model"] = True
        report["hardware_amendment"] = config["hardware_amendment"]
        report["source_config_sha256"] = PARENT_SHA
        report["original_gpu4_only_confirmation_completed"] = False
        return report

    core.recovery_identity = identity
    core.preflight = preflight
    core.resource_gate = resource_gate
    core.confirmation_result = result
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(core, name, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = args.config.resolve()
    config = validate_registration(path, args.sha256)
    with configured_core(config, path, args.sha256):
        freeze, cohort, rows = frozen_inputs(config)
        source_snapshot(config)
        target = ROOT / config["output"]
        state_config = config if target.exists() else {**config, "output": config["source_output"]}
        _, _, predictions = core.validate_state(state_config, rows)
        if args.check:
            resources = (
                resource_gate(config)
                if len(predictions) < len(core.ARMS)
                else {"gpu_required": False}
            )
            print(
                json.dumps(
                    {
                        "status": "GPU3_CONTINUATION_PREFLIGHT_PASS",
                        "resources": resources,
                        "completed_arms": list(predictions),
                        "references_opened": False,
                        "hardware_amendment": config["hardware_amendment"],
                    }
                ),
                flush=True,
            )
            return 0
        with (target.parent / f".{target.name}.streaming.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another continuation owns the lock") from error
            if len(predictions) < len(core.ARMS):
                resource_gate(config)
            initialize(config, rows)
            core.run()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except core.original.ResourceUnavailable as error:
        print(json.dumps({"status": "GPU3_RESOURCE_WAIT", "reason": str(error)}), flush=True)
        raise SystemExit(2)
