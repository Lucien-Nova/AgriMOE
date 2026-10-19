"""GPU4 v5: resume LLaVA seed 20260912 from a bound 130115-row Test prefix."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from scripts import resume_external_llava_seed12_gpu4_v4 as previous
from scripts.external_shared_capacity import capacity_readiness

core, legacy, recovery = previous.core, previous.legacy, previous.recovery
ROOT = core.ROOT
SEED = 20260912
JOB = f"llava_{SEED}"
GPU = "GPU-a680361b-b871-e0f3-0e03-2e317749d1b6"
SOURCE_SHA = previous.SOURCE_SHA
PRIOR_SHA = "bdf6f66e03dd914e4d7ce4ca807e2aa61d05e1e59ba3d04a000d42a79e8e3fc3"
REGISTRATION = ROOT / "configs/formal_comparisons/stage2/external_llava_seed12_resume_gpu4_v5.json"
OUT = ROOT / "outputs/external_llava_seed12_resume_gpu4_20260914_v5"
LOG = ROOT / "logs/external_llava_seed12_resume_gpu4_20260914_v5"
FIXED = {
    "status": "EXPLICIT_RESOURCE_ONLY_TEST_RESUME",
    "job": JOB,
    "seed": SEED,
    "gpu_uuid": GPU,
    "sample_count": 188743,
    "prefix_count": 130115,
    "new_prediction_requests": 58628,
    "batch_size": 1,
    "cuda_memory_fraction": 0.45,
    "launch_min_free_mib": 26000,
    "runtime_min_free_mib": 6144,
    "parameter_updates": 0,
    "test_based_selection": False,
    "holdout_used": False,
    "automatic_retry": False,
    "weights_inputs_prompt_decoding_scorer_changed": False,
    "stops_other_processes": False,
    "foreign_uid_policy": "observe_without_signals",
    "same_uid_policy": "current_inference_pid_only",
}
IMPLEMENTATION = (
    Path(__file__).resolve(),
    ROOT / "tests/test_external_llava_resume_gpu4_seed12_v5.py",
)


def running(record):
    actual = legacy.process_record(record["pid"])
    return (
        actual is not None
        and actual["start_ticks"] == record["start_ticks"]
        and actual["state"] not in ("Z", "X")
    )


def binding(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": core.digest(path)}


def registration_template():
    prior_entry = {"path": str(previous.REGISTRATION), "sha256": PRIOR_SHA}
    prior = core.read_bound(prior_entry)
    prefix = previous.OUT / "predictions.jsonl"
    failure = previous.LOG / "failure.json"
    status = previous.OUT / "status.json"
    lane_state = previous.LOG / "lane_state.json"
    return {
        **FIXED,
        "implementation": [binding(path) for path in IMPLEMENTATION],
        "prefix": binding(prefix),
        "prefix_bytes": prefix.stat().st_size,
        "prefix_identity": binding(previous.OUT / "execution_identity.json"),
        "failure": binding(failure),
        "prior_status": binding(status),
        "prior_lane_state": binding(lane_state),
        "old_pids": [2240308],
        "adapter_builder": prior["adapter_builder"],
        "capacity_implementation": prior["capacity_implementation"],
        "source_cpu_preflight": binding(previous.LOG / "preflight.json"),
        "supersedes_resource_race": {
            "config": prior_entry,
            "failure": binding(failure),
            "status": binding(status),
            "lane_state": binding(lane_state),
            "last_durable_status_count": 130100,
            "validated_prefix_count": 130115,
            "post_status_rows": 15,
            "scientific_change": False,
            "fix": "ignore_only_pids_that_exit_between_nvidia_snapshot_and_proc_stat",
        },
        "resource_fix": {
            "gpu_uuid": GPU,
            "foreign_processes": "observe_without_signals",
            "same_uid_unknown_processes": "still_block",
            "vanished_snapshot_pids": "record_and_ignore_as_no_longer_active",
            "memory_thresholds_changed": False,
            "scientific_change": False,
        },
    }


def load(path, sha):
    if path.resolve() != REGISTRATION:
        raise ValueError("Wrong explicit continuation registration")
    config = core.read_bound({"path": str(path), "sha256": sha})
    core.require_fields(config, FIXED, "Unchanged Test scope")
    if config != registration_template():
        raise ValueError("Unknown, missing, or changed v5 continuation bindings")
    prior, source, audit = previous.load(previous.REGISTRATION, PRIOR_SHA)
    if core.checked(config["prefix"]) != previous.OUT / "predictions.jsonl":
        raise ValueError("Wrong latest failed-run prefix")
    if core.read_bound(config["prefix_identity"]) != previous.identity(prior, source, PRIOR_SHA):
        raise ValueError("Inherited weights/runtime differ")
    if core.checked(config["prefix"]).stat().st_size != config["prefix_bytes"]:
        raise ValueError("Source prefix byte count changed")
    failure = core.read_bound(config["failure"])
    core.require_fields(
        failure,
        {
            "status": "FAILED_NO_AUTOMATIC_RETRY",
            "config_sha256": PRIOR_SHA,
            "parameter_updates": 0,
            "error_type": "RuntimeError",
            "error": "Cannot establish GPU process ownership",
        },
        "Previous GPU4 resource failure",
    )
    status = core.read_bound(config["prior_status"])
    core.require_fields(
        status,
        {
            "status": "RUNNING",
            "identity": previous.identity(prior, source, PRIOR_SHA),
            "completed_predictions": 130100,
            "total_predictions": core.TOTAL,
            "inherited_predictions": 111137,
            "parameter_updates": 0,
        },
        "Last durable v4 status",
    )
    core.require_fields(
        core.read_bound(config["prior_lane_state"]),
        {"phase": "FAILED_NO_AUTOMATIC_RETRY", "returncode": 1},
        "Failed v4 lane",
    )
    for pid in config["old_pids"]:
        actual = legacy.process_record(pid)
        if actual is not None and actual["state"] not in ("Z", "X"):
            raise RuntimeError("Original lane/child not exited; never duplicate or stop it")
    return config, source, audit


def validate_row(row, sample, position):
    public = recovery.sample_public(sample, position)
    expected = {
        k: public[k]
        for k in ("dataset", "split", "sample_id", "question_id", "task_category", "image_paths")
    }
    expected.update(
        model_id="llava_v1_5_7b",
        question=sample.question,
        answer_mode=sample.answer_mode,
        options=list(sample.options),
        valid_letters=list(sample.valid_letters),
        image_labels=list(sample.image_labels),
    )
    core.require_fields(row, expected, "Source-ordered LLaVA prefix")
    if not isinstance(row.get("prediction"), str) or row.get("reference") != sample.reference:
        raise ValueError("Prediction/reference integrity differs; no content-based retry")
    grid = row.get("grid_sha256")
    if len(sample.image_paths) <= 1:
        if grid is not None:
            raise ValueError("Unexpected single-image grid")
    elif not isinstance(grid, str) or len(grid) != 64:
        raise ValueError("Multi-image grid identity missing")


def read_prefix(path, samples, count):
    rows = []
    with path.open() as stream:
        for i, line in enumerate(stream):
            if not line.endswith("\n") or not line.strip() or i >= count:
                raise ValueError("Partial/blank/extra prefix row; never truncate")
            row = json.loads(line)
            validate_row(row, samples[i], i)
            rows.append(row)
    if len(rows) != count:
        raise ValueError("Exact prefix count required")
    return rows


def load_samples_from_bound_manifests(source, audit):
    """Reload public records without repeating the already-bound image-byte audit."""
    from agrimoe.data.formal import RetainedEvaluationDataset
    from agrimoe.evaluation.formal_runner import from_retained_sample

    samples = []
    for entry in source["manifests"]:
        dataset = RetainedEvaluationDataset(
            core.checked(entry),
            expected_manifest_sha256=entry["sha256"],
            verify_image_hashes=False,
        )
        if len(dataset) != entry["records"]:
            raise ValueError("Manifest count mismatch")
        samples.extend(from_retained_sample(sample) for sample in dataset)
    recovery.original.validate_sample_identity(samples, core.TOTAL)
    public_digest = hashlib.sha256()
    for position, sample in enumerate(samples):
        public_digest.update(
            (json.dumps(recovery.sample_public(sample, position), sort_keys=True) + "\n").encode()
        )
        prompt = recovery.make_prompt(sample)
        if "<image>" in prompt.user or "<image>" in prompt.system:
            raise ValueError("Unexpected native image placeholder in the frozen shared prompt")
    if public_digest.hexdigest() != audit["public_identity_sha256"]:
        raise ValueError("Source-backed sample order differs from the public input audit")
    return samples


def process_uid(pid):
    return Path(f"/proc/{pid}").stat().st_uid


def ownership_records(snapshot):
    """Resolve owners while tolerating only processes that already exited."""

    pids = snapshot.get("pids")
    if (
        not isinstance(pids, list)
        or any(type(pid) is not int or pid <= 0 for pid in pids)
        or len(set(pids)) != len(pids)
    ):
        raise ValueError("Malformed or duplicate GPU process snapshot")
    records, vanished = [], []
    for pid in pids:
        try:
            records.append({"pid": pid, "uid": process_uid(pid)})
        except (FileNotFoundError, ProcessLookupError):
            # The process no longer exists and therefore cannot own current GPU memory.
            vanished.append(pid)
    return records, vanished


def resource(config, *, starting, required=True):
    # A new foreign PID is not an allocation failure; same-UID unknown tasks still block.
    snapshot = recovery.gpu_snapshot(GPU)
    records, vanished = ownership_records(snapshot)
    ready = capacity_readiness(
        {**snapshot, "processes": records},
        GPU,
        own_pid=os.getpid(),
        own_uid=os.getuid(),
        starting=starting,
        minimum_free_mib=config["launch_min_free_mib" if starting else "runtime_min_free_mib"],
    )
    ready["vanished_pids_during_snapshot"] = vanished
    if required and not ready["ready"]:
        raise RuntimeError(f"GPU4 capacity guard refused continuation: {ready}")
    return ready


def identity(config, source, sha):
    return {
        "continuation_config_sha256": sha,
        "source_shared_config_sha256": SOURCE_SHA,
        "job": JOB,
        "training_summary_sha256": source["jobs"][JOB]["training_summary"]["sha256"],
        "inherited_prefix": config["prefix"],
        "gpu_uuid": GPU,
    }


def gpu_job(args, config, source, audit):
    import torch

    from agrimoe.evaluation.formal_runner import _append_jsonl, _atomic_json
    from agrimoe.evaluation.formal_vlm import score_prediction_rows
    from scripts.run_external_gpu3_remaining_test import adapter_for

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU or torch.cuda.device_count() != 1:
        raise PermissionError("Only registered physical GPU4 may be visible")
    preflight = core.read_bound(
        {"path": str(LOG / "preflight.json"), "sha256": args.preflight_sha256}
    )
    core.require_fields(
        preflight,
        {
            "status": "CPU_PREFLIGHT_PASS",
            "config_sha256": args.sha256,
            "prefix_count": 130115,
            "model_forwards": 0,
        },
        "CPU pass",
    )
    summary, model_config = legacy.verify_training(source, JOB)
    samples = load_samples_from_bound_manifests(source, audit)
    OUT.mkdir(exist_ok=False)
    execution = identity(config, source, args.sha256)
    with (OUT / "execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _atomic_json(OUT / "execution_identity.json", execution)
        raw = OUT / "predictions.jsonl"
        recovery.inherit_prefix(
            core.checked(config["prefix"]), raw, config["prefix_bytes"], config["prefix"]["sha256"]
        )
        rows = read_prefix(raw, samples, config["prefix_count"])
        _atomic_json(OUT / "resource_launch.json", resource(config, starting=True))
        torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], device=0)
        adapter = adapter_for("llava", summary, model_config)
        for i in range(len(rows), core.TOTAL):
            observed = resource(config, starting=False)
            row = legacy.generate_row(adapter, samples[i], "llava", OUT)
            _append_jsonl(raw, row)
            rows.append(row)
            if len(rows) % 25 == 0 or len(rows) == core.TOTAL:
                _atomic_json(
                    OUT / "status.json",
                    {
                        "status": "RUNNING",
                        "identity": execution,
                        "completed_predictions": len(rows),
                        "total_predictions": core.TOTAL,
                        "inherited_predictions": config["prefix_count"],
                        "resource": observed,
                        "parameter_updates": 0,
                        "updated_at": recovery.utc_now(),
                    },
                )
                print(f"{recovery.utc_now()} {JOB} evaluated={len(rows)}/{core.TOTAL}", flush=True)
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
        recovery.verify_prefix_bytes(raw, config["prefix_bytes"], config["prefix"]["sha256"])
        prediction_sha = core.digest(raw)
        scoring_rows = legacy.for_scoring_rows(rows)
        aggregation = legacy.identity_audit(rows, scoring_rows, core.TOTAL)
        metrics = legacy.score_complete(scoring_rows, score_prediction_rows)
        load(args.config, args.sha256)
        if core.digest(raw) != prediction_sha:
            raise ValueError("Scoring mutated raw predictions")
        legacy.seal_summary(
            OUT,
            {
                "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
                "identity": execution,
                "model_id": source["jobs"][JOB]["model_id"],
                "seed": SEED,
                "sample_count": core.TOTAL,
                "metrics": metrics,
                "predictions_sha256": prediction_sha,
                "aggregation_repair": aggregation,
                "policy_audit": {
                    "optimizer_steps": 0,
                    "parameter_updates": 0,
                    "test_based_selection": False,
                    "holdout_used": False,
                },
                "resource_continuation": {
                    "inherited_predictions": config["prefix_count"],
                    "new_prediction_requests": config["new_prediction_requests"],
                    "weights_inputs_prompt_decoding_scorer_changed": False,
                },
            },
        )
        _atomic_json(
            OUT / "completion.json",
            {
                "status": "COMPLETED",
                "identity": execution,
                "sample_count": core.TOTAL,
                "predictions_sha256": prediction_sha,
                "formal_summary_sha256": core.digest(OUT / "formal_test_summary.json"),
                "parameter_updates": 0,
            },
        )
        print("COMPLETED; Test metrics sealed, not printed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("cpu", "gpu", "lane"), required=True)
    parser.add_argument("--preflight-sha256")
    args = parser.parse_args()
    if args.mode != "gpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("CPU/lane must hide GPUs")
    config, source, audit = load(args.config, args.sha256)
    LOG.mkdir(parents=True, exist_ok=True)
    from agrimoe.evaluation.formal_runner import _atomic_json

    if args.mode == "cpu":
        if (LOG / "preflight.json").exists():
            raise FileExistsError("Never overwrite preflight")
        source_preflight = core.read_bound(config["source_cpu_preflight"])
        core.require_fields(
            source_preflight,
            {
                "status": "CPU_PREFLIGHT_PASS",
                "config_sha256": PRIOR_SHA,
                "prefix_count": 111137,
                "model_forwards": 0,
            },
            "V4 source-order preflight",
        )
        legacy.verify_training(source, JOB)
        samples = load_samples_from_bound_manifests(source, audit)
        rows = read_prefix(core.checked(config["prefix"]), samples, config["prefix_count"])
        if any(row["grid_sha256"] is not None for row in rows):
            raise ValueError("Inherited grid files require a separate binding")
        load(args.config, args.sha256)
        _atomic_json(
            LOG / "preflight.json",
            {
                "status": "CPU_PREFLIGHT_PASS",
                "config_sha256": args.sha256,
                "prefix_count": config["prefix_count"],
                "model_forwards": 0,
            },
        )
        print(
            "CPU PASS; validated the bound 130115-row v4 prefix; no Test scores consulted",
            flush=True,
        )
        return
    if args.mode == "gpu":
        try:
            gpu_job(args, config, source, audit)
        except Exception as error:
            _atomic_json(
                LOG / "failure.json",
                {
                    "status": "FAILED_NO_AUTOMATIC_RETRY",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "config_sha256": args.sha256,
                    "parameter_updates": 0,
                },
            )
            raise
        return
    with (LOG / "lane.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = LOG / "lane_state.json"
        if state.exists():
            raise FileExistsError("No automatic lane retry")
        while True:
            ready = resource(config, starting=True, required=False)
            if ready["ready"]:
                break
            _atomic_json(
                state,
                {
                    "phase": "WAITING_FOR_GPU4_RESOURCES",
                    "readiness": ready,
                    "updated_at": recovery.utc_now(),
                },
            )
            time.sleep(60)
        load(args.config, args.sha256)
        command = [
            legacy.PYTHON,
            "-u",
            str(Path(__file__).resolve()),
            "--config",
            str(args.config),
            "--sha256",
            args.sha256,
            "--mode",
            "gpu",
            "--preflight-sha256",
            core.digest(LOG / "preflight.json"),
        ]
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": GPU,
            "PYTHONPATH": str(ROOT),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        with (LOG / "gpu.log").open("x") as stream:
            child = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock.fileno(),),
            )
        _atomic_json(state, {"phase": "RUNNING", "pid": child.pid, "command": command})
        code = child.wait()
        if code != 0:
            _atomic_json(state, {"phase": "FAILED_NO_AUTOMATIC_RETRY", "returncode": code})
            raise RuntimeError("Child failed; no retry")
        completion = json.loads((OUT / "completion.json").read_text())
        core.require_fields(
            completion,
            {
                "status": "COMPLETED",
                "sample_count": core.TOTAL,
                "identity": identity(config, source, args.sha256),
            },
            "Terminal Test",
        )
        _atomic_json(state, {"phase": "COMPLETED", "updated_at": recovery.utc_now()})


if __name__ == "__main__":
    main()
