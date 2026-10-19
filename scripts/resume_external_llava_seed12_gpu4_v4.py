"""GPU4 v4: resume LLaVA seed 20260912 from a bound 111137-row Test prefix."""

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

from scripts import run_external_gpu3_remaining_test as previous
from scripts import run_external_shared_test as legacy
from scripts.external_shared_capacity import capacity_readiness

core, recovery = legacy.core, legacy.recovery
ROOT = core.ROOT
SEED = 20260912
JOB = f"llava_{SEED}"
GPU = "GPU-a680361b-b871-e0f3-0e03-2e317749d1b6"
SOURCE_SHA = "c225782315b483bd5a68b2e5eee7a5374553442cd68fcc6e4e26b9207a052fc2"
REGISTRATION = ROOT / "configs/formal_comparisons/stage2/external_llava_seed12_resume_gpu4_v4.json"
OUT = ROOT / "outputs/external_llava_seed12_resume_gpu4_20260914_v4"
LOG = ROOT / "logs/external_llava_seed12_resume_gpu4_20260914_v4"
FIXED = {
    "status": "EXPLICIT_RESOURCE_ONLY_TEST_RESUME",
    "job": JOB,
    "seed": SEED,
    "gpu_uuid": GPU,
    "sample_count": 188743,
    "prefix_count": 111137,
    "new_prediction_requests": 77606,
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
IMPLEMENTATION = (Path(__file__).resolve(), ROOT / "tests/test_external_llava_resume_gpu4_seed12_v4.py")


def running(record):
    actual = legacy.process_record(record["pid"])
    return (
        actual is not None
        and actual["start_ticks"] == record["start_ticks"]
        and actual["state"] not in ("Z", "X")
    )


def load(path, sha):
    if path.resolve() != REGISTRATION:
        raise ValueError("Wrong explicit continuation registration")
    config = core.read_bound({"path": str(path), "sha256": sha})
    core.require_fields(config, FIXED, "Unchanged Test scope")
    superseded = config["supersedes_failed_preflight"]
    core.require_fields(
        superseded,
        {
            "scientific_change": False,
            "fix": "remove_inapplicable_prior_qwen_prefix_nesting_check",
        },
        "v2 preflight repair",
    )
    core.checked(superseded["config"])
    core.checked(superseded["failure"])
    if {e["path"] for e in config["implementation"]} != {str(p) for p in IMPLEMENTATION}:
        raise ValueError("Bind complete new implementation")
    for entry in config["implementation"]:
        core.checked(entry)
    core.checked(config["adapter_builder"])
    prior_sha = "e478ccded12894a399d86d08ee2dd3db8c44abc628e596bb20083dfc9e5dc600"
    prior = core.read_bound({"path": str(previous.REGISTRATION), "sha256": prior_sha})
    _, _, source, audit = legacy.load_registration(legacy.REGISTRATION, SOURCE_SHA)
    core.checked(config["capacity_implementation"])
    old = previous.OUTPUT / "llava" / f"seed_{SEED}"
    if core.checked(config["prefix"]) != old / "predictions.jsonl":
        raise ValueError("Wrong latest failed-run prefix")
    if core.read_bound(config["prefix_identity"]) != previous.identity(prior, source, "llava", prior_sha):
        raise ValueError("Inherited weights/runtime differ")
    if core.checked(config["prefix"]).stat().st_size != config["prefix_bytes"]:
        raise ValueError("Source prefix byte count changed")
    failure = core.read_bound(config["failure"])
    core.require_fields(
        failure,
        {"status": "FAILED_NO_AUTOMATIC_RETRY", "config_sha256": prior_sha, "parameter_updates": 0},
        "Previous GPU4 resource failure",
    )
    if not failure["error"].startswith("GPU3 capacity/own-task guard refused continuation:"):
        raise ValueError("Only a resource failure can resume")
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


def resource(config, *, starting, required=True):
    # A new foreign PID is not an allocation failure; same-UID unknown tasks still block.
    for attempt in range(2):
        snapshot = recovery.gpu_snapshot(GPU)
        try:
            records = [
                {"pid": pid, "uid": Path(f"/proc/{pid}").stat().st_uid} for pid in snapshot["pids"]
            ]
        except FileNotFoundError:
            if attempt == 0:
                continue
            raise RuntimeError("Cannot establish GPU process ownership") from None
        break
    ready = capacity_readiness(
        {**snapshot, "processes": records},
        GPU,
        own_pid=os.getpid(),
        own_uid=os.getuid(),
        starting=starting,
        minimum_free_mib=config["launch_min_free_mib" if starting else "runtime_min_free_mib"],
    )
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
            "prefix_count": 111137,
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
                    "inherited_predictions": 111137,
                    "new_prediction_requests": 77606,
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
                "status": "GPU3_REMAINING_CPU_PREFLIGHT_PASS",
                "config_sha256": "e478ccded12894a399d86d08ee2dd3db8c44abc628e596bb20083dfc9e5dc600",
                "sample_count": core.TOTAL,
                "model_forwards": 0,
                "parameter_updates": 0,
            },
            "Original full image audit preflight",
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
        print("CPU PASS; reused bound GPU3 source-order preflight; no Test scores consulted", flush=True)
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
