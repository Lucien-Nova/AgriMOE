"""Bound GPU3 resource recovery: exact Qwen prefix, then unchanged LLaVA Test."""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import subprocess
import time
from pathlib import Path

from scripts import run_external_shared_test as legacy
from scripts.external_shared_capacity import capacity_readiness

core, recovery = legacy.core, legacy.recovery
ROOT = core.ROOT
SOURCE_SHA = "c225782315b483bd5a68b2e5eee7a5374553442cd68fcc6e4e26b9207a052fc2"
SOURCE = {"path": str(legacy.REGISTRATION), "sha256": SOURCE_SHA}
REGISTRATION = ROOT / "configs/formal_comparisons/stage2/external_gpu3_remaining_test_v1.json"
EVIDENCE = ROOT / "outputs/external_gpu3_remaining_test_20260908_v1"
LOGDIR = ROOT / "logs/external_gpu3_remaining_test_20260908_v1"
OUTPUT = ROOT / "outputs/external_track_b_gpu3_remaining_20260908_v1"
SEED = 20260912
GPU_UUID = recovery.LANES[SEED][1]
FIXED = {
    "status": "GPU3_CAPACITY_ONLY_CONTINUATION_REGISTERED",
    "seed": SEED,
    "gpu_index": 3,
    "gpu_uuid": GPU_UUID,
    "test_allowed": True,
    "holdout_allowed": False,
    "parameter_updates": 0,
    "sample_count": core.TOTAL,
    "prefix_count": 187875,
    "qwen_new_prediction_requests": 868,
    "llava_new_prediction_requests": core.TOTAL,
    "batch_size": 1,
    "cuda_memory_fraction": 0.45,
    "launch_min_free_mib": 26000,
    "runtime_min_free_mib": 6144,
    "resource_check_every_predictions": 1,
    "resource_poll_seconds": 60,
    "foreign_uid_policy": "observe_without_signals",
    "same_uid_policy": "registered_current_inference_pid_only",
    "automatic_retry": False,
    "test_based_selection": False,
    "model_processes_stopped": [],
    "weights_inputs_prompt_decoding_scorer_changed": False,
    "family_order": ["qwen", "llava"],
}
IMPLEMENTATION = (
    Path(__file__).resolve(),
    ROOT / "scripts/external_shared_capacity.py",
    ROOT / "tests/test_external_gpu3_remaining_test.py",
)


def require_old_processes_exited(live_audit: dict) -> None:
    lane = live_audit["lanes"][str(SEED)]
    for key in ("coordinator", "child"):
        expected = lane[key]
        actual = legacy.process_record(expected["pid"])
        if actual is None:
            continue
        if actual["start_ticks"] != expected["start_ticks"]:
            raise RuntimeError("Previous PID was reused; do not guess ownership")
        if actual["state"] != "Z":
            raise RuntimeError("Previous coordinator/model still live; never duplicate or stop it")


def load_registration(path: Path, sha: str):
    if path.resolve() != REGISTRATION:
        raise ValueError("Wrong GPU3 continuation registration")
    config = core.read_bound({"path": str(path), "sha256": sha})
    if set(config) != set(FIXED) | {
        "source_shared",
        "implementation",
        "prefix",
        "prefix_bytes",
        "prefix_identity",
        "source_failure",
        "source_live_audit",
        "protocol",
    }:
        raise ValueError("Unknown or missing continuation scope")
    core.require_fields(config, {**FIXED, "source_shared": SOURCE}, "Fixed resource-only recovery")
    entries = config["implementation"]
    if (
        type(entries) is not list
        or len(entries) != len(IMPLEMENTATION)
        or {e["path"] for e in entries} != {str(p) for p in IMPLEMENTATION}
    ):
        raise ValueError("Exact new implementation binding required")
    for entry in entries:
        core.checked(entry)
    core.checked(config["protocol"])
    parent, c, source, audit = legacy.load_registration(legacy.REGISTRATION, SOURCE_SHA)
    old = legacy.OUTPUT_ROOT / "qwen" / f"seed_{SEED}"
    if (
        core.checked(config["prefix"]).resolve() != old / "predictions.jsonl"
        or core.checked(config["prefix_identity"]).resolve() != old / "execution_identity.json"
        or type(config["prefix_bytes"]) is not int
        or (old / "predictions.jsonl").stat().st_size != config["prefix_bytes"]
    ):
        raise ValueError("Only the complete saved failed-run prefix may be reused")
    if core.read_bound(config["prefix_identity"]) != legacy.identity_for(
        parent, source, SEED, "qwen", SOURCE_SHA
    ):
        raise ValueError("The source predictions used a different model/runtime")
    inherited = parent["lanes"][str(SEED)]
    recovery.verify_prefix_bytes(
        core.checked(config["prefix"]), inherited["prefix_bytes"], inherited["prefix"]["sha256"]
    )
    if core.checked(config["source_failure"]) != legacy.EVIDENCE / f"failed_qwen_{SEED}.json":
        raise ValueError("Bind the actual resource failure")
    failure = core.read_bound(config["source_failure"])
    core.require_fields(
        failure,
        {
            "status": "FAILED_NO_AUTOMATIC_RETRY",
            "config_sha256": SOURCE_SHA,
            "job": f"qwen_{SEED}",
            "error_type": "RuntimeError",
            "parameter_updates": 0,
        },
        "Prior failure identity",
    )
    if not failure["error"].startswith("Shared GPU guard rejected this experiment:"):
        raise ValueError("Only a resource failure may use this continuation")
    if core.checked(config["source_live_audit"]) != legacy.EVIDENCE / "live_launch_audit.json":
        raise ValueError("Bind the saved prior process identities")
    require_old_processes_exited(core.read_bound(config["source_live_audit"]))
    old_llava = legacy.OUTPUT_ROOT / "llava" / f"seed_{SEED}"
    if old_llava.exists():
        raise ValueError("Unexpected previous LLaVA output; separate prefix audit required")
    for directory in (EVIDENCE, LOGDIR, OUTPUT):
        if directory.resolve() != directory:
            raise ValueError("Do not redirect new outputs via symlinks")
    return config, source, audit


def resource(config: dict, *, starting: bool, required: bool = True) -> dict:
    # A disappearing foreign process is re-observed once, not treated as a model retry.
    for attempt in range(2):
        snapshot = recovery.gpu_snapshot(GPU_UUID)
        processes = []
        try:
            for pid in snapshot["pids"]:
                processes.append({"pid": pid, "uid": Path(f"/proc/{pid}").stat().st_uid})
        except FileNotFoundError:
            if attempt == 0:
                continue
            raise RuntimeError("Cannot establish current GPU process ownership") from None
        break
    result = capacity_readiness(
        {**snapshot, "processes": processes},
        GPU_UUID,
        own_pid=os.getpid(),
        own_uid=os.getuid(),
        starting=starting,
        minimum_free_mib=config["launch_min_free_mib" if starting else "runtime_min_free_mib"],
    )
    if required and not result["ready"]:
        raise RuntimeError(f"GPU3 capacity/own-task guard refused continuation: {result}")
    return result


def identity(config, source, family, sha):
    job = f"{family}_{SEED}"
    return {
        "continuation_config_sha256": sha,
        "source_shared_config_sha256": SOURCE_SHA,
        "job": job,
        "training_summary_sha256": source["jobs"][job]["training_summary"]["sha256"],
        "inherited_prefix": config["prefix"] if family == "qwen" else None,
    }


def adapter_for(family, summary, model_config):
    model, checkpoint = model_config["model"], Path(summary["checkpoint"]["path"])
    if family == "qwen":
        from agrimoe.models.formal_vlm.qwen import Qwen25VLFormalAdapter

        adapter = Qwen25VLFormalAdapter(
            ROOT / model["path"],
            adapter_path=checkpoint,
            min_pixels=model["min_pixels"],
            max_pixels=model["max_pixels"],
        )
        adapter.processor = core.ChannelsLastProcessor(adapter.processor)
        return adapter
    if family != "llava":
        raise ValueError("Unknown family")
    from agrimoe.models.formal_vlm.llava import Llava15FormalAdapter

    return Llava15FormalAdapter(
        ROOT / model["path"],
        source_root=ROOT / model["source_root"],
        vision_tower_path=ROOT / model["vision_tower_path"],
        adapter_path=checkpoint,
    )


def verify_completed(config, source, family, sha):
    out = OUTPUT / family / f"seed_{SEED}"
    expected = identity(config, source, family, sha)
    if json.loads((out / "execution_identity.json").read_text()) != expected:
        raise ValueError("Completed execution identity differs")
    report = json.loads((out / "formal_test_summary.json").read_text())
    core.require_fields(
        report,
        {
            "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
            "identity": expected,
            "model_id": source["jobs"][f"{family}_{SEED}"]["model_id"],
            "seed": SEED,
            "sample_count": core.TOTAL,
            "predictions_sha256": core.digest(out / "predictions.jsonl"),
        },
        "Complete full Test",
    )
    core.require_fields(
        report["policy_audit"],
        {
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "test_based_selection": False,
            "holdout_used": False,
        },
        "Original inference-only policy",
    )
    core.require_fields(
        json.loads((out / "completion.json").read_text()),
        {
            "status": "COMPLETED",
            "identity": expected,
            "sample_count": core.TOTAL,
            "formal_summary_sha256": core.digest(out / "formal_test_summary.json"),
            "predictions_sha256": report["predictions_sha256"],
            "parameter_updates": 0,
        },
        "Whole job exit",
    )


def gpu_job(args, config, source, audit):
    import torch

    from agrimoe.evaluation.formal_runner import _append_jsonl, _atomic_json
    from agrimoe.evaluation.formal_vlm import score_prediction_rows

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID or torch.cuda.device_count() != 1:
        raise PermissionError("Only the registered physical GPU3 may be visible")
    preflight = core.read_bound(
        {"path": str(EVIDENCE / "preflight.json"), "sha256": args.preflight_sha256}
    )
    core.require_fields(
        preflight,
        {
            "status": "GPU3_REMAINING_CPU_PREFLIGHT_PASS",
            "config_sha256": args.sha256,
            "sample_count": core.TOTAL,
            "model_forwards": 0,
            "prefix_count": config["prefix_count"],
            "parameter_updates": 0,
        },
        "Real CPU pass",
    )
    summary, model_config = legacy.verify_training(source, f"{args.family}_{SEED}")
    samples = recovery.load_samples(source, audit)
    out = OUTPUT / args.family / f"seed_{SEED}"
    out.mkdir(parents=True, exist_ok=False)
    execution_identity = identity(config, source, args.family, args.sha256)
    raw = out / "predictions.jsonl"
    with (out / "execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _atomic_json(out / "execution_identity.json", execution_identity)
        rows = []
        if args.family == "qwen":
            recovery.inherit_prefix(
                core.checked(config["prefix"]),
                raw,
                config["prefix_bytes"],
                config["prefix"]["sha256"],
            )
            rows = recovery.read_rows(raw, samples, config["prefix_count"])
            if len(rows) != config["prefix_count"]:
                raise ValueError("Copied prefix row accounting differs")
        inherited = len(rows)
        _atomic_json(out / "resource_launch.json", resource(config, starting=True))
        torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], device=0)
        adapter = adapter_for(args.family, summary, model_config)
        for position in range(inherited, core.TOTAL):
            observed = resource(config, starting=False)
            row = legacy.generate_row(adapter, samples[position], args.family, out)
            _append_jsonl(raw, row)
            rows.append(row)
            if len(rows) % 25 == 0 or len(rows) == core.TOTAL:
                _atomic_json(
                    out / "status.json",
                    {
                        "status": "RUNNING",
                        "identity": execution_identity,
                        "completed_predictions": len(rows),
                        "total_predictions": core.TOTAL,
                        "inherited_predictions": inherited,
                        "resource": observed,
                        "parameter_updates": 0,
                        "updated_at": recovery.utc_now(),
                    },
                )
                print(
                    f"{recovery.utc_now()} {args.family}_{SEED} evaluated={len(rows)}/{core.TOTAL}",
                    flush=True,
                )
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
        if len(rows) != core.TOTAL:
            raise ValueError("Never score a partial Test cohort")
        prediction_sha = core.digest(raw)
        if args.family == "qwen":
            recovery.verify_prefix_bytes(raw, config["prefix_bytes"], config["prefix"]["sha256"])
        scoring_rows = legacy.for_scoring_rows(rows)
        aggregation = legacy.identity_audit(rows, scoring_rows, core.TOTAL)
        metrics = legacy.score_complete(scoring_rows, score_prediction_rows)
        load_registration(args.config, args.sha256)
        if core.digest(raw) != prediction_sha:
            raise ValueError("Scoring changed prediction bytes")
        legacy.seal_summary(
            out,
            {
                "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
                "identity": execution_identity,
                "model_id": source["jobs"][f"{args.family}_{SEED}"]["model_id"],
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
                    "registration_sha256": args.sha256,
                    "inherited_predictions": inherited,
                    "new_prediction_requests": core.TOTAL - inherited,
                    "weights_inputs_prompt_decoding_scorer_changed": False,
                },
            },
        )
        _atomic_json(
            out / "completion.json",
            {
                "status": "COMPLETED",
                "identity": execution_identity,
                "sample_count": core.TOTAL,
                "predictions_sha256": prediction_sha,
                "formal_summary_sha256": core.digest(out / "formal_test_summary.json"),
                "parameter_updates": 0,
            },
        )
        print(f"COMPLETED {args.family}_{SEED}; Test metrics sealed, not printed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("cpu", "gpu", "lane"), required=True)
    parser.add_argument("--family", choices=("qwen", "llava"))
    parser.add_argument("--preflight-sha256")
    args = parser.parse_args()
    if args.mode != "gpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("Preflight and lane coordinator must hide GPUs")
    config, source, audit = load_registration(args.config, args.sha256)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    from agrimoe.evaluation.formal_runner import _atomic_json

    if args.mode == "cpu":
        path = EVIDENCE / "preflight.json"
        if path.exists():
            raise FileExistsError("Never replace a preflight")
        for family in config["family_order"]:
            legacy.verify_training(source, f"{family}_{SEED}")
        samples = recovery.load_samples(source, audit)
        rows = recovery.read_rows(core.checked(config["prefix"]), samples, config["prefix_count"])
        if len(rows) != config["prefix_count"]:
            raise ValueError("Complete source-ordered current prefix required")
        load_registration(args.config, args.sha256)
        _atomic_json(
            path,
            {
                "status": "GPU3_REMAINING_CPU_PREFLIGHT_PASS",
                "config_sha256": args.sha256,
                "sample_count": core.TOTAL,
                "prefix_count": len(rows),
                "model_forwards": 0,
                "parameter_updates": 0,
            },
        )
        print(f"CPU PASS: {len(rows)} source-verified rows; no Test scores consulted", flush=True)
        return
    if args.mode == "gpu":
        if args.family is None or not args.preflight_sha256:
            raise ValueError("GPU needs family and exact CPU preflight hash")
        try:
            gpu_job(args, config, source, audit)
        except Exception as error:
            _atomic_json(
                EVIDENCE / f"failed_{args.family}.json",
                {
                    "status": "FAILED_NO_AUTOMATIC_RETRY",
                    "config_sha256": args.sha256,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "parameter_updates": 0,
                },
            )
            raise
        return
    with (EVIDENCE / "lane.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = EVIDENCE / "lane_state.json"
        if state.exists():
            raise FileExistsError("No automatic coordinator retry")
        try:
            preflight_sha = core.digest(EVIDENCE / "preflight.json")
            for family in config["family_order"]:
                load_registration(args.config, args.sha256)
                while True:
                    ready = resource(config, starting=True, required=False)
                    if ready["ready"]:
                        break
                    _atomic_json(
                        state,
                        {
                            "phase": "WAITING_FOR_CAPACITY",
                            "resource": ready,
                            "family": family,
                            "config_sha256": args.sha256,
                        },
                    )
                    time.sleep(config["resource_poll_seconds"])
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
                    "--family",
                    family,
                    "--preflight-sha256",
                    preflight_sha,
                ]
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": GPU_UUID,
                    "PYTHONPATH": str(ROOT),
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "TOKENIZERS_PARALLELISM": "false",
                }
                with (LOGDIR / f"{family}.log").open("x") as stream:
                    child = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        pass_fds=(guard.fileno(),),
                    )
                value = {
                    "phase": "RUNNING",
                    "family": family,
                    "pid": child.pid,
                    "command": command,
                    "config_sha256": args.sha256,
                    "updated_at": recovery.utc_now(),
                }
                _atomic_json(state, value)
                _atomic_json(LOGDIR / f"{family}_launch.json", value)
                if child.wait() != 0:
                    raise RuntimeError("Child failed; do not restart or launch the next family")
                verify_completed(config, source, family, args.sha256)
            _atomic_json(state, {"phase": "COMPLETED", "config_sha256": args.sha256})
        except Exception as error:
            _atomic_json(
                state,
                {
                    "phase": "FAILED_NO_AUTOMATIC_RETRY",
                    "config_sha256": args.sha256,
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
            )
            raise


if __name__ == "__main__":
    main()
