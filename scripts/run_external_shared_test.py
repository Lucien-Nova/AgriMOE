"""Resource-only GPU3/4 Test continuation; unchanged inputs, weights and scoring formula."""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from scripts import external_qwen_channel_recovery as core
from scripts import run_external_qwen_channel_recovery as recovery
from scripts import run_external_track_b_test as original
from scripts.external_compound_identity import for_scoring_rows
from scripts.external_shared_gpu import process_is_exact, validate_process
from scripts.finalize_external_qwen_compound_cpu import identity_audit, score_complete, seal_summary

REGISTRATION = core.ROOT / "configs/formal_comparisons/stage2/external_shared_test_gpu34_v1.json"
RECOVERY = (
    core.ROOT / "configs/formal_comparisons/stage2/external_qwen_channels_last_recovery_v1.json"
)
RECOVERY_SHA = "893469feb7b046fd6cbf224057a79c392f53eeabb3e317d5415480ca2b22e379"
EVIDENCE = core.ROOT / "outputs/external_shared_test_20260908_v1"
LOGDIR = core.ROOT / "logs/external_shared_test_20260908_v1"
OUTPUT_ROOT = core.ROOT / "outputs/external_track_b_shared_test_20260908_v1"
PYTHON = "/home/remote/anaconda3/envs/GFM/bin/python"
SEEDS = (20260912, 20260913)
FIXED = {
    "status": "EXTERNAL_SHARED_TEST_REGISTERED",
    "test_allowed": True,
    "holdout_allowed": False,
    "parameter_updates": 0,
    "sample_count": core.TOTAL,
    "batch_size": 1,
    "cuda_memory_fraction": 0.45,
    "launch_min_free_mib": 26000,
    "runtime_min_free_mib": 6144,
    "resource_check_every_predictions": 25,
    "automatic_retry": False,
    "test_based_selection": False,
    "scoring_identity": ["dataset", "split", "question_id"],
    "scorer_change": "none; collision-free sample_id only in scoring copies",
    "input_change_from_recovery": "none",
    "weight_change": "none",
    "decode_change": "none",
    "family_order": ["qwen", "llava"],
    "stops_model_or_other_project_processes": False,
    "lane_resource_wait_seconds": 60,
    "handoff_python": "/usr/bin/python3",
}


def process_record(pid: int) -> dict | None:
    try:
        tail = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")
    except FileNotFoundError:
        return None
    return {"pid": pid, "start_ticks": tail[19], "argv": argv, "state": tail[0]}


def gpu_guard(config: dict, seed: int, *, starting: bool, require_ready: bool = True) -> dict:
    from scripts.external_shared_gpu import resource_readiness

    lane = config["lanes"][str(seed)]
    snapshot = recovery.gpu_snapshot(lane["gpu_uuid"])
    processes = []
    for pid in snapshot["pids"]:
        record = process_record(pid)
        if record is None:
            raise RuntimeError("GPU ownership changed during inspection; do not guess")
        processes.append({k: record[k] for k in ("pid", "start_ticks", "argv")})
    result = resource_readiness(
        {
            "gpu_uuid": snapshot["gpu_uuid"],
            "free_mib": snapshot["free_mib"],
            "processes": processes,
        },
        lane["gpu_uuid"],
        lane["cotenants"],
        own_pid=os.getpid(),
        starting=starting,
        minimum_free_mib=config["launch_min_free_mib" if starting else "runtime_min_free_mib"],
    )
    if require_ready and not result["ready"]:
        raise RuntimeError(f"Shared GPU guard rejected this experiment: {result}")
    return result


def validate_lane_resources(lane: dict, seed: int) -> None:
    gpu, uuid = recovery.LANES[seed]
    core.require_fields(lane, {"gpu_index": gpu, "gpu_uuid": uuid}, "Seed-to-GPU mapping")
    allowed = lane["cotenants"]
    if type(allowed) is not list or not allowed:
        raise ValueError("Register the exact observed co-tenants")
    for record in allowed:
        validate_process(record)
    if len({record["pid"] for record in allowed}) != len(allowed):
        raise ValueError("Duplicate co-tenant")
    old = lane["old_waiter"]
    validate_process(old)
    expected_argv = [
        PYTHON,
        "-u",
        "scripts/run_external_qwen_channel_recovery_lane.py",
        "--lock",
        str(RECOVERY),
        "--sha256",
        RECOVERY_SHA,
        "--seed",
        str(seed),
    ]
    if old["argv"] != expected_argv or old["pid"] in {r["pid"] for r in allowed}:
        raise ValueError("Only the registered idle old CPU coordinator can be replaced")


def load_registration(path: Path, digest: str) -> tuple[dict, dict, dict, dict]:
    if path.resolve() != REGISTRATION:
        raise ValueError("Wrong resource-only registration")
    config = core.read_bound({"path": str(path), "sha256": digest})
    core.require_fields(config, FIXED, "Shared Test invariants")
    if (
        core.checked(config["source_recovery"]).resolve() != RECOVERY
        or config["source_recovery"]["sha256"] != RECOVERY_SHA
    ):
        raise ValueError("Wrong unchanged input recovery source")
    required = {
        Path(__file__).resolve(),
        core.ROOT / "scripts/external_shared_gpu.py",
        core.ROOT / "tests/test_external_shared_gpu.py",
        core.ROOT / "tests/test_external_shared_test.py",
        core.ROOT / "scripts/external_compound_identity.py",
        core.ROOT / "scripts/finalize_external_qwen_compound_cpu.py",
    }
    actual = [core.checked(entry).resolve() for entry in config["implementation"]]
    if len(actual) != len(set(actual)) or not required <= set(actual):
        raise ValueError("All new code and reused scoring helper must be frozen")
    if set(config["lanes"]) != {str(s) for s in SEEDS}:
        raise ValueError("Only the two existing GPU3/4 seed lanes may change resources")
    c, source, audit = recovery.load_recovery(RECOVERY, RECOVERY_SHA)
    recovery.verify_preflight(c, source, RECOVERY_SHA)
    for seed in SEEDS:
        lane = config["lanes"][str(seed)]
        validate_lane_resources(lane, seed)
        job = f"qwen_{seed}"
        old = core.local_output(c["jobs"][job]["output"])
        if (
            core.checked(lane["prefix"]).resolve() != old / "predictions.jsonl"
            or core.checked(lane["prefix_identity"]).resolve() != old / "execution_identity.json"
            or core.read_bound(lane["prefix_identity"])
            != recovery.identity_for(c, source, job, RECOVERY_SHA)
        ):
            raise ValueError("Only the exact completed-row r3 prefix may be inherited")
        if (
            type(lane["prefix_bytes"]) is not int
            or core.checked(lane["prefix"]).stat().st_size != lane["prefix_bytes"]
            or type(lane["prefix_count"]) is not int
            or not core.PREFIX_COUNT <= lane["prefix_count"] <= core.TOTAL
        ):
            raise ValueError("Prefix accounting differs")
        recovery.verify_prefix_bytes(
            core.checked(lane["prefix"]), c["prefix_bytes"][job], c["prefixes"][job]["sha256"]
        )
        # The original LLaVA seed has never started; do not overwrite or skip a hidden prefix.
        llava_old = core.ROOT / source["jobs"][f"llava_{seed}"]["output"]
        if (llava_old / "predictions.jsonl").exists() or (
            llava_old / "formal_test_summary.json"
        ).exists():
            raise ValueError("Existing LLaVA predictions require a separately bound reuse audit")
    return config, c, source, audit


def validate_idle_status(status: dict, lane: dict, seed: int, children: list[int]) -> None:
    core.require_fields(
        status,
        {
            "lock_sha256": RECOVERY_SHA,
            "seed": seed,
            "gpu_index": lane["gpu_index"],
            "gpu_uuid": lane["gpu_uuid"],
            "lane_pid": lane["old_waiter"]["pid"],
            "phase": "WAITING_FOR_FREE_GPU",
        },
        "Only a waiting, inference-free original coordinator may be replaced",
    )
    if children:
        raise RuntimeError("Old coordinator has children; do not stop any process")


def replace_idle_waiter(config: dict, seed: int, digest: str) -> None:
    """Pause only our exact CPU waiter to close the check-versus-launch race."""
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("Handoff requires the registered system Python with pidfd support")
    lane = config["lanes"][str(seed)]
    old = lane["old_waiter"]
    evidence = EVIDENCE / f"handoff_{seed}.json"
    if evidence.exists():
        raise FileExistsError("Never repeat a coordinator handoff")
    preflight = json.loads((EVIDENCE / f"preflight_{seed}.json").read_text())
    core.require_fields(
        preflight,
        {
            "status": "SHARED_TEST_CPU_PREFLIGHT_PASS",
            "config_sha256": digest,
            "seed": seed,
            "sample_count": core.TOTAL,
            "model_forwards": 0,
            "parameter_updates": 0,
        },
        "Handoff requires a CPU pass",
    )
    pid = old["pid"]
    if Path(f"/proc/{pid}").stat().st_uid != os.getuid():
        raise PermissionError("Never signal a different user's process")
    fd = os.pidfd_open(pid)
    paused = False
    try:
        if not process_is_exact(process_record(pid), old):
            raise RuntimeError("Old coordinator identity changed")
        signal.pidfd_send_signal(fd, signal.SIGSTOP)
        paused = True
        for _ in range(100):
            current = process_record(pid)
            if current is None or current["state"] in ("T", "t", "Z"):
                break
            time.sleep(0.02)
        if not process_is_exact(current, old) or current["state"] not in ("T", "t"):
            raise RuntimeError("Could not safely pause the exact old coordinator")
        children = sorted(
            {
                int(child)
                for task in Path(f"/proc/{pid}/task").iterdir()
                for child in (task / "children").read_text().split()
            }
        )
        status_path = (
            core.ROOT
            / "outputs/external_qwen_channel_recovery_20260908_v1"
            / f"lane_gpu{lane['gpu_index']}_status.json"
        )
        state = json.loads(status_path.read_text())
        validate_idle_status(state, lane, seed, children)
        # All source hashes must still agree while this waiter cannot launch a model.
        load_registration(REGISTRATION, digest)
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        signal.pidfd_send_signal(fd, signal.SIGCONT)
        paused = False
        for _ in range(100):
            current = process_record(pid)
            if current is None or current["state"] == "Z":
                break
            time.sleep(0.02)
        if current is not None and current["state"] != "Z":
            raise RuntimeError("Old coordinator has not exited; do not start replacement")
        value = {
            "status": "IDLE_OWN_LANE_REPLACED_NO_MODEL_STOPPED",
            "config_sha256": digest,
            "old_waiter": old,
            "previous_status": state,
            "inference_children_at_handoff": children,
            "model_processes_stopped": [],
            "updated_at": recovery.utc_now(),
        }
        temporary = evidence.with_suffix(".json.tmp")
        with temporary.open("x") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, evidence)
        temporary.unlink()
        print(
            f"Replaced idle CPU waiter for seed {seed}; no model/other project stopped", flush=True
        )
    finally:
        if paused:
            try:
                signal.pidfd_send_signal(fd, signal.SIGCONT)
            except ProcessLookupError:
                pass
        os.close(fd)


def verify_training(source: dict, job: str) -> tuple[dict, dict]:
    if job.startswith("qwen_"):
        return recovery.verify_training(source, job)
    from scripts import run_track_b_llava_unified as base
    from scripts.run_track_b_external_formal_train import (
        load_training_lock,
        validate_completion_summary,
    )

    frozen = source["jobs"][job]
    summary = core.read_bound(frozen["training_summary"])
    for name, identity in summary["checkpoint"]["files"].items():
        core.checked({"path": str(Path(summary["checkpoint"]["path"]) / name), **identity})
    path = core.checked(source["training_lock"])
    training, digest = load_training_lock(path, source["training_lock"]["sha256"])
    validate_completion_summary(
        lock=training,
        lock_sha=digest,
        lock_path=path,
        recipe=training["recipes"][frozen["model_id"]],
        model_id=frozen["model_id"],
        seed=frozen["seed"],
        output_dir=Path(summary["trainer_state"]["path"]).parent,
    )
    config = core.read_bound(summary["base_config"])
    base.verify_implementation(config)
    base.verify_model_identity(config)
    return summary, config


def identity_for(config: dict, source: dict, seed: int, family: str, digest: str) -> dict:
    job = f"{family}_{seed}"
    return {
        "resource_registration_sha256": digest,
        "source_lock_sha256": core.SOURCE_SHA,
        "source_recovery_sha256": RECOVERY_SHA,
        "job": job,
        "training_summary_sha256": source["jobs"][job]["training_summary"]["sha256"],
        "inherited_prefix": config["lanes"][str(seed)]["prefix"] if family == "qwen" else None,
    }


def generate_row(adapter, sample, family: str, output: Path) -> dict:
    if family == "qwen":
        return recovery.generate_row(adapter, sample)
    if family != "llava":
        raise ValueError("Unregistered model family")
    from agrimoe.evaluation.formal_runner import _prediction_row, inference_view

    prompt = recovery.make_prompt(sample)
    view = inference_view(sample)
    grid_sha = None
    if not adapter.native_multi_image:
        view, grid_sha = original.grid_view(view, output / "grids")
    prediction = adapter.generate(view, prompt)
    row = _prediction_row(sample, prediction, model_id="llava_v1_5_7b")
    row["grid_sha256"] = grid_sha
    return row


def gpu_job(args, config, c, source, audit):
    import torch

    from agrimoe.evaluation.formal_runner import _append_jsonl, _atomic_json
    from agrimoe.evaluation.formal_vlm import score_prediction_rows

    seed, family = args.seed, args.family
    lane = config["lanes"][str(seed)]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != lane["gpu_uuid"] or torch.cuda.device_count() != 1:
        raise PermissionError("Only the registered seed GPU may be visible")
    preflight = core.read_bound(
        {"path": str(EVIDENCE / f"preflight_{seed}.json"), "sha256": args.preflight_sha256}
    )
    core.require_fields(
        preflight,
        {
            "status": "SHARED_TEST_CPU_PREFLIGHT_PASS",
            "config_sha256": args.sha256,
            "seed": seed,
            "sample_count": core.TOTAL,
            "model_forwards": 0,
        },
        "CPU pass",
    )
    job = f"{family}_{seed}"
    summary, model_config = verify_training(source, job)
    samples = recovery.load_samples(source, audit)
    identity = identity_for(config, source, seed, family, args.sha256)
    output = OUTPUT_ROOT / family / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=False)
    with (output / "execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _atomic_json(output / "execution_identity.json", identity)
        raw = output / "predictions.jsonl"
        if family == "qwen":
            recovery.inherit_prefix(
                core.checked(lane["prefix"]), raw, lane["prefix_bytes"], lane["prefix"]["sha256"]
            )
            rows = recovery.read_rows(raw, samples, lane["prefix_count"])
            if len(rows) != lane["prefix_count"]:
                raise ValueError("Copied full prefix row count differs")
        else:
            rows = []
        inherited = len(rows)
        _atomic_json(output / "resource_launch.json", gpu_guard(config, seed, starting=True))
        torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], device=0)
        model = model_config["model"]
        checkpoint = Path(summary["checkpoint"]["path"])
        if family == "qwen":
            from agrimoe.models.formal_vlm.qwen import Qwen25VLFormalAdapter

            adapter = Qwen25VLFormalAdapter(
                core.ROOT / model["path"],
                adapter_path=checkpoint,
                min_pixels=model["min_pixels"],
                max_pixels=model["max_pixels"],
            )
            adapter.processor = core.ChannelsLastProcessor(adapter.processor)
        else:
            from agrimoe.models.formal_vlm.llava import Llava15FormalAdapter

            adapter = Llava15FormalAdapter(
                core.ROOT / model["path"],
                source_root=core.ROOT / model["source_root"],
                vision_tower_path=core.ROOT / model["vision_tower_path"],
                adapter_path=checkpoint,
            )
        gpu_guard(config, seed, starting=False)
        for position in range(inherited, len(samples)):
            if (position - inherited) % config["resource_check_every_predictions"] == 0:
                gpu_guard(config, seed, starting=False)
            row = generate_row(adapter, samples[position], family, output)
            _append_jsonl(raw, row)
            rows.append(row)
            if len(rows) % 25 == 0 or len(rows) == core.TOTAL:
                _atomic_json(
                    output / "status.json",
                    {
                        "status": "RUNNING",
                        "identity": identity,
                        "completed_predictions": len(rows),
                        "total_predictions": core.TOTAL,
                        "inherited_predictions": inherited,
                        "parameter_updates": 0,
                        "updated_at": recovery.utc_now(),
                    },
                )
                print(f"{recovery.utc_now()} {job} evaluated={len(rows)}/{core.TOTAL}", flush=True)
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
        if len(rows) != core.TOTAL:
            raise ValueError("Only a complete Test cohort may be scored")
        prediction_sha = core.digest(raw)
        if family == "qwen":
            recovery.verify_prefix_bytes(raw, lane["prefix_bytes"], lane["prefix"]["sha256"])
        scoring_rows = for_scoring_rows(rows)
        aggregation = identity_audit(rows, scoring_rows, core.TOTAL)
        metrics = score_complete(scoring_rows, score_prediction_rows)
        load_registration(args.config, args.sha256)
        if core.digest(raw) != prediction_sha:
            raise ValueError("Scoring mutated original predictions")
        seal_summary(
            output,
            {
                "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
                "identity": identity,
                "model_id": source["jobs"][job]["model_id"],
                "seed": seed,
                "sample_count": core.TOTAL,
                "metrics": metrics,
                "predictions_sha256": prediction_sha,
                "policy_audit": {
                    "optimizer_steps": 0,
                    "parameter_updates": 0,
                    "test_based_selection": False,
                    "holdout_used": False,
                },
                "resource_revision": {
                    "registration_sha256": args.sha256,
                    "inherited_predictions": inherited,
                    "new_prediction_requests": core.TOTAL - inherited,
                    "input_weights_decoding_unchanged": True,
                },
                "aggregation_repair": aggregation,
            },
        )
        _atomic_json(
            output / "completion.json",
            {
                "status": "COMPLETED",
                "identity": identity,
                "sample_count": core.TOTAL,
                "predictions_sha256": prediction_sha,
                "formal_summary_sha256": core.digest(output / "formal_test_summary.json"),
                "parameter_updates": 0,
                "test_based_selection": False,
            },
        )
        print(
            f"COMPLETED {job}; full unchanged-formula summary sealed; metrics not printed",
            flush=True,
        )


def verify_completed(config, source, seed, family, digest):
    output = OUTPUT_ROOT / family / f"seed_{seed}"
    identity = identity_for(config, source, seed, family, digest)
    result = json.loads((output / "completion.json").read_text())
    summary = json.loads((output / "formal_test_summary.json").read_text())
    core.require_fields(
        summary,
        {
            "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
            "identity": identity,
            "model_id": source["jobs"][f"{family}_{seed}"]["model_id"],
            "seed": seed,
            "sample_count": core.TOTAL,
            "predictions_sha256": core.digest(output / "predictions.jsonl"),
        },
        "Sealed full summary",
    )
    core.require_fields(
        summary["policy_audit"],
        {
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "test_based_selection": False,
            "holdout_used": False,
        },
        "Sealed inference-only policy",
    )
    if json.loads((output / "execution_identity.json").read_text()) != identity:
        raise ValueError("Completed execution identity differs")
    core.require_fields(
        result,
        {
            "status": "COMPLETED",
            "identity": identity,
            "sample_count": core.TOTAL,
            "parameter_updates": 0,
            "test_based_selection": False,
            "predictions_sha256": core.digest(output / "predictions.jsonl"),
            "formal_summary_sha256": core.digest(output / "formal_test_summary.json"),
        },
        "Whole job completion",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--mode", choices=("cpu", "handoff", "lane", "gpu"), required=True)
    parser.add_argument("--family", choices=("qwen", "llava"))
    parser.add_argument("--preflight-sha256")
    args = parser.parse_args()
    config, c, source, audit = load_registration(args.config, args.sha256)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    seed, lane = args.seed, config["lanes"][str(args.seed)]
    if args.mode != "gpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("CPU preflight/coordinator must hide all GPUs")
    if args.mode == "handoff":
        replace_idle_waiter(config, seed, args.sha256)
        return
    from agrimoe.evaluation.formal_runner import _atomic_json

    if args.mode == "cpu":
        target = EVIDENCE / f"preflight_{seed}.json"
        if target.exists():
            raise FileExistsError("Do not overwrite a preflight")
        for family in config["family_order"]:
            verify_training(source, f"{family}_{seed}")
        samples = recovery.load_samples(source, audit)
        rows = recovery.read_rows(core.checked(lane["prefix"]), samples, lane["prefix_count"])
        if len(rows) != lane["prefix_count"]:
            raise ValueError("Entire bound current prefix must validate")
        load_registration(args.config, args.sha256)
        _atomic_json(
            target,
            {
                "status": "SHARED_TEST_CPU_PREFLIGHT_PASS",
                "config_sha256": args.sha256,
                "seed": seed,
                "sample_count": core.TOTAL,
                "validated_prefix_count": len(rows),
                "model_forwards": 0,
                "parameter_updates": 0,
                "test_based_selection": False,
            },
        )
        print(
            f"PASS CPU {seed}; {len(rows)} inherited rows validated; no Test scores consulted",
            flush=True,
        )
        return
    if args.mode == "gpu":
        if args.family is None or not args.preflight_sha256:
            raise ValueError("GPU job requires fixed family and CPU audit hash")
        try:
            gpu_job(args, config, c, source, audit)
        except Exception as error:
            _atomic_json(
                EVIDENCE / f"failed_{args.family}_{seed}.json",
                {
                    "status": "FAILED_NO_AUTOMATIC_RETRY",
                    "config_sha256": args.sha256,
                    "job": f"{args.family}_{seed}",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "parameter_updates": 0,
                    "updated_at": recovery.utc_now(),
                },
            )
            raise
        return
    handoff = json.loads((EVIDENCE / f"handoff_{seed}.json").read_text())
    core.require_fields(
        handoff,
        {
            "status": "IDLE_OWN_LANE_REPLACED_NO_MODEL_STOPPED",
            "config_sha256": args.sha256,
            "old_waiter": lane["old_waiter"],
            "inference_children_at_handoff": [],
            "model_processes_stopped": [],
        },
        "Idle queue handoff",
    )
    prior = process_record(lane["old_waiter"]["pid"])
    if prior is not None and prior["state"] != "Z":
        raise RuntimeError("Old seed coordinator still alive; do not duplicate")
    with (EVIDENCE / f"lane_{seed}.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = EVIDENCE / f"lane_{seed}_state.json"
        if state_path.exists():
            raise FileExistsError("No automatic lane retry")
        try:
            preflight_sha = core.digest(EVIDENCE / f"preflight_{seed}.json")
            for family in config["family_order"]:
                load_registration(args.config, args.sha256)
                while True:
                    ready = gpu_guard(config, seed, starting=True, require_ready=False)
                    if ready["ready"]:
                        break
                    _atomic_json(
                        state_path,
                        {
                            "phase": "WAITING_FOR_RESOURCES",
                            "job": f"{family}_{seed}",
                            "config_sha256": args.sha256,
                            "readiness": ready,
                            "updated_at": recovery.utc_now(),
                        },
                    )
                    time.sleep(config["lane_resource_wait_seconds"])
                command = [
                    PYTHON,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--config",
                    str(args.config),
                    "--sha256",
                    args.sha256,
                    "--seed",
                    str(seed),
                    "--mode",
                    "gpu",
                    "--family",
                    family,
                    "--preflight-sha256",
                    preflight_sha,
                ]
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": lane["gpu_uuid"],
                    "PYTHONPATH": str(core.ROOT),
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "TOKENIZERS_PARALLELISM": "false",
                }
                with (LOGDIR / f"{family}_{seed}.log").open("x") as stream:
                    child = subprocess.Popen(
                        command,
                        cwd=core.ROOT,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        pass_fds=(guard.fileno(),),
                    )
                value = {
                    "phase": "RUNNING",
                    "job": f"{family}_{seed}",
                    "pid": child.pid,
                    "command": command,
                    "config_sha256": args.sha256,
                    "readiness": ready,
                    "updated_at": recovery.utc_now(),
                }
                _atomic_json(state_path, value)
                _atomic_json(LOGDIR / f"{family}_{seed}_launch.json", value)
                if child.wait() != 0:
                    raise RuntimeError("Test child failed; no retry or subsequent model launch")
                verify_completed(config, source, seed, family, args.sha256)
            _atomic_json(
                state_path,
                {
                    "phase": "COMPLETED",
                    "seed": seed,
                    "config_sha256": args.sha256,
                    "updated_at": recovery.utc_now(),
                },
            )
        except Exception as error:
            _atomic_json(
                state_path,
                {
                    "phase": "FAILED_NO_AUTOMATIC_RETRY",
                    "seed": seed,
                    "config_sha256": args.sha256,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "updated_at": recovery.utc_now(),
                },
            )
            raise


if __name__ == "__main__":
    main()
