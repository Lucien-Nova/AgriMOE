"""Resume a failed fixed-weight paper queue from sealed successful jobs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from scripts import agrimoe_paper_campaign_v1 as shared

TRIAL = "agrimoe_paper_final_20261121_v3"
TRIALS = {TRIAL, "agrimoe_paper_final_20261121_v4", "agrimoe_paper_final_20261121_v5"}
SOURCE_TRIAL = "agrimoe_paper_final_20261118_v2"
SOURCE_ROOT = shared.ROOT / "outputs" / SOURCE_TRIAL
BUDGET = {**shared.BUDGET, "total_gpu_seconds": 712194}
INHERITANCE_FILES = ("setup.json", "private_predictions.jsonl", "runtime.json", "measurement_seal.json", "receipt.json", "audit.json")


def _source_spec(c):
    return c["resume_inheritance"]


def _source_job_ids(c):
    return tuple(_source_spec(c)["jobs"])


def validate(c, ready=False):
    if c.get("experiment_id") in {"agrimoe_four_dataset_ablation_20261201_v1", "agrimoe_four_dataset_ablation_20261201_v2", "agrimoe_four_dataset_ablation_20261202_v3", "agrimoe_four_dataset_ablation_20261202_v4", "agrimoe_four_dataset_ablation_20261202_v5", "agrimoe_four_dataset_ablation_20261202_v6", "agrimoe_agromind_prefix_recheck_20261203_v1"}:
        from scripts import agrimoe_four_dataset_ablation_v1 as ablation

        return ablation.validate(c, ready)
    if c.get("experiment_id") == "agrimoe_paper_final_20261127_v9":
        from scripts import agrimoe_paper_campaign_v9 as recovery

        return recovery.validate(c, ready)
    if c.get("experiment_id") == "agrimoe_paper_final_20261127_v8":
        from scripts import agrimoe_paper_campaign_v8 as recovery

        return recovery.validate(c, ready)
    if c.get("experiment_id") == "agrimoe_paper_final_20261126_v6":
        from scripts import agrimoe_paper_campaign_v6 as recovery

        return recovery.validate(c, ready)
    from scripts.agrimoe_plant_visual_probe_v2 import exact

    shared.d.require(c["experiment_id"] in TRIALS, "Unsupported recovery registration")
    root = shared.validate(c, ready, protocol=sys.modules[__name__])
    spec = _source_spec(c)
    shared.d.require(spec["failed_job"] not in spec["jobs"], "Failed job cannot be inherited")
    from scripts.train_agrimoe_lora_scale_v1 import verify_seal

    exact(spec["source_run"], str(SOURCE_ROOT), "Resume source run")
    exact(spec["source_experiment_id"], SOURCE_TRIAL, "Resume source experiment")
    source = Path(spec["source_run"])
    shared.d.require(source.is_dir(), "Resume source exists")
    shared.d.require(
        shared.d.digest(source / "registration.json") == spec["source_registration_sha256"],
        "Resume source registration identity",
    )
    shared.d.require(
        shared.d.digest(source / "failure.json") == spec["source_failure_sha256"],
        "Resume source failure evidence",
    )
    progress = shared.d.read(source / "progress.json")
    shared.d.require(
        progress["status"] == "FAILED"
        and progress["completed_jobs"] == len(spec["jobs"])
        and progress["total_jobs"] == 64,
        "Resume source terminal failure and completed count",
    )
    for job_id, hashes in spec["jobs"].items():
        out = source / job_id
        shared.d.require(job_id != "test_24", "Failed job cannot be inherited")
        for name in INHERITANCE_FILES:
            shared.d.require((out / name).is_file(), f"Missing sealed source file: {job_id}/{name}")
            if name in hashes:
                shared.d.require(shared.d.digest(out / name) == hashes[name], "Source hash drift")
        receipt = shared.d.read(out / "receipt.json")
        shared.d.require(receipt["exit_code"] == 0, "Only successful source jobs may be inherited")
        verify_seal(out, "measurement_seal.json")
    return root


def verify_inherited_job(c, path, out, job_id):
    if c.get("experiment_id") == "agrimoe_paper_final_20261127_v9":
        from scripts import agrimoe_paper_campaign_v9 as recovery

        return recovery.verify_inherited_job(c, path, out, job_id)
    if c.get("experiment_id") == "agrimoe_paper_final_20261127_v8":
        from scripts import agrimoe_paper_campaign_v8 as recovery

        return recovery.verify_inherited_job(c, path, out, job_id)
    if c.get("experiment_id") == "agrimoe_paper_final_20261126_v6":
        from scripts import agrimoe_paper_campaign_v6 as recovery

        return recovery.verify_inherited_job(c, path, out, job_id)
    d = shared.d
    spec = _source_spec(c)
    d.require(job_id in spec["jobs"], "Registered inherited job")
    source = Path(spec["source_run"]) / job_id
    hashes = spec["jobs"][job_id]
    receipt = d.read(out / "receipt.json")
    d.require(
        d.digest(out / "receipt.json") == hashes["receipt.json"]
        and receipt == d.read(source / "receipt.json"),
        "Original inherited receipt preserved",
    )
    proof = d.read(out / "inheritance.json")
    d.require(
        proof["kind"] == "INHERITED_COMPLETED_MEASUREMENT"
        and proof["job"] == job_id
        and proof["source_run"] == spec["source_run"]
        and proof["source_registration_sha256"] == spec["source_registration_sha256"]
        and proof["current_registration_sha256"] == d.digest(path)
        and proof["original_receipt_preserved"] is True,
        "Explicit inherited job binding",
    )
    for name in hashes:
        d.require(d.digest(out / name) == hashes[name], "Inherited measurement drift")


def inherit_job(c, path, root, job):
    if c.get("experiment_id") == "agrimoe_paper_final_20261127_v9":
        from scripts import agrimoe_paper_campaign_v9 as recovery

        return recovery.inherit_job(c, path, root, job)
    if c.get("experiment_id") == "agrimoe_paper_final_20261127_v8":
        from scripts import agrimoe_paper_campaign_v8 as recovery

        return recovery.inherit_job(c, path, root, job)
    if c.get("experiment_id") == "agrimoe_paper_final_20261126_v6":
        from scripts import agrimoe_paper_campaign_v6 as recovery

        return recovery.inherit_job(c, path, root, job)
    d = shared.d
    job_id = job["id"]
    source = Path(_source_spec(c)["source_run"]) / job_id
    out = root / job_id
    out.mkdir()
    for name in INHERITANCE_FILES:
        shutil.copy2(source / name, out / name)
    shared.durable_json(
        out / "inheritance.json",
        {
            "kind": "INHERITED_COMPLETED_MEASUREMENT",
            "job": job_id,
            "source_run": _source_spec(c)["source_run"],
            "source_registration_sha256": _source_spec(c)["source_registration_sha256"],
            "current_registration_sha256": d.digest(path),
            "original_receipt_preserved": True,
            "new_model_requests": 0,
        },
    )
    verify_inherited_job(c, path, out, job_id)
    return d.read(out / "receipt.json")


def preflight(c, path):
    # The shared preflight performs the frozen source, plan, asset, and external
    # cohort checks.  The v3 validator adds the failed-run and inheritance checks.
    return shared.preflight(c, path)


def run(c, path):
    from agrimoe.data.stage4_cache import atomic_write_json
    from scripts import train_agrimoe_content_replay_sft_v3 as strict
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    d = shared.d
    d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU controller required")
    ablation_recovery = None
    if c.get("experiment_id") in {"agrimoe_four_dataset_ablation_20261202_v3", "agrimoe_four_dataset_ablation_20261202_v4", "agrimoe_four_dataset_ablation_20261202_v5", "agrimoe_four_dataset_ablation_20261202_v6"}:
        from scripts import agrimoe_four_dataset_ablation_v1 as ablation_recovery

    deferrals = []
    cooldown = {}
    root = validate(c, True)
    d.require(not root.exists(), "Fresh recovery run; no automatic retry")
    provenance = preflight(c, path)
    directory, jobs = shared.prepared(c)
    root.mkdir(parents=True)
    (root / "registration.json").write_bytes(path.read_bytes())
    shared.durable_json(root / "provenance.json", provenance)
    inherited_ids = set(_source_job_ids(c))
    finished = {}
    try:
        for job in jobs:
            if job["id"] in inherited_ids:
                finished[job["id"]] = inherit_job(c, path, root, job)
    except BaseException as exc:
        error = type(exc).__name__ + ": " + str(exc)
        shared.durable_json(
            root / "failure.json",
            {"error": error, "automatic_retry": False, "valid_final_performance_metrics": False},
        )
        atomic_write_json(
            root / "progress.json",
            {
                "controller_pid": os.getpid(),
                "status": "FAILED",
                "active": {},
                "completed_jobs": len(finished),
                "total_jobs": len(jobs),
                "pending_jobs": len(jobs) - len(finished),
                "inherited_jobs": len(inherited_ids),
                "error": error,
                "automatic_retry": False,
                "updated_unix": time.time(),
            },
        )
        raise
    pending = [job for job in jobs if job["id"] not in inherited_ids]
    active = {}
    started = time.monotonic()
    error = None
    with strict.termination_guard(), (root / "launcher.lock").open("x") as lease:
        import fcntl

        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            while pending or active:
                now = time.monotonic()
                d.require(now - started <= c["budget"]["campaign_seconds"], "Campaign deadline")
                spent = sum(
                    r["elapsed_seconds"]
                    for job_id, r in finished.items()
                    if job_id not in inherited_ids
                )
                spent += sum(now - item["started"] for item in active.values())
                if ablation_recovery is not None:
                    spent += c["prior_worker_seconds"] + sum(r["elapsed_seconds"] for _, r in deferrals)
                d.require(spent <= c["budget"]["total_gpu_seconds"], "Remaining GPU-wall budget")
                for job_id, item in list(active.items()):
                    proc = item["proc"]
                    d.require(now - item["started"] <= c["budget"]["seconds_per_job"], "Worker timeout")
                    if proc.poll() is not None:
                        item["log"].close()
                        seal = root / job_id / "measurement_seal.json"
                        receipt = {
                            "exit_code": proc.returncode,
                            "pid": proc.pid,
                            "gpu_uuid": item["gpu"],
                            "elapsed_seconds": now - item["started"],
                            "config_sha256": d.digest(path),
                            "measurement_seal_sha256": d.digest(seal) if seal.exists() else None,
                        }
                        out = root / job_id
                        if ablation_recovery is not None and ablation_recovery.deferred_before_model(out, receipt):
                            archive = root / "admission_deferrals" / f"{len(deferrals):05d}_{job_id}"
                            archive.parent.mkdir(exist_ok=True)
                            out.rename(archive)
                            archive_receipt = archive / "receipt.json"
                            shared.durable_json(archive_receipt, receipt)
                            deferrals.append((str(archive_receipt.relative_to(root)), receipt))
                            pending.append(item["job"])
                            cooldown[item["gpu"]] = now + 60
                            del active[job_id]
                            continue
                        shared.durable_json(out / "receipt.json", receipt)
                        finished[job_id] = receipt
                        del active[job_id]
                        d.require(proc.returncode == 0 and seal.exists(), "Job failed; no retry")
                        result = shared.audit_job(c, root, item["job"], receipt)
                        shared.durable_json(root / job_id / "audit.json", result)
                sharing = c.get("experiment_id") == "agrimoe_paper_final_20261127_v9"
                if sharing:
                    from scripts import agrimoe_paper_campaign_v9 as shared_gpu

                    shared_gpu.publish_registry(c, path, root, active)
                occupied = {x["gpu"] for x in active.values()}
                pool = shared.GPU_UUIDS
                if c["experiment_id"] == "agrimoe_agromind_prefix_recheck_20261203_v1":
                    pool = c["resource"]["gpu_pool"]
                if c.get("experiment_id") in {"agrimoe_four_dataset_ablation_20261202_v5", "agrimoe_four_dataset_ablation_20261202_v6"}:
                    pool = [pool[i] for i in (3, 4, 0, 1, 2, 5, 6, 7)]
                for gpu in pool:
                    if not pending or len(active) >= c["budget"]["max_concurrent_jobs"]:
                        break
                    if (gpu in occupied and not sharing) or now < cooldown.get(gpu, 0):
                        continue
                    try:
                        if sharing:
                            shared_gpu.check_launch(c, path, root, gpu, active)
                        else:
                            check_gpu_resource(
                                {
                                    "gpu_uuid": gpu,
                                    "min_free_bytes": shared.RESOURCE["minimum_free_bytes"],
                                    "require_no_compute_apps": (ablation_recovery.requires_idle_gpu(c["experiment_id"], gpu) if ablation_recovery is not None else True),
                                }
                            )
                    except (ValueError, RuntimeError, subprocess.SubprocessError):
                        continue
                    job = pending.pop(0)
                    out = root / job["id"]
                    out.mkdir()
                    env = {
                        k: v
                        for k, v in os.environ.items()
                        if k not in {"GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY"}
                    }
                    env.update(
                        CUDA_VISIBLE_DEVICES=gpu,
                        CUBLAS_WORKSPACE_CONFIG=":4096:8",
                        HF_HUB_OFFLINE="1",
                        TRANSFORMERS_OFFLINE="1",
                        HF_HUB_DISABLE_TELEMETRY="1",
                        OMP_NUM_THREADS="1",
                        MKL_NUM_THREADS="1",
                        AGRIMOE_PAPER_WORKER=str(out),
                        AGRIMOE_PAPER_LEASE=str(lease.fileno()),
                    )
                    log = (out / "run.log").open("x")
                    proc = subprocess.Popen(
                        shared.worker_command(path, job, gpu),
                        cwd=shared.ROOT,
                        env=env,
                        pass_fds=(lease.fileno(),),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    active[job["id"]] = {"proc": proc, "gpu": gpu, "job": job, "log": log, "started": time.monotonic()}
                    occupied.add(gpu)
                    if sharing:
                        shared_gpu.publish_registry(c, path, root, active)
                atomic_write_json(
                    root / "progress.json",
                    {
                        "controller_pid": os.getpid(),
                        "status": "RUNNING" if active else "WAITING_FOR_CLEAN_GPU",
                        "active": {k: {"pid": v["proc"].pid, "gpu_uuid": v["gpu"]} for k, v in active.items()},
                        "completed_jobs": len(finished),
                        "total_jobs": len(jobs),
                        "pending_jobs": len(pending),
                        "inherited_jobs": len(inherited_ids),
                        **({"pre_model_deferrals": len(deferrals)} if ablation_recovery is not None else {}),
                        "baseline_passed": True,
                        "updated_unix": time.time(),
                    },
                )
                if pending or active:
                    time.sleep(10)
        except BaseException as exc:
            error = type(exc).__name__ + ": " + str(exc)
        finally:
            for job_id, item in active.items():
                strict.stop_process(item["proc"])
                item["log"].close()
                shared.durable_json(
                    root / job_id / "interrupted_receipt.json",
                    {
                        "exit_code": item["proc"].returncode,
                        "gpu_uuid": item["gpu"],
                        "elapsed_seconds": time.monotonic() - item["started"],
                        "reason": error,
                        "automatic_retry": False,
                    },
                )
            if error:
                shared.durable_json(root / "failure.json", {"error": error, "automatic_retry": False, "valid_final_performance_metrics": False})
        if error:
            atomic_write_json(
                root / "progress.json",
                {
                    "controller_pid": os.getpid(),
                    "status": "FAILED",
                    "active": {},
                    "completed_jobs": sum((root / j["id"] / "audit.json").exists() for j in jobs),
                    "total_jobs": len(jobs),
                    "pending_jobs": len(pending),
                    "inherited_jobs": len(inherited_ids),
                    "error": error,
                    "automatic_retry": False,
                    "updated_unix": time.time(),
                },
            )
        d.require(error is None and len(finished) == len(jobs), "Campaign incomplete; retained evidence")
    seal_directory(
        root,
        "measurement_seal.json",
        ["registration.json", "provenance.json"]
        + [j["id"] + "/" + n for j in jobs for n in ("measurement_seal.json", "receipt.json", "audit.json")]
        + [job_id + "/inheritance.json" for job_id in sorted(inherited_ids)]
        + [name for name, _ in deferrals],
    )
    atomic_write_json(root / "progress.json", {"status": "ALL_MEASUREMENTS_SEALED_CPU_AUDIT_RUNNING", "completed_jobs": len(jobs), "total_jobs": len(jobs), "active": {}})
    try:
        from scripts.aggregate_agrimoe_paper_campaign_v1 import aggregate

        aggregate(c, path)
    except BaseException as exc:
        shared.durable_json(root / "audit_failure.json", {"error": type(exc).__name__ + ": " + str(exc), "measurements_retained": True, "automatic_retry": False})
        atomic_write_json(root / "progress.json", {"status": "CPU_AUDIT_FAILED", "active": {}})
        raise
    atomic_write_json(root / "progress.json", {"status": "COMPLETE_CPU_EVIDENCE_AUDIT_PASS", "completed_jobs": len(jobs), "total_jobs": len(jobs), "active": {}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("run", "worker", "audit"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256")
    parser.add_argument("--job")
    parser.add_argument("--gpu")
    args = parser.parse_args()
    c = shared.d.read(args.config)
    shared.d.require(shared.d.digest(args.config) == args.config_sha256, "Frozen registration bytes")
    if args.mode == "run":
        run(c, args.config.resolve())
    elif args.mode == "worker":
        shared.worker(c, args.config.resolve(), args.job, args.gpu)
    else:
        from scripts.aggregate_agrimoe_paper_campaign_v1 import aggregate

        aggregate(c, args.config.resolve())


if __name__ == "__main__":
    main()
