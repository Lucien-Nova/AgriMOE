"""Five-GPU handoff that lets existing frozen-source workers finish in place."""

from __future__ import annotations

import argparse
import fcntl
import math
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from scripts import agrimoe_paper_campaign_v1 as shared
from scripts import train_agrimoe_content_replay_sft_v3 as strict
from scripts.train_agrimoe_lora_scale_v1 import seal_directory, verify_seal
from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

TRIAL = "agrimoe_paper_final_20261126_v7"
SOURCE = Path(
    "/home/remote/lichen/code/AgriMoE/.worktrees/paper-queue-timing-20261118/outputs/agrimoe_paper_final_20261126_v6"
)


def process_state(pid):
    """Linux exposes child exit status while the paused parent has not reaped it."""
    text = Path(f"/proc/{pid}/stat").read_text()
    parts = text[text.rfind(")") + 2 :].split()
    return {"state": parts[0], "start_ticks": int(parts[19]), "exit_status": int(parts[49])}


def checked_process(spec):
    state = process_state(spec["pid"])
    shared.d.require(state["start_ticks"] == spec["start_ticks"], "PID was reused")
    return state


def validate(c, ready=False):
    d = shared.d
    ledger = c["recovery_accounting"]
    d.require(
        ledger["original_gpu_seconds"] == 1440000
        and ledger["v6_prior_worker_seconds_upper_bound"] == 826848,
        "Original cumulative budget",
    )
    source_config = d.read(SOURCE / "registration.json")
    d.require(
        d.digest(SOURCE / "registration.json")
        == c["resume_inheritance"]["source_registration_sha256"],
        "Frozen v6 registration",
    )
    d.require(
        c["source_tree_before_handoff"] == source_config["source_tree_sha256"],
        "Source worker code remains frozen",
    )
    prior = 826848 + math.ceil(
        sum(
            d.read(SOURCE / j / "receipt.json")["elapsed_seconds"]
            for j in c["initial_completed_jobs"]
            if j not in source_config["resume_inheritance"]["jobs"]
        )
    )
    d.require(ledger["prior_worker_seconds_upper_bound"] == prior, "Completed workers charged once")
    budget = {**shared.BUDGET, "max_concurrent_jobs": 5, "total_gpu_seconds": 1440000 - prior}
    root = shared.validate(c, ready, protocol=SimpleNamespace(TRIAL=TRIAL, BUDGET=budget))
    jobs = c["resume_inheritance"]["jobs"]
    d.require(
        set(jobs) == set(c["initial_completed_jobs"]) | set(c["live_handoff"]["active"]),
        "Disjoint completed and running adoption",
    )
    d.require(
        not set(c["initial_completed_jobs"]) & set(c["live_handoff"]["active"]),
        "No duplicate assignments",
    )
    for j in c["initial_completed_jobs"]:
        files = jobs[j]["files"]
        d.require(jobs[j]["kind"] == "SEALED", "Completed evidence kind")
        verify_seal(SOURCE / j, "measurement_seal.json")
        for name in ("receipt.json", "measurement_seal.json", "audit.json"):
            d.require(d.digest(SOURCE / j / name) == files[name], "Completed source evidence")
    d.require(c["resource_wait_seconds"] == 3600, "Bounded clean resource wait")
    return root


def copy_sealed(c, path, root, job, *, handoff=False):
    d = shared.d
    j = job["id"]
    source = SOURCE / j
    out = root / j
    out.mkdir()
    seal = verify_seal(source, "measurement_seal.json")
    for name in [*seal, "measurement_seal.json"]:
        shutil.copyfile(source / name, out / name)
    if handoff:
        receipt = d.read(source / "interrupted_receipt.json")
        d.require(receipt["exit_code"] == 0, "Handoff worker must exit zero")
        shutil.copyfile(source / "interrupted_receipt.json", out / "source_receipt.json")
        spec = c["live_handoff"]["active"][j]
        # This is explicitly a derived handoff receipt, never a claimed new run.
        derived = {
            **receipt,
            "pid": spec["pid"],
            "config_sha256": c["resume_inheritance"]["source_registration_sha256"],
            "measurement_seal_sha256": d.digest(out / "measurement_seal.json"),
            "kind": "DERIVED_FROM_SOURCE_CONTROLLER_RECEIPT",
        }
        shared.durable_json(out / "receipt.json", derived)
    else:
        shutil.copyfile(source / "receipt.json", out / "receipt.json")
    receipt = d.read(out / "receipt.json")
    result = shared.audit_job(c, root, job, receipt)
    shared.durable_json(out / "audit.json", result)
    hashes = {
        name: d.digest(out / name)
        for name in [*seal, "measurement_seal.json", "receipt.json", "audit.json"]
    }
    if handoff:
        hashes["source_receipt.json"] = d.digest(out / "source_receipt.json")
    shared.durable_json(
        out / "inheritance.json",
        {
            "kind": "LIVE_WORKER_HANDOFF" if handoff else "INHERITED_COMPLETED_MEASUREMENT",
            "job": j,
            "source_run": str(SOURCE),
            "current_registration_sha256": d.digest(path),
            "source_registration_sha256": c["resume_inheritance"]["source_registration_sha256"],
            "files": hashes,
            "new_model_requests": 0,
        },
    )
    verify_inherited_job(c, path, out, j)
    return receipt


def verify_inherited_job(c, path, out, job_id):
    d = shared.d
    proof = d.read(out / "inheritance.json")
    d.require(
        proof["job"] == job_id
        and proof["source_run"] == str(SOURCE)
        and proof["current_registration_sha256"] == d.digest(path)
        and proof["source_registration_sha256"]
        == c["resume_inheritance"]["source_registration_sha256"],
        "Handoff registration binding",
    )
    for name, sha in proof["files"].items():
        d.require(d.digest(out / name) == sha, "Inherited evidence drift")
    source = SOURCE / job_id
    for name in verify_seal(out, "measurement_seal.json"):
        d.require(d.digest(out / name) == d.digest(source / name), "Original measured bytes")
    if job_id in c["initial_completed_jobs"]:
        for name, sha in c["resume_inheritance"]["jobs"][job_id]["files"].items():
            d.require(d.digest(out / name) == sha, "Original complete evidence binding")
    else:
        original = d.read(source / "interrupted_receipt.json")
        actual = d.read(out / "receipt.json")
        d.require(
            original["exit_code"] == actual["exit_code"] == 0
            and d.digest(source / "interrupted_receipt.json")
            == d.digest(out / "source_receipt.json"),
            "Real original exit evidence",
        )
        d.require(
            actual["kind"] == "DERIVED_FROM_SOURCE_CONTROLLER_RECEIPT"
            and actual["elapsed_seconds"] == original["elapsed_seconds"]
            and actual["pid"] == c["live_handoff"]["active"][job_id]["pid"],
            "Honest derived handoff receipt",
        )


def stop_source(c):
    spec = c["live_handoff"]["controller"]
    try:
        state = checked_process(spec)
    except FileNotFoundError:
        return
    if state["state"] == "Z":
        return
    # Queue SIGTERM before continuing: the frozen dispatcher cannot launch again.
    os.kill(spec["pid"], signal.SIGTERM)
    os.kill(spec["pid"], signal.SIGCONT)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            if checked_process(spec)["state"] == "Z":
                return
        except FileNotFoundError:
            return
        time.sleep(0.2)
    raise RuntimeError("Source controller did not close handoff")


def run(c, path):
    from agrimoe.data.stage4_cache import atomic_write_json

    d = shared.d
    root = validate(c, True)
    d.require(
        not root.exists() and os.environ.get("CUDA_VISIBLE_DEVICES", "") == "",
        "Fresh CPU controller",
    )
    d.require(
        checked_process(c["live_handoff"]["controller"])["state"] == "T",
        "Source dispatcher paused at safe boundary",
    )
    provenance = shared.preflight(c, path)
    _, jobs = shared.prepared(c)
    by_id = {j["id"]: j for j in jobs}
    root.mkdir(parents=True)
    (root / "registration.json").write_bytes(path.read_bytes())
    shared.durable_json(root / "provenance.json", provenance)
    completed = set(c["initial_completed_jobs"])
    adopted = dict(c["live_handoff"]["active"])
    pending = [j for j in jobs if j["id"] not in completed | set(adopted)]
    finished = {}
    active = {}
    error = None
    source_closed = False
    started = time.monotonic()
    with strict.termination_guard(), (root / "launcher.lock").open("x") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for j in jobs:
                if j["id"] in completed:
                    finished[j["id"]] = copy_sealed(c, path, root, j)
            while pending or active or adopted:
                now = time.monotonic()
                d.require(now - started <= c["budget"]["campaign_seconds"], "Campaign deadline")
                spent = sum(v["elapsed_seconds"] for j, v in finished.items() if j not in completed)
                spent += sum(now - v["started"] for v in active.values())
                spent += sum(time.time() - v["started_unix"] for v in adopted.values())
                d.require(spent <= c["budget"]["total_gpu_seconds"], "Cumulative GPU budget")
                states = {j: checked_process(v) for j, v in adopted.items()}
                for j, state in states.items():
                    if state["state"] == "Z":
                        d.require(
                            os.waitstatus_to_exitcode(state["exit_status"]) == 0,
                            "Source worker failed during handoff",
                        )
                if adopted and all(s["state"] == "Z" for s in states.values()):
                    stop_source(c)
                    source_closed = True
                    for j in list(adopted):
                        finished[j] = copy_sealed(c, path, root, by_id[j], handoff=True)
                        del adopted[j]
                for j, item in list(active.items()):
                    p = item["proc"]
                    d.require(
                        now - item["started"] <= c["budget"]["seconds_per_job"], "Worker timeout"
                    )
                    if p.poll() is None:
                        continue
                    item["log"].close()
                    seal = root / j / "measurement_seal.json"
                    receipt = {
                        "exit_code": p.returncode,
                        "pid": p.pid,
                        "gpu_uuid": item["gpu"],
                        "elapsed_seconds": now - item["started"],
                        "config_sha256": d.digest(path),
                        "measurement_seal_sha256": d.digest(seal) if seal.exists() else None,
                    }
                    shared.durable_json(root / j / "receipt.json", receipt)
                    del active[j]
                    d.require(p.returncode == 0 and seal.exists(), "Worker failed; no retry")
                    result = shared.audit_job(c, root, item["job"], receipt)
                    shared.durable_json(root / j / "audit.json", result)
                    finished[j] = receipt
                live_adopted = {j: x for j, x in adopted.items() if states[j]["state"] != "Z"}
                occupied = {x["gpu"] for x in active.values()} | {
                    x["gpu_uuid"] for x in live_adopted.values()
                }
                for gpu in shared.GPU_UUIDS:
                    if not pending or len(active) + len(live_adopted) >= 5:
                        break
                    if gpu in occupied:
                        continue
                    try:
                        check_gpu_resource(
                            {
                                "gpu_uuid": gpu,
                                "min_free_bytes": shared.RESOURCE["minimum_free_bytes"],
                                "require_no_compute_apps": True,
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
                        if k
                        not in {
                            "GH_TOKEN",
                            "GITHUB_TOKEN",
                            "HF_TOKEN",
                            "HUGGING_FACE_HUB_TOKEN",
                            "OPENAI_API_KEY",
                        }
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
                    active[job["id"]] = {
                        "proc": proc,
                        "gpu": gpu,
                        "job": job,
                        "log": log,
                        "started": time.monotonic(),
                    }
                    occupied.add(gpu)
                snapshot = {
                    "controller_pid": os.getpid(),
                    "status": "RUNNING" if active or adopted else "WAITING_FOR_CLEAN_GPU",
                    "active": {
                        j: {"pid": x["proc"].pid, "gpu_uuid": x["gpu"]} for j, x in active.items()
                    },
                    "adopted_active": live_adopted,
                    "adopted_awaiting_receipt": sorted(set(adopted) - set(live_adopted)),
                    "completed_jobs": len(finished),
                    "total_jobs": len(jobs),
                    "pending_jobs": len(pending),
                    "max_concurrent_jobs": 5,
                    "updated_unix": time.time(),
                }
                atomic_write_json(root / "progress.json", snapshot)
                if pending or active or adopted:
                    time.sleep(10)
        except BaseException as exc:
            error = type(exc).__name__ + ": " + str(exc)
        finally:
            if error:
                if not source_closed:
                    stop_source(c)
                for j, item in active.items():
                    strict.stop_process(item["proc"])
                    item["log"].close()
                    shared.durable_json(
                        root / j / "interrupted_receipt.json",
                        {
                            "exit_code": item["proc"].returncode,
                            "elapsed_seconds": time.monotonic() - item["started"],
                            "gpu_uuid": item["gpu"],
                            "automatic_retry": False,
                            "reason": error,
                        },
                    )
                shared.durable_json(
                    root / "failure.json", {"error": error, "automatic_retry": False}
                )
                atomic_write_json(
                    root / "progress.json",
                    {
                        "status": "FAILED",
                        "active": {},
                        "completed_jobs": len(finished),
                        "total_jobs": len(jobs),
                        "error": error,
                    },
                )
        d.require(error is None and len(finished) == len(jobs), "Incomplete handoff campaign")
    seal_directory(
        root,
        "measurement_seal.json",
        ["registration.json", "provenance.json"]
        + [
            j["id"] + "/" + n
            for j in jobs
            for n in ["measurement_seal.json", "receipt.json", "audit.json"]
        ]
        + [j + "/inheritance.json" for j in c["resume_inheritance"]["jobs"]],
    )
    atomic_write_json(
        root / "progress.json",
        {
            "status": "ALL_MEASUREMENTS_SEALED_CPU_AUDIT_RUNNING",
            "completed_jobs": len(jobs),
            "total_jobs": len(jobs),
            "active": {},
        },
    )
    try:
        from scripts.aggregate_agrimoe_paper_campaign_v1 import aggregate

        aggregate(c, path)
    except BaseException as exc:
        shared.durable_json(
            root / "audit_failure.json",
            {"error": type(exc).__name__ + ": " + str(exc), "automatic_retry": False},
        )
        atomic_write_json(root / "progress.json", {"status": "CPU_AUDIT_FAILED", "active": {}})
        raise
    atomic_write_json(
        root / "progress.json",
        {
            "status": "COMPLETE_CPU_EVIDENCE_AUDIT_PASS",
            "completed_jobs": len(jobs),
            "total_jobs": len(jobs),
            "active": {},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    args = parser.parse_args()
    c = shared.d.read(args.config)
    shared.d.require(shared.d.digest(args.config) == args.config_sha256, "Frozen registration")
    run(c, args.config.resolve())


if __name__ == "__main__":
    main()
