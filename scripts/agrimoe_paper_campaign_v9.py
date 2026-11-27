"""Bounded same-campaign sharing: at most two inference workers per GPU."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from scripts import agrimoe_paper_campaign_v1 as shared
from scripts import agrimoe_paper_campaign_v3 as recovery
from scripts import agrimoe_paper_campaign_v8 as source_protocol
from scripts.tune_agrimoe_regularizer_lifecycle_v1 import _nvidia_info, check_gpu_resource

TRIAL = "agrimoe_paper_final_20261127_v9"
SOURCE = Path(
    "/home/remote/lichen/code/AgriMoE/.worktrees/paper-five-gpu-20261126/outputs/agrimoe_paper_final_20261127_v8"
)
RESOURCE = {
    **shared.RESOURCE,
    "require_no_compute_apps": False,
    "sharing_policy": "only_live_registered_campaign_peers",
    "max_workers_per_gpu": 2,
    "max_gpus": 5,
}


def start_ticks(pid):
    text = Path(f"/proc/{pid}/stat").read_text()
    return int(text[text.rfind(")") + 2 :].split()[19])


def registry_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def valid_process(record):
    try:
        return start_ticks(record["pid"]) == record["start_ticks"]
    except (FileNotFoundError, ProcessLookupError):
        return False


def check_info(uuid, info, records, *, self_pid=None, process_check=valid_process):
    """Never exempt a foreign PID or an old PID reused by another process."""
    local = [r for r in records.values() if r["gpu_uuid"] == uuid]
    if len(local) > 2:
        raise RuntimeError("More than two registered GPU workers")
    live = {str(r["pid"]): r for r in local if process_check(r)}
    if self_pid is not None and str(self_pid) not in live:
        raise RuntimeError("Worker not registered with matching PID/start time")
    unknown = [str(pid) for pid in info.get("compute_apps", []) if str(pid) not in live]
    checked = {**info, "compute_apps": unknown}
    check_gpu_resource(
        {
            "gpu_uuid": uuid,
            "min_free_bytes": RESOURCE["minimum_free_bytes"],
            "require_no_compute_apps": True,
        },
        query=lambda: checked,
    )
    return live


def publish_registry(c, path, root, active):
    from agrimoe.data.stage4_cache import atomic_write_json

    records = {
        job: {
            "pid": item["proc"].pid,
            "start_ticks": start_ticks(item["proc"].pid),
            "gpu_uuid": item["gpu"],
        }
        for job, item in active.items()
    }
    atomic_write_json(
        root / "resource_registry.json",
        {"config_sha256": shared.d.digest(path), "workers": records},
    )


def check_launch(c, path, root, uuid, active):
    counts = Counter(item["gpu"] for item in active.values())
    if counts[uuid] >= 2 or (uuid not in counts and len(counts) >= 5):
        raise RuntimeError("Registered card/slot limit")
    registry = shared.d.read(root / "resource_registry.json")
    shared.d.require(
        registry["config_sha256"] == shared.d.digest(path), "Actual resource registry binding"
    )
    check_info(uuid, _nvidia_info(uuid), registry["workers"])


def wait_for_campaign_gpu(
    c, path, out, uuid, *, query=None, sleep=time.sleep, monotonic=time.monotonic
):
    from agrimoe.data.stage4_cache import atomic_write_json

    deadline = monotonic() + c["resource_wait_seconds"]
    registry_file = out.parent / "resource_registry.json"
    while True:
        try:
            registry = shared.d.read(registry_file)
            shared.d.require(
                registry["config_sha256"] == shared.d.digest(path), "Worker registry registration"
            )
            record = registry["workers"].get(out.name)
            if record is None or record["pid"] != os.getpid() or record["gpu_uuid"] != uuid:
                raise RuntimeError("Waiting for own worker registry entry")
            info = dict((query or (lambda: _nvidia_info(uuid)))())
            check_info(uuid, info, registry["workers"], self_pid=os.getpid())
        except (FileNotFoundError, RuntimeError) as exc:
            shared.d.require(monotonic() < deadline, "Shared GPU admission deadline exceeded")
            atomic_write_json(
                out / "resource_wait.json",
                {
                    "status": "WAITING_FOR_CAMPAIGN_GPU",
                    "gpu_uuid": uuid,
                    "reason": str(exc),
                    "updated_unix": time.time(),
                },
            )
            sleep(min(10, max(0, deadline - monotonic())))
        else:
            admission = {
                "status": "CAMPAIGN_GPU_ADMITTED",
                "config_sha256": shared.d.digest(path),
                "gpu_uuid": uuid,
                "pid": os.getpid(),
                "start_ticks": start_ticks(os.getpid()),
                "registry": registry,
                "registry_sha256": registry_digest(registry),
                "observed": info,
                "updated_unix": time.time(),
            }
            shared.durable_json(out / "resource_admission.json", admission)
            atomic_write_json(
                out / "resource_wait.json",
                {"status": "CAMPAIGN_GPU_ADMITTED", "gpu_uuid": uuid, "updated_unix": time.time()},
            )
            return


def audit_admission(c, root, out, receipt):
    a = shared.d.read(out / "resource_admission.json")
    reg = a["registry"]
    shared.d.require(
        a["status"] == "CAMPAIGN_GPU_ADMITTED"
        and a["pid"] == receipt["pid"]
        and a["gpu_uuid"] == receipt["gpu_uuid"]
        and a["config_sha256"] == shared.d.digest(root / "registration.json")
        and reg["config_sha256"] == a["config_sha256"]
        and registry_digest(reg) == a["registry_sha256"],
        "Sealed admission identity and registry",
    )
    record = reg["workers"][out.name]
    shared.d.require(
        record == {"pid": a["pid"], "start_ticks": a["start_ticks"], "gpu_uuid": a["gpu_uuid"]},
        "Own admission process identity",
    )
    counts = Counter(r["gpu_uuid"] for r in reg["workers"].values())
    shared.d.require(
        len(counts) <= 5 and max(counts.values()) <= 2 and len(reg["workers"]) <= 10,
        "Sealed card/worker bounds",
    )
    # Process liveness was checked at admission, so final CPU audit validates the
    # immutable snapshot, never current PIDs which may have exited or been reused.
    check_info(
        a["gpu_uuid"],
        a["observed"],
        reg["workers"],
        self_pid=a["pid"],
        process_check=lambda _: True,
    )


def new_source_receipts():
    return [
        p
        for p in sorted(
            list(SOURCE.glob("*/receipt.json")) + list(SOURCE.glob("*/interrupted_receipt.json"))
        )
        if not (p.parent / "inheritance.json").exists()
    ]


def budget_from_source():
    old = shared.d.read(SOURCE / "registration.json")
    spent = sum(shared.d.read(p)["elapsed_seconds"] for p in new_source_receipts())
    return {
        **shared.BUDGET,
        "max_concurrent_jobs": 10,
        "total_gpu_seconds": old["budget"]["total_gpu_seconds"] - math.ceil(spent),
    }


def validate(c, ready=False):
    from scripts.train_agrimoe_lora_scale_v1 import verify_seal

    d = shared.d
    root = shared.validate(
        c,
        ready,
        protocol=SimpleNamespace(TRIAL=TRIAL, BUDGET=budget_from_source(), RESOURCE=RESOURCE),
    )
    spec = c["resume_inheritance"]
    d.require(
        spec["source_run"] == str(SOURCE)
        and d.digest(SOURCE / "registration.json") == spec["source_registration_sha256"]
        and d.digest(SOURCE / "failure.json") == spec["source_failure_sha256"],
        "Stopped v8 source registration and failure",
    )
    d.require(
        d.read(SOURCE / "progress.json")["status"] == "FAILED",
        "Source queue stopped before new dispatch",
    )
    controller = d.read(
        SOURCE.parent / "agrimoe_paper_final_20261127_setup_v8/controller_receipt.json"
    )
    d.require(controller["exit_code"] != 0, "Actual previous controller exit")
    expected = {f.parent.name for f in SOURCE.glob("*/audit.json")}
    d.require(
        set(spec["jobs"]) == expected and len(expected) >= 48, "All completed source jobs only"
    )
    d.require(
        c["resource_wait_seconds"] == 3600 and not c.get("live_handoff"),
        "Bounded sharing, no live handoff",
    )
    old = d.read(SOURCE / "registration.json")
    ledger = c["recovery_accounting"]
    prior = old["recovery_accounting"]["prior_worker_seconds_upper_bound"] + math.ceil(
        sum(d.read(p)["elapsed_seconds"] for p in new_source_receipts())
    )
    d.require(
        ledger["original_gpu_seconds"] == 1440000
        and ledger["prior_worker_seconds_upper_bound"] == prior
        and ledger["prior_new_receipt_sha256"]
        == {str(p): d.digest(p) for p in new_source_receipts()}
        and prior + c["budget"]["total_gpu_seconds"] <= 1440000,
        "Cumulative budget includes switching cost",
    )
    for job_id, item in spec["jobs"].items():
        source = SOURCE / job_id
        seal = verify_seal(source, "measurement_seal.json")
        files = set(seal) | {
            "measurement_seal.json",
            "receipt.json",
            "audit.json",
            "inheritance.json",
        }
        if (source / "interrupted_receipt.json").exists():
            files.add("interrupted_receipt.json")
        if job_id not in old["resume_inheritance"]["jobs"]:
            files.discard("inheritance.json")
        d.require(set(item["files"]) == files, "Complete original source bundle")
        for name, sha in item["files"].items():
            d.require(
                Path(name).name == name and d.digest(source / name) == sha,
                "Original source evidence binding",
            )
        d.require(d.read(source / "receipt.json")["exit_code"] == 0, "Successful source job")
        if job_id in old["resume_inheritance"]["jobs"]:
            source_protocol.verify_inherited_job(old, SOURCE / "registration.json", source, job_id)
    return root


def target_name(name):
    return "source_inheritance.json" if name == "inheritance.json" else name


def verify_inherited_job(c, path, out, job_id):
    d = shared.d
    spec = c["resume_inheritance"]["jobs"][job_id]
    proof = d.read(out / "inheritance.json")
    d.require(
        proof
        == {
            "kind": "INHERITED_COMPLETED_MEASUREMENT",
            "job": job_id,
            "source_run": str(SOURCE),
            "current_registration_sha256": d.digest(path),
            "source_registration_sha256": c["resume_inheritance"]["source_registration_sha256"],
            "files": spec["files"],
            "new_model_requests": 0,
            "original_receipt_preserved": True,
        },
        "Explicit original/current inheritance binding",
    )
    for name, sha in spec["files"].items():
        d.require(d.digest(out / target_name(name)) == sha, "Inherited file drift")


def inherit_job(c, path, root, job):
    d = shared.d
    j = job["id"]
    out = root / j
    out.mkdir()
    spec = c["resume_inheritance"]["jobs"][j]
    for name in spec["files"]:
        shutil.copyfile(SOURCE / j / name, out / target_name(name))
    shared.durable_json(
        out / "inheritance.json",
        {
            "kind": "INHERITED_COMPLETED_MEASUREMENT",
            "job": j,
            "source_run": str(SOURCE),
            "current_registration_sha256": d.digest(path),
            "source_registration_sha256": c["resume_inheritance"]["source_registration_sha256"],
            "files": spec["files"],
            "new_model_requests": 0,
            "original_receipt_preserved": True,
        },
    )
    verify_inherited_job(c, path, out, j)
    receipt = d.read(out / "receipt.json")
    result = shared.audit_job(c, root, job, receipt)
    d.require(result == d.read(out / "audit.json"), "Original source audit must replay")
    return receipt


if __name__ == "__main__":
    recovery.main()
