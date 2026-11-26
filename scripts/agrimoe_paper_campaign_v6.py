"""Continue the paper queue with complete evidence inheritance and resource waiting."""

from __future__ import annotations

import math
import os
import shutil
import sys
import time
from pathlib import Path

from scripts import agrimoe_paper_campaign_v1 as shared
from scripts import agrimoe_paper_campaign_v3 as recovery

TRIAL = "agrimoe_paper_final_20261126_v6"
SOURCE = shared.ROOT / "outputs/agrimoe_paper_final_20261121_v5"
BUDGET = {**shared.BUDGET, "total_gpu_seconds": 613152}


def prior_worker_seconds():
    """Count original baseline once, including discarded and interrupted work."""
    d = shared.d
    v2 = shared.ROOT / "outputs/agrimoe_paper_final_20261118_v2"
    total = 361 + d.read(v2 / "dev_correct/receipt.json")["elapsed_seconds"]
    for root in (v2, SOURCE):
        for receipt in list(root.glob("*/receipt.json")) + list(
            root.glob("*/interrupted_receipt.json")
        ):
            if receipt.name == "receipt.json" and (receipt.parent / "inheritance.json").exists():
                continue
            total += d.read(receipt)["elapsed_seconds"]
    return total


def validate(c, ready=False):
    from scripts.train_agrimoe_lora_scale_v1 import verify_seal

    d = shared.d
    root = shared.validate(c, ready, protocol=sys.modules[__name__])
    spec = c["resume_inheritance"]
    d.require(spec["source_run"] == str(SOURCE), "Pinned v5 source")
    d.require(c["resource_wait_seconds"] == 3600, "Bounded resource wait")
    d.require(
        d.digest(SOURCE / "registration.json") == spec["source_registration_sha256"],
        "Source registration",
    )
    d.require(d.digest(SOURCE / "failure.json") == spec["source_failure_sha256"], "Source failure")
    d.require(d.read(SOURCE / "progress.json")["status"] == "FAILED", "Retained terminal failure")
    source_config = d.read(SOURCE / "registration.json")
    recovery.validate(source_config, True)
    successful = {f.parent.name for f in SOURCE.glob("*/audit.json")}
    d.require(
        set(spec["jobs"]) == successful and len(successful) == 37,
        "All 37 successful jobs, no failed jobs",
    )
    d.require(
        spec["failed_job"] == "test_28" and "test_28" not in successful, "Failed job excluded"
    )
    d.require(
        math.floor(shared.BUDGET["total_gpu_seconds"] - prior_worker_seconds())
        == BUDGET["total_gpu_seconds"],
        "Cumulative remaining GPU budget",
    )
    ledger = c["recovery_accounting"]
    d.require(
        ledger["original_gpu_seconds"] == shared.BUDGET["total_gpu_seconds"]
        and ledger["prior_worker_seconds"] == prior_worker_seconds()
        and ledger["prior_worker_seconds_upper_bound"] == math.ceil(prior_worker_seconds())
        and ledger["remaining_gpu_seconds"] == BUDGET["total_gpu_seconds"],
        "Pinned cumulative budget ledger",
    )
    for job_id in successful:
        origin = source_job(c, job_id)
        # The v5 copies omitted flops_profile.json. Bind the original v2 seal
        # and files for inherited jobs, rather than fabricating the missing file.
        if job_id in source_config["resume_inheritance"]["jobs"]:
            recovery.verify_inherited_job(
                source_config, SOURCE / "registration.json", SOURCE / job_id, job_id
            )
            d.require(
                origin == Path(source_config["resume_inheritance"]["source_run"]) / job_id,
                "Original v2 job origin",
            )
        else:
            d.require(origin == SOURCE / job_id, "Original v5 job origin")
        hashes = spec["jobs"][job_id]["files"]
        seal = d.read(origin / "measurement_seal.json")
        d.require(
            set(hashes) == set(seal) | {"measurement_seal.json", "receipt.json", "audit.json"},
            "Complete inherited evidence file set",
        )
        verify_seal(origin, "measurement_seal.json")
        for name, expected in hashes.items():
            d.require(
                Path(name).name == name and d.digest(origin / name) == expected,
                "Source evidence hash",
            )
        for name in ("measurement_seal.json", "receipt.json", "audit.json"):
            d.require(
                d.digest(SOURCE / job_id / name) == hashes[name],
                "v5 and original evidence identity",
            )
        receipt = d.read(origin / "receipt.json")
        d.require(
            receipt["exit_code"] == 0
            and receipt["measurement_seal_sha256"] == hashes["measurement_seal.json"],
            "Successful original receipt",
        )
    return root


def source_job(c, job_id):
    return Path(c["resume_inheritance"]["jobs"][job_id]["origin"]) / job_id


def verify_inherited_job(c, path, out, job_id):
    from scripts.train_agrimoe_lora_scale_v1 import verify_seal

    d = shared.d
    spec = c["resume_inheritance"]["jobs"][job_id]
    proof = d.read(out / "inheritance.json")
    d.require(
        proof
        == {
            "kind": "INHERITED_COMPLETED_MEASUREMENT",
            "job": job_id,
            "origin": spec["origin"],
            "source_registration_sha256": c["resume_inheritance"]["source_registration_sha256"],
            "current_registration_sha256": d.digest(path),
            "files": spec["files"],
            "new_model_requests": 0,
            "original_receipt_preserved": True,
        },
        "Explicit original/current inheritance binding",
    )
    for name, expected in spec["files"].items():
        d.require(d.digest(out / name) == expected, "Inherited evidence drift")
    verify_seal(out, "measurement_seal.json")


def inherit_job(c, path, root, job):
    d = shared.d
    job_id = job["id"]
    spec = c["resume_inheritance"]["jobs"][job_id]
    source = source_job(c, job_id)
    out = root / job_id
    out.mkdir()
    for name in spec["files"]:
        shutil.copyfile(source / name, out / name)
    shared.durable_json(
        out / "inheritance.json",
        {
            "kind": "INHERITED_COMPLETED_MEASUREMENT",
            "job": job_id,
            "origin": spec["origin"],
            "source_registration_sha256": c["resume_inheritance"]["source_registration_sha256"],
            "current_registration_sha256": d.digest(path),
            "files": spec["files"],
            "new_model_requests": 0,
            "original_receipt_preserved": True,
        },
    )
    verify_inherited_job(c, path, out, job_id)
    receipt = d.read(out / "receipt.json")
    audit = shared.audit_job(c, root, job, receipt)
    d.require(audit == d.read(out / "audit.json"), "Inherited job CPU audit must replay")
    return receipt


def wait_for_clean_gpu(
    uuid, out, timeout, *, query=None, sleep=time.sleep, monotonic=time.monotonic
):
    """Wait before model loading; this never retries a model job or ignores peers."""
    from agrimoe.data.stage4_cache import atomic_write_json
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import _nvidia_info, check_gpu_resource

    resource = {
        "gpu_uuid": uuid,
        "min_free_bytes": shared.RESOURCE["minimum_free_bytes"],
        "require_no_compute_apps": True,
    }
    deadline = monotonic() + timeout
    while True:
        info = dict((query or (lambda: _nvidia_info(uuid)))())
        # Imports may have initialized this worker's CUDA context. Only its own
        # PID can be excluded; every other compute process still blocks admission.
        info["compute_apps"] = [
            p for p in info.get("compute_apps", []) if str(p) != str(os.getpid())
        ]
        try:
            check_gpu_resource(resource, query=lambda: info)
        except RuntimeError as exc:
            shared.d.require(monotonic() < deadline, "Clean GPU wait deadline exceeded")
            atomic_write_json(
                out / "resource_wait.json",
                {
                    "status": "WAITING_FOR_CLEAN_GPU",
                    "gpu_uuid": uuid,
                    "reason": str(exc),
                    "updated_unix": time.time(),
                },
            )
            sleep(min(10, max(0, deadline - monotonic())))
        else:
            atomic_write_json(
                out / "resource_wait.json",
                {"status": "CLEAN_GPU_ADMITTED", "gpu_uuid": uuid, "updated_unix": time.time()},
            )
            return


if __name__ == "__main__":
    recovery.main()
