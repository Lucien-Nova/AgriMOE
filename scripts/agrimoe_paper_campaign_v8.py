"""Single-controller continuation from completed, stopped paper experiments."""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

from scripts import agrimoe_paper_campaign_v1 as shared
from scripts import agrimoe_paper_campaign_v3 as recovery

TRIAL = "agrimoe_paper_final_20261127_v8"
OLD_ROOT = Path("/home/remote/lichen/code/AgriMoE/.worktrees/paper-queue-timing-20261118")
V2 = OLD_ROOT / "outputs/agrimoe_paper_final_20261118_v2"
V5 = OLD_ROOT / "outputs/agrimoe_paper_final_20261121_v5"
V6 = OLD_ROOT / "outputs/agrimoe_paper_final_20261126_v6"
V7 = shared.ROOT / "outputs/agrimoe_paper_final_20261126_v7"
HANDOFF_JOBS = {"test_26", "test_27", "test_29"}
BUDGET = {**shared.BUDGET, "max_concurrent_jobs": 5, "total_gpu_seconds": 503497}


def prior_receipts():
    """Original executions only: inherited copies never consume GPU time again."""
    receipts = [V2 / "dev_correct/receipt.json"]
    for root in (V2, V5, V6, V7):
        for path in sorted(
            list(root.glob("*/receipt.json")) + list(root.glob("*/interrupted_receipt.json"))
        ):
            if (path.parent / "inheritance.json").exists():
                continue
            receipts.append(path)
    return receipts


def prior_worker_seconds():
    return 361 + sum(shared.d.read(p)["elapsed_seconds"] for p in prior_receipts())


def validate(c, ready=False):
    from scripts.train_agrimoe_lora_scale_v1 import verify_seal

    d = shared.d
    root = shared.validate(c, ready, protocol=sys.modules[__name__])
    spec = c["resume_inheritance"]
    d.require(spec["source_run"] == str(V7), "Pinned failed v7 run")
    d.require(
        d.digest(V7 / "registration.json") == spec["source_registration_sha256"],
        "Original v7 registration",
    )
    d.require(
        d.digest(V7 / "failure.json") == spec["source_failure_sha256"], "Preserved handoff failure"
    )
    d.require(d.read(V7 / "progress.json")["status"] == "FAILED", "Source dispatcher stopped")
    d.require(
        d.read(V7.parent / "agrimoe_paper_final_20261126_setup_v7/controller_receipt.json")[
            "exit_code"
        ]
        == 1,
        "Real source controller exit",
    )
    d.require(
        c["resource_wait_seconds"] == 3600 and not c.get("live_handoff"),
        "No live controller dependency",
    )
    original_v7 = d.read(V7 / "registration.json")
    d.require(
        d.digest(V6 / "registration.json")
        == original_v7["resume_inheritance"]["source_registration_sha256"],
        "Original v6 registration for sealed handoff workers",
    )
    expected = {f.parent.name for f in V7.glob("*/audit.json")} | HANDOFF_JOBS
    d.require(
        set(spec["jobs"]) == expected and len(expected) == 48, "All 48 completed measurements only"
    )
    ledger = c["recovery_accounting"]
    d.require(
        ledger["original_gpu_seconds"] == 1440000
        and ledger["prior_worker_seconds_upper_bound"] == math.ceil(prior_worker_seconds())
        and math.floor(1440000 - prior_worker_seconds()) == BUDGET["total_gpu_seconds"]
        and ledger["receipt_sha256"] == {str(p): d.digest(p) for p in prior_receipts()}
        and ledger["remaining_gpu_seconds"] == BUDGET["total_gpu_seconds"],
        "Complete cumulative receipt ledger",
    )
    for job_id in expected:
        item = spec["jobs"][job_id]
        origin = Path(item["origin"]) / job_id
        d.require(
            origin == (V6 if job_id in HANDOFF_JOBS else V7) / job_id, "Fixed measurement origin"
        )
        seal = verify_seal(origin, "measurement_seal.json")
        receipt_name = "interrupted_receipt.json" if job_id in HANDOFF_JOBS else "receipt.json"
        files = set(seal) | {"measurement_seal.json", receipt_name}
        if job_id not in HANDOFF_JOBS:
            files.add("audit.json")
        d.require(set(item["files"]) == files, "Full original measurement evidence")
        for name, expected_sha in item["files"].items():
            d.require(
                Path(name).name == name and d.digest(origin / name) == expected_sha,
                "Original file binding",
            )
        receipt = d.read(origin / receipt_name)
        d.require(receipt["exit_code"] == 0, "Only actual successful worker exits may be inherited")
        if job_id in HANDOFF_JOBS:
            original = d.read(V7 / "registration.json")
            d.require(
                item["worker"] == original["live_handoff"]["active"][job_id],
                "Original handoff worker identity",
            )
            d.require(receipt["gpu_uuid"] == item["worker"]["gpu_uuid"], "Original worker GPU")
        else:
            d.require(
                receipt["measurement_seal_sha256"] == item["files"]["measurement_seal.json"],
                "Original receipt seal binding",
            )
    return root


def expected_receipt(c, job_id):
    d = shared.d
    spec = c["resume_inheritance"]["jobs"][job_id]
    source = Path(spec["origin"]) / job_id
    if job_id not in HANDOFF_JOBS:
        return d.read(source / "receipt.json")
    original = d.read(source / "interrupted_receipt.json")
    # Preserve the source file verbatim; this explicitly derived receipt adds
    # identity fields from the frozen v7 handoff registration, not a new run.
    return {
        **original,
        "kind": "DERIVED_FROM_ORIGINAL_EXIT0_RECEIPT",
        "pid": spec["worker"]["pid"],
        "config_sha256": d.digest(V6 / "registration.json"),
        "measurement_seal_sha256": spec["files"]["measurement_seal.json"],
        "original_receipt_sha256": spec["files"]["interrupted_receipt.json"],
    }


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
            "current_registration_sha256": d.digest(path),
            "source_registration_sha256": c["resume_inheritance"]["source_registration_sha256"],
            "files": spec["files"],
            "receipt_kind": "DERIVED_FROM_ORIGINAL_EXIT0_RECEIPT"
            if job_id in HANDOFF_JOBS
            else "ORIGINAL_RECEIPT",
            "new_model_requests": 0,
        },
        "Explicit immutable inheritance proof",
    )
    for name, expected_sha in spec["files"].items():
        d.require(d.digest(out / name) == expected_sha, "Inherited original evidence drift")
    d.require(
        d.read(out / "receipt.json") == expected_receipt(c, job_id),
        "Original or explicitly derived receipt drift",
    )
    verify_seal(out, "measurement_seal.json")


def inherit_job(c, path, root, job):
    d = shared.d
    job_id = job["id"]
    spec = c["resume_inheritance"]["jobs"][job_id]
    out = root / job_id
    out.mkdir()
    for name in spec["files"]:
        shutil.copyfile(Path(spec["origin"]) / job_id / name, out / name)
    if job_id in HANDOFF_JOBS:
        shared.durable_json(out / "receipt.json", expected_receipt(c, job_id))
    shared.durable_json(
        out / "inheritance.json",
        {
            "kind": "INHERITED_COMPLETED_MEASUREMENT",
            "job": job_id,
            "origin": spec["origin"],
            "current_registration_sha256": d.digest(path),
            "source_registration_sha256": c["resume_inheritance"]["source_registration_sha256"],
            "files": spec["files"],
            "receipt_kind": "DERIVED_FROM_ORIGINAL_EXIT0_RECEIPT"
            if job_id in HANDOFF_JOBS
            else "ORIGINAL_RECEIPT",
            "new_model_requests": 0,
        },
    )
    verify_inherited_job(c, path, out, job_id)
    receipt = d.read(out / "receipt.json")
    audit = shared.audit_job(c, root, job, receipt)
    if job_id in HANDOFF_JOBS:
        shared.durable_json(out / "audit.json", audit)
    else:
        d.require(audit == d.read(out / "audit.json"), "Original job audit must reproduce")
    return receipt


if __name__ == "__main__":
    recovery.main()
