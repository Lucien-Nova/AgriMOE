"""Independent user-approved eight-slot/sixteen-hour envelope; no model imports."""

from __future__ import annotations

import fcntl
import math
import os
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from scripts.agrimoe_prefix_probe_protocol_v1 import digest, read, require, sha, write

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT.parent / "autoresearch/plans/research_campaign_20261024_v6.json"
GPU0_UUID = "GPU-cda6fe81-63da-c256-362d-226bd355b6e1"
ENVELOPE = {
    "approved_by_user": True,
    "max_trials": 8,
    "seconds_per_trial": 7200,
    "total_seconds": 57600,
    "max_concurrent_jobs": 1,
    "automatic_retries": 0,
    "allocator_cap_bytes": 20 * 1024 ** 3,
    "minimum_free_bytes": 24000 * 1024 ** 2,
    "shared": True,
}


def authorize(config, path):
    campaign = read(CAMPAIGN)
    require(campaign.get("campaign_id") == "research_campaign_20261024_v6", "Campaign identity")
    require(campaign.get("execution_enabled") is True, "Campaign closed")
    require(campaign.get("approved_gpu_uuids") == [GPU0_UUID], "GPU0 only")
    require(campaign.get("resource_envelope") == ENVELOPE, "Envelope differs")
    require(campaign.get("test_native_access") is False, "Test/Native must stay sealed")
    require(
        config["experiment_id"] in campaign["approved_trial_ids"], "Unregistered trial"
    )
    require(
        config["resource"]["gpu_uuid"] in campaign["approved_gpu_uuids"],
        "Device unapproved",
    )
    if config["experiment_id"] != campaign["first_trial_id"]:
        require(campaign.get("continuation_authorized_by_user") is True, "Continuation not explicitly authorized")
    plan = (ROOT / config["controller_plan"]).resolve()
    require(plan.parent == CAMPAIGN.parent, "Plan escaped")
    trial = read(plan)
    require(
        trial.get("execution_enabled") is True
        and trial.get("runtime_registration_sha256") == digest(path)
        and trial.get("experiment_id") == config["experiment_id"],
        "Trial binding differs",
    )
    return plan


def folder():
    return ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261024_v6"


def lock_paths():
    """Exclude historical workers without reading or changing their receipts."""
    old_campaigns = (
        "research_campaign_20261020_v1", "research_campaign_20261021_v1",
        "research_campaign_20261022_v1", "research_campaign_20261022_v2",
        "research_campaign_20261022_v3", "research_campaign_20261022_v4",
        "research_campaign_20261022_v5",
    )
    return [ROOT / "outputs" / ("agrimoe_campaign_budget_" + name) / "run.lock"
            for name in old_campaigns] + [folder() / "run.lock"]


@contextmanager
def reserve(config, config_sha):
    require(sha(config_sha), "Invalid config hash")
    trial = config["experiment_id"]
    import re

    require(re.fullmatch(r"agrimoe_[a-z0-9_]+", trial) is not None, "Invalid trial")
    target = folder()
    require(target.resolve() == target, "Ledger symlink")
    target.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        fds = []
        for lock_path in lock_paths():
            require(not lock_path.is_symlink(), "Lock symlink")
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(lock_path.open("a+"))
            fds.append(lock.fileno())
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another research worker holds the lease") from None
        require(not (target / "budget_overrun.json").exists(), "Campaign overrun")
        previous = list(target.glob("*.reservation.json"))
        for entry in previous:
            require(not entry.is_symlink(), "Reservation symlink")
            value = read(entry)
            require(
                type(value.get("reserved_seconds")) is int
                and value["reserved_seconds"] == 7200
                and sha(value.get("config_sha256")),
                "Invalid reservation",
            )
        require(len(previous) < 8, "New campaign budget exhausted")
        receipt = target / (trial + ".reservation.json")
        write(
            receipt,
            {
                "trial_id": trial,
                "config_sha256": config_sha,
                "reserved_seconds": 7200,
                "launcher_pid": os.getpid(),
                "created_unix": time.time(),
            },
        )
        start, success = time.monotonic(), False
        try:
            yield {"fds": tuple(fds), "reservation": receipt, "deadline": start + 7200}
            success = True
        finally:
            elapsed = time.monotonic() - start
            overrun = not math.isfinite(elapsed) or elapsed > 7200
            write(
                target / (trial + ".completion.json"),
                {
                    "trial_id": trial,
                    "config_sha256": config_sha,
                    "reserved_seconds": 7200,
                    "elapsed_seconds": elapsed,
                    "launcher_succeeded": success and not overrun,
                },
            )
            if overrun:
                write(
                    target / "budget_overrun.json",
                    {"trial_id": trial, "stop_campaign": True},
                )
                raise RuntimeError("Campaign reservation overrun")
