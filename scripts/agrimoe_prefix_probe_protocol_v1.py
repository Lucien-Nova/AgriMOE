"""Registration and conservative single-worker campaign accounting; no model imports."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "configs/development/agrimoe_update_stability_20261019_v3.json"
REFERENCE_SHA = "bf1efd1288f7297d8aa959e2bfd2a7d3740ee392040bc6ee103f0ef4089e9e6a"
SCHEMA = "agrimoe.prefix_ablation.v1"
CONDITIONS = ("correct", "correct_replay", "zero_visual", "wrong_visual", "no_prefix")
BUDGET = {
    "optimizer_updates": 0,
    "backward_calls": 0,
    "training_stage2_sample_forwards": 0,
    "training_teacher_forced_sample_forwards": 0,
    "pair_evaluation_stage2_sample_forwards": 20,
    "pair_evaluation_teacher_forced_sample_forwards": 40,
    "fresh_generations": 0,
}
PARENT_REPLAY_CE = {
    "correct": 4.075058102607727,
    "zero_visual": 3.832772582769394,
    "wrong_visual": 3.88283209502697,
}
SCOPE = {
    "train_only": True,
    "development_used": False,
    "formal_test_used": False,
    "native_references_read": False,
    "promote": False,
    "claim_sota": False,
}
RESOURCE = {
    "gpu_uuid": "GPU-a680361b-b871-e0f3-0e03-2e317749d1b6",
    "min_free_bytes": 24000 * 1024**2,
    "require_no_compute_apps": False,
    "cuda_allocator_cap_bytes": 20 * 1024**3,
}
ENVELOPE = {
    "approved_by_user": True,
    "max_gpu_wall_hours_total": 4,
    "max_trials_including_control_and_candidate": 8,
    "max_gpu_worker_seconds_per_trial": 1800,
    "max_concurrent_jobs": 1,
    "max_automatic_retries": 0,
    "device_selection": "least_occupied_with_memory_margin",
    "shared": True,
    "allocator_cap_mib": 20480,
    "minimum_free_mib": 24000,
}
SEALED = {
    "registration.json",
    "provenance.json",
    "measurements.json",
    "actual_budget.json",
    "runtime_audit.json",
    "forward_trace.json",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _invalid_constant(value):
    raise ValueError("Nonfinite JSON constant forbidden")


def read(path):
    return json.loads(Path(path).read_text(), parse_constant=_invalid_constant)


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def gpu_uuid(value):
    return (
        isinstance(value, str)
        and re.fullmatch(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", value)
        is not None
    )


def exact(value, expected, label):
    require(
        isinstance(value, dict)
        and value.keys() == expected.keys()
        and all(type(value[k]) is type(v) and value[k] == v for k, v in expected.items()),
        label + " contract differs",
    )


def validate(config, *, ready=False):
    """Metadata only: never stat/hash/load a bound data or model asset."""
    require(isinstance(config, dict) and config.get("schema") == SCHEMA, "Wrong schema")
    expected_keys = {
        "schema",
        "experiment_id",
        "execution_enabled",
        "approved_by_user",
        "authorization_reference",
        "output_dir",
        "budget",
        "scope",
        "resource",
        "timeout_seconds",
        "max_retries",
        "seed",
        "replay_atol",
        "replay_rtol",
        "bindings",
        "source_tree_sha256",
        "controller_plan",
        "parent_replay_ce",
    }
    require(set(config) == expected_keys, "Registration fields differ")
    exact(config["budget"], BUDGET, "Budget")
    exact(config["scope"], SCOPE, "Scope")
    exact(config["parent_replay_ce"], PARENT_REPLAY_CE, "Historical parent replay")
    resource = config["resource"]
    require(
        isinstance(resource, dict) and gpu_uuid(resource.get("gpu_uuid")),
        "Valid registered GPU UUID required",
    )
    exact(resource, {**RESOURCE, "gpu_uuid": resource["gpu_uuid"]}, "Resource")
    for key, expected in (("timeout_seconds", 1800), ("max_retries", 0), ("seed", 20261019)):
        require(type(config[key]) is int and config[key] == expected, "Fixed " + key + " required")
    for key in ("replay_atol", "replay_rtol"):
        require(type(config[key]) is float and config[key] == 1e-5, "Fixed tolerance required")
    require(
        all(type(config[k]) is bool for k in ("execution_enabled", "approved_by_user")),
        "Authorization flags must be booleans",
    )
    require(config["execution_enabled"] == config["approved_by_user"], "Authorization flags differ")
    trial = config["experiment_id"]
    require(
        isinstance(trial, str) and re.fullmatch(r"agrimoe_prefix_probe_[a-z0-9_]+", trial),
        "New dedicated experiment ID required",
    )
    require(config["output_dir"] == "outputs/" + trial, "Dedicated output path required")
    out = (ROOT / config["output_dir"]).resolve()
    require(
        out.parent == ROOT / "outputs" and out == ROOT / config["output_dir"],
        "Output root is symlinked or escaped",
    )
    plan_text = config["controller_plan"]
    require(
        isinstance(plan_text, str)
        and plan_text.startswith("../autoresearch/plans/")
        and Path(plan_text).suffix == ".json",
        "Controller plan path differs",
    )
    plan = (ROOT / plan_text).resolve()
    require(plan.parent == (ROOT.parent / "autoresearch/plans").resolve(), "Plan path escaped")
    require(digest(REFERENCE) == REFERENCE_SHA, "Frozen input registration differs")
    require(
        config["bindings"] == read(REFERENCE)["bindings"], "Only pinned v3 Train inputs allowed"
    )
    require(
        config["source_tree_sha256"] is None or sha(config["source_tree_sha256"]),
        "Invalid source tree SHA256",
    )
    if ready:
        require(
            config["execution_enabled"] is True and config["approved_by_user"] is True,
            "Execution disabled; explicit resource/data approval required",
        )
        require(
            isinstance(config["authorization_reference"], str)
            and config["authorization_reference"].strip(),
            "Missing authorization reference",
        )
        require(sha(config["source_tree_sha256"]), "Source tree must be frozen")
    else:
        require(
            config["authorization_reference"] is None
            or isinstance(config["authorization_reference"], str),
            "Invalid approval reference",
        )
    return out


def authorize(config, config_path):
    """Separate trial/campaign/workflow authorization; v3 approval is never inherited."""
    validate(config, ready=True)
    plan_path = (ROOT / config["controller_plan"]).resolve()
    controller = plan_path.parent.parent
    plan = read(plan_path)
    require(
        plan.get("execution_enabled") is True and plan.get("approved_by_user") is True,
        "Trial plan is not approved",
    )
    require(
        plan.get("experiment_id") == config["experiment_id"]
        and plan.get("runtime_registration_sha256") == digest(config_path),
        "Trial binding differs",
    )
    exact(plan.get("budget"), BUDGET, "Trial budget")
    exact(plan.get("scope"), SCOPE, "Trial scope")
    workflow = read(controller / "workflow.json")
    require(
        str(plan_path.relative_to(controller)) in workflow.get("approved_run_plans", []),
        "Trial absent from approved_run_plans",
    )
    campaign_path = controller / "plans/research_campaign_20261020_v1.json"
    campaign = read(campaign_path)
    require(campaign.get("execution_enabled") is True, "Campaign execution remains disabled")
    exact(campaign.get("proposed_resource_envelope"), ENVELOPE, "Campaign envelope")
    allowed = campaign.get("approved_gpu_uuids")
    require(
        isinstance(allowed, list)
        and bool(allowed)
        and all(gpu_uuid(value) for value in allowed)
        and len(allowed) == len(set(allowed)),
        "Campaign device allowlist invalid",
    )
    require(config["resource"]["gpu_uuid"] in allowed, "Selected GPU not approved in campaign")
    require(
        campaign.get("data_scope", {}).get("sealed_test_native_access") is False,
        "Campaign must keep Test/Native sealed",
    )
    require(
        config["experiment_id"] in campaign.get("approved_trial_ids", []),
        "Exact trial data scope not approved in campaign",
    )
    return controller, plan_path, campaign_path


@contextmanager
def campaign_slot(config, config_sha):
    """Reserve all 1800s, never refund/retry; the inherited lock also covers orphan workers."""
    trial = config["experiment_id"]
    require(
        isinstance(trial, str)
        and re.fullmatch(r"[a-z][a-z0-9_]{1,127}", trial)
        and sha(config_sha),
        "Invalid reservation identity",
    )
    folder = ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261020_v1"
    require(folder.resolve() == folder, "Campaign budget path is symlinked")
    folder.mkdir(parents=True, exist_ok=True)
    lock_path = folder / "run.lock"
    require(not lock_path.is_symlink(), "Symlinked campaign lock")
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another campaign worker holds the lease") from None
        require(
            not (folder / "budget_overrun.json").exists(), "Campaign stopped after budget overrun"
        )
        reservations = sorted(folder.glob("*.reservation.json"))
        total = 0
        for path in reservations:
            require(not path.is_symlink(), "Symlinked reservation")
            old = read(path)
            require(
                type(old.get("reserved_seconds")) is int
                and old["reserved_seconds"] == 1800
                and sha(old.get("config_sha256")),
                "Invalid prior reservation",
            )
            total += old["reserved_seconds"]
        require(len(reservations) < 8 and total + 1800 <= 14400, "Campaign budget exhausted")
        reservation = folder / (trial + ".reservation.json")
        start = time.monotonic()
        write(
            reservation,
            {
                "trial_id": trial,
                "config_sha256": config_sha,
                "reserved_seconds": 1800,
                "launcher_pid": os.getpid(),
                "created_unix": time.time(),
            },
        )
        success = False
        try:
            yield {"fd": lock.fileno(), "reservation": reservation, "deadline": start + 1800}
            success = True
        finally:
            elapsed = time.monotonic() - start
            overrun = not math.isfinite(elapsed) or elapsed > 1800
            write(
                folder / (trial + ".completion.json"),
                {
                    "trial_id": trial,
                    "config_sha256": config_sha,
                    "elapsed_seconds": elapsed,
                    "reserved_seconds": 1800,
                    "launcher_succeeded": success and not overrun,
                },
            )
            if overrun:
                write(folder / "budget_overrun.json", {"trial_id": trial, "stop_campaign": True})
                raise RuntimeError("Campaign wall-time reservation exceeded; stop campaign")
