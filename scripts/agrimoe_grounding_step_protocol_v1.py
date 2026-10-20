"""Fixed one-step crop-CE versus paired-grounding registration; shared campaign ledger."""

from __future__ import annotations

import re
from pathlib import Path

from scripts import agrimoe_prefix_probe_protocol_v1 as shared

ROOT = shared.ROOT
REFERENCE, REFERENCE_SHA = shared.REFERENCE, shared.REFERENCE_SHA
SCHEMA = "agrimoe.grounding_step.v1"
ARMS = ("control", "candidate")
OBJECTIVES = {"control": "crop_ce", "candidate": "species_pair"}
BEFORE = shared.CONDITIONS
AFTER = ("correct", "zero_visual", "wrong_visual", "no_prefix")
BUDGET = {
    "optimizer_updates": 2,
    "backward_calls": 4,
    "training_stage2_sample_forwards": 8,
    "training_teacher_forced_sample_forwards": 16,
    "pair_evaluation_stage2_sample_forwards": 72,
    "pair_evaluation_teacher_forced_sample_forwards": 144,
    "fresh_generations": 0,
}
SCOPE, RESOURCE, ENVELOPE = shared.SCOPE, shared.RESOURCE, shared.ENVELOPE
PARENT_REPLAY_CE = shared.PARENT_REPLAY_CE
read, write, digest = shared.read, shared.write, shared.digest
require, exact, sha, gpu_uuid = shared.require, shared.exact, shared.sha, shared.gpu_uuid
campaign_slot = shared.campaign_slot
SEALED = {
    "registration.json",
    "provenance.json",
    "measurements.json",
    "actual_budget.json",
    "forward_trace.json",
    "updates.json",
    "runtime_audit.json",
    "control.pt",
    "candidate.pt",
    "control_baseline.json",
    "control_baseline_seal.json",
    "candidate_baseline.json",
    "candidate_baseline_seal.json",
}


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
        "learning_rate",
        "objectives",
    }
    require(set(config) == expected_keys, "Registration fields differ")
    exact(config["budget"], BUDGET, "Budget")
    exact(config["objectives"], OBJECTIVES, "Training objective")
    require(
        type(config["learning_rate"]) is float and config["learning_rate"] == 1e-5,
        "Fixed stable learning rate required",
    )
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
        isinstance(trial, str) and re.fullmatch(r"agrimoe_grounding_step_[a-z0-9_]+", trial),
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
