"""Fixed Train64 one-pass residual-vs-parent training and probe generation contract."""

from __future__ import annotations

import re

from scripts import agrimoe_prefix_probe_protocol_v1 as shared

ROOT = shared.ROOT
SCHEMA = "agrimoe.mean_residual_train64.v1"
ARMS = ("control", "candidate")
BUDGET = {
    "optimizer_updates": 32,
    "backward_calls": 128,
    "stage2_sample_forwards": 388,
    "teacher_lm_sample_forwards": 296,
    "generation_requests": 112,
    "generation_lm_sample_forwards_max": 10752,
}
TRAINING = {
    "train_rows": 64,
    "probe_rows": 16,
    "updates_per_arm": 16,
    "micro_batch": 1,
    "accumulation": 4,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "clip": 1.0,
    "seed": 20261020,
    "stream": "original_pack_train_order",
    "objective": "sample_balanced_full_answer_ce",
    "checkpoint": "fixed_final_16",
}
GENERATION = {"max_new_tokens": 96, "min_new_tokens": 2, "do_sample": False, "batch_size": 1}
SCOPE = {
    "train_derived_only": True,
    "probe_unseen_to_parent": False,
    "test_native_access": False,
    "promote": False,
    "claim_sota": False,
}
read, write, digest, require = shared.read, shared.write, shared.digest, shared.require
SEALED = {
    "registration.json",
    "provenance.json",
    "private_raw_generations.json",
    "private_references.json",
    "private_teacher_losses.json",
    "private_step_reports.json",
    "request_trace.json",
    "runtime_audit.json",
    "actual_budget.json",
    "control.pt",
    "candidate.pt",
    "sentinel.json",
    "sentinel_seal.json",
}
EXTRA_NAME = "cached_visual_prefix_residual.projection.weight"


def validate(config, ready=False):
    require(isinstance(config, dict) and config.get("schema") == SCHEMA, "Wrong schema")
    keys = {
        "schema",
        "experiment_id",
        "execution_enabled",
        "approved_by_user",
        "authorization_reference",
        "output_dir",
        "bindings",
        "source_tree_sha256",
        "controller_plan",
        "scope",
        "budget",
        "training",
        "generation",
        "resource",
        "timeout_seconds",
    }
    require(set(config) == keys, "Registration fields differ")
    for key, expected in (
        ("scope", SCOPE),
        ("budget", BUDGET),
        ("training", TRAINING),
        ("generation", GENERATION),
    ):
        shared.exact(config[key], expected, key)
    require(
        type(config["timeout_seconds"]) is int and config["timeout_seconds"] == 1800,
        "Fixed watchdog required",
    )
    resource = config["resource"]
    require(
        isinstance(resource, dict) and shared.gpu_uuid(resource.get("gpu_uuid")), "Invalid GPU UUID"
    )
    shared.exact(resource, {**shared.RESOURCE, "gpu_uuid": resource["gpu_uuid"]}, "Resource")
    require(
        digest(shared.REFERENCE) == shared.REFERENCE_SHA
        and config["bindings"] == read(shared.REFERENCE)["bindings"],
        "Only pinned input assets allowed",
    )
    trial = config["experiment_id"]
    require(
        isinstance(trial, str) and re.fullmatch(r"agrimoe_mean_residual_[a-z0-9_]+", trial),
        "New trial ID required",
    )
    require(config["output_dir"] == "outputs/" + trial, "Output differs")
    out = ROOT / config["output_dir"]
    require(out.resolve() == out and out.parent == ROOT / "outputs", "Output symlink/escape")
    plan = (ROOT / config["controller_plan"]).resolve()
    require(plan.parent == (ROOT.parent / "autoresearch/plans").resolve(), "Plan escaped")
    require(
        type(config["execution_enabled"]) is bool
        and type(config["approved_by_user"]) is bool
        and config["execution_enabled"] == config["approved_by_user"],
        "Invalid approval flags",
    )
    require(
        config["source_tree_sha256"] is None or shared.sha(config["source_tree_sha256"]),
        "Invalid source SHA",
    )
    if ready:
        require(
            config["execution_enabled"] is True
            and config["approved_by_user"] is True
            and isinstance(config["authorization_reference"], str)
            and bool(config["authorization_reference"].strip()),
            "Execution not approved",
        )
        require(shared.sha(config["source_tree_sha256"]), "Freeze source before execution")
    return out


def authorize(config, path):
    validate(config, True)
    plan = (ROOT / config["controller_plan"]).resolve()
    ctrl = plan.parent.parent
    trial = read(plan)
    campaign = ctrl / "plans/research_campaign_20261020_v1.json"
    camp = read(campaign)
    require(
        trial.get("execution_enabled") is True
        and trial.get("approved_by_user") is True
        and trial.get("experiment_id") == config["experiment_id"]
        and trial.get("runtime_registration_sha256") == digest(path),
        "Trial authorization differs",
    )
    shared.exact(trial.get("budget"), BUDGET, "Trial budget")
    shared.exact(trial.get("scope"), SCOPE, "Trial scope")
    require(
        camp.get("execution_enabled") is True
        and config["experiment_id"] in camp.get("approved_trial_ids", []),
        "Campaign trial absent",
    )
    shared.exact(camp["proposed_resource_envelope"], shared.ENVELOPE, "Campaign caps")
    require(
        config["resource"]["gpu_uuid"] in camp.get("approved_gpu_uuids", [])
        and camp["data_scope"]["sealed_test_native_access"] is False,
        "Device/data authorization differs",
    )
    require(
        str(plan.relative_to(ctrl)) in read(ctrl / "workflow.json")["approved_run_plans"],
        "Trial not approved in workflow",
    )
    return ctrl, plan, campaign
