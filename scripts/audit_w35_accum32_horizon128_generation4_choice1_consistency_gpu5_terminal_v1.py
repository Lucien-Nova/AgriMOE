"""CPU-only terminal audit for the completed GPU5 generation-4/choice-1 run."""

# Long immutable paths and generated Markdown rows are intentionally kept whole.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CONFIG = "configs/formal_comparisons/stage3/w35_accum32_horizon128_generation4_choice1_consistency_gpu5_v1.json"
TRAIN_CONFIG_SHA = "3945828afdb5b0fe47ddb59dc235d983d5a0f4d494157cfb7d4626ec86e90439"
TRAIN_OUT = "outputs/w35_accum32_horizon128_generation4_choice1_consistency_gpu5_20260914_v1"
AUDIT_OUT = "outputs/w35_accum32_horizon128_generation4_choice1_consistency_gpu5_terminal_audit_20260914_v1"
ARM = "accumulation_32_horizon128_generation4_choice1_consistency"
ACCUMULATION = 32
BOUNDARIES = (2, 4)
ROLES = ("bridge", "expert_adapter", "lora", "residual", "w25_summary_adapter")
CE_KEYS = ("gold_ce", "content_ce", "eos_ce", "first_token_ce")
TENSOR_COUNT = 393
PARAMETER_COUNT = 7_217_071
SOURCE_MODE_WEIGHTS = {
    "generation": 1.0,
    "short": 1.5,
    "choice": 1.5,
    "numeric": 1.25,
    "numeric_range": 1.25,
}
MODE_WEIGHTS = {**SOURCE_MODE_WEIGHTS, "generation": 1.5}
CONSISTENCY_WEIGHTS = {"generation": 4.0, "choice": 1.0}
ZERO = {
    "new_model_forwards": 0,
    "parameter_updates": 0,
    "development_forwards": 0,
    "test_forwards": 0,
}
SCOPES = {
    "snapshot": "Train-only generation-choice-consistency treatment; not deployable",
    "best": "Historical-Train monitor selected horizon128 replication; not deployable",
    "final": "Train-only horizon128 final state, not deployable",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(value, expected, label):
    for key, wanted in expected.items():
        require(
            key in value and type(value[key]) is type(wanted) and value[key] == wanted,
            f"{label}: {key}",
        )


def number(value, label, low=0.0, high=math.inf):
    require(
        type(value) in (int, float) and math.isfinite(value) and low <= value <= high,
        f"Invalid numeric evidence: {label}",
    )
    return value


def close(left, right, label, *, rtol=2e-5, atol=1e-9):
    number(left, label, -math.inf)
    number(right, label, -math.inf)
    require(math.isclose(left, right, rel_tol=rtol, abs_tol=atol), f"Numeric mismatch: {label}")


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def path_at(value):
    path = Path(value)
    path = path if path.is_absolute() else ROOT / path
    require(path.resolve() == Path(os.path.abspath(path)), f"Symlink path forbidden: {path}")
    return path.resolve()


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def decode_json(data):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")

    return json.loads(data, object_pairs_hook=no_duplicates, parse_constant=invalid)


class Inputs:
    def __init__(self):
        self.artifacts = {}

    def record(self, path, digest, expected=None):
        require(expected is None or digest == expected, f"SHA mismatch: {path}")
        key = str(path)
        previous = self.artifacts.get(key)
        require(previous is None or previous["sha256"] == digest, f"Input changed: {path}")
        self.artifacts[key] = {
            "path": key,
            "sha256": digest,
            "binding": "registered" if expected else "terminal_observation",
        }

    def read(self, path, expected=None):
        path = path_at(path)
        payload = path.read_bytes()
        self.record(path, hashlib.sha256(payload).hexdigest(), expected)
        return payload

    def bind(self, entry):
        require(set(entry) == {"path", "sha256"}, "Artifact binding requires path and sha256")
        require(re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is not None, "Invalid SHA")
        path = path_at(entry["path"])
        self.record(path, file_digest(path), entry["sha256"])
        return path

    def json(self, path, expected=None):
        return decode_json(self.read(path, expected))

    def bound_json(self, entry):
        path = self.bind(entry)
        return self.json(path, entry["sha256"])

    def lines(self, path):
        lines = self.read(path).splitlines()
        require(bool(lines) and all(lines), f"Empty JSONL: {path}")
        return [decode_json(line) for line in lines]

    def tensors(self, path, torch, expected=None):
        return torch.load(io.BytesIO(self.read(path, expected)), map_location="cpu", weights_only=True)

    def recheck(self):
        for artifact in self.artifacts.values():
            require(
                file_digest(path_at(artifact["path"])) == artifact["sha256"],
                f"Input changed before publication: {artifact['path']}",
            )


def process_running(pid, start_ticks, proc=Path("/proc")):
    require(type(pid) is int and pid > 0 and str(start_ticks).isdigit(), "Invalid process identity")
    try:
        stat = (proc / str(pid) / "stat").read_text()
    except FileNotFoundError:
        return False
    parts = stat[stat.rindex(")") + 2 :].split()
    require(len(parts) >= 20, "Malformed process stat")
    return parts[19] == str(start_ticks) and parts[0] not in ("Z", "X", "x")


def wait_for_exit(launch, wait, *, running=process_running, sleep=time.sleep):
    runner = launch["queue"]
    while running(runner["pid"], runner["start_ticks"]):
        if not wait:
            raise RuntimeError("Bound training process is active; terminal reads forbidden")
        sleep(5)


def load_registration(inputs, path, digest):
    registration = inputs.bound_json({"path": str(path), "sha256": digest})
    fixed = {
        "schema_version": 1,
        "status": "W35_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_GPU5_TERMINAL_AUDIT_REGISTERED",
        "scope": "Train-only",
        "automatic_promotion": False,
        "output": AUDIT_OUT,
        **ZERO,
    }
    require(
        set(registration)
        == set(fixed)
        | {
            "training_config",
            "training_completion",
            "training_state",
            "training_identity",
            "implementation",
        },
        "Unknown or missing registration fields",
    )
    fields(registration, fixed, "Registration")
    require(path_at(registration["training_config"]["path"]) == ROOT / TRAIN_CONFIG, "Config path")
    require(registration["training_config"]["sha256"] == TRAIN_CONFIG_SHA, "Config SHA")
    config = inputs.bound_json(registration["training_config"])
    completion_path = ROOT / TRAIN_OUT / "completion.json"
    require(path_at(registration["training_completion"]["path"]) == completion_path, "Completion path")
    inputs.bind(registration["training_completion"])
    state_path = ROOT / TRAIN_OUT / "state.json"
    require(path_at(registration["training_state"]["path"]) == state_path, "State path")
    inputs.bind(registration["training_state"])
    identity_path = ROOT / TRAIN_OUT / "identity.json"
    require(path_at(registration["training_identity"]["path"]) == identity_path, "Identity path")
    inputs.bind(registration["training_identity"])
    required = {
        Path(__file__).resolve(),
        ROOT / "tests/test_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_terminal_v1.py",
    }
    actual = [inputs.bind(entry) for entry in registration["implementation"]]
    require(len(actual) == len(required) and set(actual) == required, "Audit implementation closure")
    return registration, config


def role_of(name):
    if name.startswith("decoder_visual_summary_adapter."):
        return "w25_summary_adapter"
    if name.startswith(
        (
            "stage2_model.",
            "visual_to_language.",
            "predicted_concept_residual.",
            "predicted_concept_prefix.",
        )
    ):
        return "bridge"
    if ".lora_" in name:
        return "lora"
    if ".mlp.base_ffn.specialists." in name and ".adapter." in name:
        return "expert_adapter"
    if (
        ".mlp.visual_projection." in name
        or ".mlp.task_gate." in name
        or name.endswith(".mlp.gate_logit")
    ):
        return "residual"
    raise ValueError(f"Unknown trainable role: {name}")


def guard_schema(before, phase):
    fields(phase, {"router_locked": True, "top_decoder_layers": []}, "Frozen phase")
    require(set(phase["roles"]) == set(ROLES), "Five trainable roles required")
    parameters = before["parameters"]
    require(len({item["object_id"] for item in parameters.values()}) == len(parameters), "Aliased parameter")
    schema = {}
    grouped = {role: [] for role in ROLES}
    for name, spec in parameters.items():
        if spec["requires_grad"]:
            require(spec["dtype"] == "torch.float32", "Trainable tensor is not FP32")
            require(isinstance(spec["shape"], list), "Invalid shape")
            schema[name] = spec["shape"]
            grouped[role_of(name)].append(name)
    require(len(schema) == TENSOR_COUNT, "Trainable tensor count")
    require(sum(math.prod(shape) for shape in schema.values()) == PARAMETER_COUNT, "Parameter count")
    require(set(before["frozen_value_sha256"]) == set(parameters) - set(schema), "Frozen roster")
    require(before["router_flags"].get("__moe_controller.router_locked") is True, "Router unlocked")
    noise = {key: value for key, value in before["router_flags"].items() if key.endswith("active_noise")}
    require(bool(noise) and all(value == 0 for value in noise.values()), "Router noise enabled")
    for role, names in grouped.items():
        require(bool(names), f"Empty role: {role}")
        require(phase["trainable_tensors"][role] == len(names), "Role tensor count")
        require(
            phase["trainable_parameters"][role] == sum(math.prod(schema[name]) for name in names),
            "Role parameter count",
        )
        require(
            hashlib.sha256("\n".join(names).encode()).hexdigest()
            == phase["trainable_names_sha256"][role],
            "Role roster SHA",
        )
    return schema


def compare_guard(before, after):
    for key in ("parameters", "frozen_value_sha256", "persistent_buffer_sha256", "router_flags"):
        require(before[key] == after[key], f"Frozen guard changed: {key}")
    changed = sorted(
        key
        for key in set(before["nonpersistent_buffer_sha256"])
        | set(after["nonpersistent_buffer_sha256"])
        if before["nonpersistent_buffer_sha256"].get(key)
        != after["nonpersistent_buffer_sha256"].get(key)
    )
    require(after["changed_nonpersistent_buffers"] == changed, "Cache change accounting")


def validate_state(state, schema, torch):
    require(isinstance(state, dict) and set(state) == set(schema), "Checkpoint tensor roster")
    for name, tensor in state.items():
        require(
            isinstance(tensor, torch.Tensor)
            and tensor.device.type == "cpu"
            and tensor.dtype == torch.float32
            and list(tensor.shape) == schema[name]
            and not tensor.is_sparse
            and bool(torch.isfinite(tensor).all()),
            f"Invalid checkpoint tensor: {name}",
        )


def state_digest(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().contiguous()
        digest.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def checkpoint(inputs, path, step, kind, parent, schema, torch, expected=None):
    payload = inputs.tensors(path, torch, expected)
    fields(
        payload,
        {
            "format_version": 1,
            "scope": SCOPES[kind],
            "config_sha256": TRAIN_CONFIG_SHA,
            "parent": parent,
            "arm": ARM,
            "optimizer_updates": step,
            "sample_exposures": step * ACCUMULATION,
        },
        "Checkpoint header",
    )
    validate_state(payload["model_state"], schema, torch)
    return payload["model_state"]


def ce_report(report, identities=None, expected_count=332):
    rows = report["rows"]
    require(report["count"] == len(rows) == expected_count, "Incomplete CE cohort")
    identity = [
        {key: row[key] for key in ("sample_id", "dataset", "task_category", "answer_mode")}
        for row in rows
    ]
    require(len({row["sample_id"] for row in rows}) == len(rows), "Duplicate CE sample")
    require(identities is None or identity == identities, "CE identity/order changed")
    groups = defaultdict(list)
    for row in rows:
        for key in CE_KEYS:
            number(row[key], f"CE {key}")
        groups[f"{row['dataset']}::{row['task_category']}::{row['answer_mode']}"].append(row)
    require(set(groups) == set(report["by_task_mode"]), "CE groups changed")
    for key in CE_KEYS:
        close(report["means"][key], sum(row[key] for row in rows) / len(rows), key, rtol=1e-12)
        for group, members in groups.items():
            close(
                report["by_task_mode"][group][key],
                sum(row[key] for row in members) / len(members),
                f"{group}:{key}",
                rtol=1e-12,
            )
    return identity


def load_policy(inputs, config):
    path = ROOT / "scripts/w35_controlled_alignment.py"
    entry = next(item for item in config["implementation"] if path_at(item["path"]) == path)
    source = inputs.read(path, entry["sha256"])
    module = ModuleType("_bound_w35_horizon_policy")
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def replay_history(before, reports, history, summary, policy, helper):
    baseline = best = helper.monitor_metrics(before)
    best_step, stale = 0, 0
    for step, event in zip(BOUNDARIES, history):
        current = helper.monitor_metrics(reports[step])
        decision = helper.early_stop_decision(baseline, best, current, stale, policy)
        if decision["improved"]:
            best, best_step = current, step
        fields(
            event,
            {
                "step": step,
                "exposures": step * ACCUMULATION,
                "metrics": current,
                "best_step": best_step,
                **decision,
            },
            "CE decision replay",
        )
        stale = decision["stale_evaluations"]
        require(not decision["stop"] or step == BOUNDARIES[-1], "Training continued after stop")
    expected_stop_reason = (
        history[-1]["reason"] if history[-1]["stop"] else "budget_or_unique_coverage_exhausted"
    )
    fields(
        summary,
        {
            "best_step": best_step,
            "best_exposures": best_step * ACCUMULATION,
            "best_monitor_metrics": best,
            "stop_reason": expected_stop_reason,
        },
        "Terminal CE selection",
    )
    require(
        summary["monitor_history"]
        == [{"step": 0, "exposures": 0, "metrics": baseline, "parent_reference": True}, *history],
        "Result/history mismatch",
    )
    return best_step


def validate_training_rows(rows, plan, phase, rates, mode_weights=MODE_WEIGHTS):
    require(len(rows) == 4, "Exactly four optimizer rows required")
    clipped = 0
    max_gradient = dict.fromkeys(ROLES, 0.0)
    candidate_calls = 0
    for step, row in enumerate(rows, 1):
        fields(
            row,
            {"step": step, "learning_rates": rates, "paired_update_cosine_at_registered_steps": None},
            "Training row",
        )
        samples = row["samples"]
        expected = plan["ordered_sample_ids"][(step - 1) * 32 : step * 32]
        require(len(samples) == 32 and [item["sample_id"] for item in samples] == expected, "Micro order")
        close(
            row["optimized_mean_loss"],
            sum(item["optimized_total"] for item in samples) / 32,
            "Optimized mean",
            rtol=1e-12,
        )
        for item in samples:
            mode = item["answer_mode"]
            require(mode in mode_weights, "Unregistered answer mode in training row")
            close(item["source_mode_weight"], SOURCE_MODE_WEIGHTS[mode], "Source mode weight")
            close(item["mode_weight"], mode_weights[mode], "Treatment mode weight")
            number(item["parent_token_kl"], "Parent token KL")
            consistency_weight = CONSISTENCY_WEIGHTS.get(mode, 0.0)
            close(
                item["parent_consistency_weight"],
                consistency_weight,
                "Parent consistency weight",
            )
            require(
                item["parent_consistency_enabled_modes"] == ["choice", "generation"],
                "Parent consistency mode audit changed",
            )
            require(
                item["parent_consistency_weights"] == CONSISTENCY_WEIGHTS,
                "Parent consistency weight map changed",
            )
            close(
                item["optimized_total_before_consistency"]
                + item["parent_consistency_contribution"],
                item["optimized_total"],
                "Consistency objective",
            )
            if mode in ("generation", "choice"):
                close(
                    item["parent_consistency_contribution"],
                    consistency_weight * item["parent_token_kl"],
                    "Generation/choice consistency contribution",
                )
            else:
                close(item["parent_token_kl"], 0.0, "Unregistered-mode parent token KL")
                close(
                    item["parent_consistency_contribution"],
                    0.0,
                    "Unregistered-mode consistency contribution",
                )
        candidate_calls += sum(int(item["used_candidate_ranking"]) for item in samples)
        clip = row["clipping_audit"]
        fields(clip, {"arm": ARM, "global_budget": 1.0}, "Clip audit")
        for key in ("before", "after", "caps", "coefficients", "missing_grad_tensors", "zero_grad_tensors"):
            require(set(clip[key]) == set(ROLES), f"Clip role coverage: {key}")
        require(set(row["role_gradient_norms_before_clip"]) == set(ROLES), "Gradient roles")
        total = math.sqrt(sum(number(value, "Gradient") ** 2 for value in clip["before"].values()))
        close(row["total_grad_norm_before_clip"], total, "Total gradient")
        coefficient = min(1.0, 1.0 / (total + 1e-6))
        for role in ROLES:
            close(clip["before"][role], row["role_gradient_norms_before_clip"][role], "Gradient audit")
            close(clip["coefficients"][role], coefficient, "Clip coefficient")
            close(clip["after"][role], clip["before"][role] * coefficient, "Clipped role")
            require(clip["caps"][role] is None, "Per-role cap unexpectedly enabled")
            max_gradient[role] = max(max_gradient[role], clip["before"][role])
        close(clip["total_after"], math.sqrt(sum(value**2 for value in clip["after"].values())), "Postclip")
        require(clip["total_after"] <= 1.00001, "Global clipping budget exceeded")
        require(row["clip_applied"] is clip["any_clipped"] is (coefficient < 1), "Clip flag")
        clipped += int(row["clip_applied"])
        require(set(row["actual_parameter_update"]) == set(row["adam_moments"]) == set(ROLES), "Update roles")
        for role in ROLES:
            update = row["actual_parameter_update"][role]
            number(update["delta_l2"], "Update delta")
            require(update["delta_l2"] > 0, "Role did not update")
            moment = row["adam_moments"][role]
            require(moment["steps"] == [step], "Adam step drift")
            require(0 < moment["state_parameter_count"] <= phase["trainable_parameters"][role], "Adam coverage")
    require(all(value > 0 for value in max_gradient.values()), "A role received no gradient")
    return {"clipped_updates": clipped, "candidate_score_calls": candidate_calls}


def audit_terminal(inputs, config):
    import torch

    fields(
        config,
        {
            "status": "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_REGISTERED",
            "source_partition": "train",
            "test_allowed": False,
            "development_forwards": 0,
            "arms": [ARM],
            "accumulations": {ARM: 32},
            "exposure_cap": 128,
            "evaluation_exposures": [64, 128],
            "maximum_optimizer_updates": 4,
            "automatic_model_replacement": False,
            "generated_output_promotion": False,
            "scientific_variable": "generation_parent_token_logit_consistency_weight:1.0_to_4.0",
            "parent_teacher_sample_counts": {"generation": 59, "choice": 10},
            "answer_mode_weights": MODE_WEIGHTS,
            "output": TRAIN_OUT,
        },
        "Training config",
    )
    fields(
        config["answer_parent_consistency"],
        {
            "enabled_modes": ["generation", "choice"],
            "teacher": "fresh_frozen_parent_before_any_optimizer_update",
            "distribution": "top32_plus_gold_plus_residual_mass",
            "top_k": 32,
            "mode_weights": CONSISTENCY_WEIGHTS,
            "temperature": 1.0,
            "answer_positions": "content_plus_terminal_eos",
            "teacher_targets_detached": True,
        },
        "Parent consistency config",
    )
    require(
        config["fresh_replication"]["loads_failed_generation_choice_delta"] is False,
        "Previous treatment delta reuse",
    )
    for entry in config["implementation"]:
        inputs.bind(entry)
    helper = load_policy(inputs, config)
    out = ROOT / TRAIN_OUT
    state = inputs.json(out / "state.json")
    fields(
        state,
        {
            "phase": "COMPLETED",
            "config_sha256": TRAIN_CONFIG_SHA,
            "optimizer_updates": 4,
            "development_forwards": 0,
            "test_forwards": 0,
        },
        "Terminal state",
    )
    completion = inputs.json(out / "completion.json")
    fields(
        completion,
        {
            "status": "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_COMPLETED",
            "config_sha256": TRAIN_CONFIG_SHA,
            "optimizer_updates": 4,
            "development_forwards": 0,
            "test_forwards": 0,
        },
        "Completion",
    )
    result = inputs.json(out / "result.json", completion["result_sha256"])
    fields(
        result,
        {
            "status": "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_COMPLETED",
            "config_sha256": TRAIN_CONFIG_SHA,
            "optimizer_updates": 4,
            "common_exposures": [64, 128],
            "development_forwards": 0,
            "test_forwards": 0,
            "automatic_model_replacement": False,
        },
        "Result",
    )
    require(set(result["arms"]) == {ARM}, "Single arm required")
    summary = result["arms"][ARM]
    fields(
        summary,
        {
            "accumulation": 32,
            "optimizer_updates": 4,
            "sample_exposures": 128,
            "engineering_checks_passed": True,
        },
        "Arm summary",
    )
    require(type(summary["monitor_candidate_available"]) is bool, "Candidate availability type")
    fields(summary["checks"], dict.fromkeys(
        (
            "all_modes_exercised",
            "all_roles_received_gradient",
            "all_roles_updated",
            "frozen_parameters_unchanged",
            "persistent_buffers_unchanged",
        ),
        True,
    ), "Engineering checks")

    preflight_dir = path_at(config["audit_output"])
    preflight_state = inputs.json(preflight_dir / "state.json")
    fields(preflight_state, {"phase": "CPU_PREFLIGHT_PASS", "config_sha256": TRAIN_CONFIG_SHA}, "Preflight")
    preflight = inputs.json(preflight_dir / "audit.json", preflight_state["audit_sha256"])
    fields(
        preflight,
        {
            "status": "ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_CPU_PREFLIGHT_PASS",
            "config_sha256": TRAIN_CONFIG_SHA,
            "counts": {"fit": 1449, "monitor": 332, "fit_probe": 52},
            "group_overlap": 0,
            "model_forwards": 0,
            "parameter_updates": 0,
        },
        "Preflight audit",
    )
    inputs.bind({"path": str(preflight_dir / "small_train_pack.pt"), "sha256": preflight["small_pack_sha256"]})
    identity = inputs.json(out / "identity.json")
    fields(identity, {"config_sha256": TRAIN_CONFIG_SHA, "small_pack_sha256": preflight["small_pack_sha256"]}, "Identity")
    parent = identity["parent"]
    inputs.bind(parent)
    parent_payload = inputs.tensors(parent["path"], torch, parent["sha256"])

    grouping = inputs.bound_json(config["batch_grouping_plan"])["profiles"]["32"]
    source_ids = [sample for batch in grouping["batches"] for sample in batch["sample_ids"]]
    require(len(source_ids) == 320 and grouping["updates_at_cap"] == 10, "Source grouping evidence")
    plan = inputs.json(out / f"{ARM}_exposure_plan.json")
    expected_plan = {
        "accumulation": 32,
        "optimizer_update_budget": 4,
        "ordered_sample_ids": source_ids[:128],
        "checkpoints": [{"exposures": 64, "step": 2}, {"exposures": 128, "step": 4}],
    }
    require(plan == preflight["exposure_schedules"][ARM] == expected_plan, "Exposure plan drift")

    phase = inputs.json(out / f"{ARM}_model_audit.json")["phase"]
    require(phase["roles"] == config["train_phase"]["train_roles"], "Role order changed")
    before_guard = inputs.json(out / f"{ARM}_frozen_value_guard_before.json")
    schema = guard_schema(before_guard, phase)
    snapshots = inputs.json(out / f"{ARM}_snapshots.json")
    require(snapshots == summary["snapshots"], "Snapshot/result mismatch")
    require([item["step"] for item in snapshots] == [0, 2, 4], "Snapshot boundaries")
    states = {}
    checkpoint_entries = {}
    for snapshot in snapshots:
        step = snapshot["step"]
        path = out / f"{ARM}_step_{step:04d}_delta.pt"
        require(path_at(snapshot["path"]) == path, "Snapshot path")
        fields(snapshot, {"exposures": step * 32, "trainable_dtypes": ["torch.float32"]}, "Snapshot")
        compare_guard(before_guard, inputs.json(out / f"{ARM}_frozen_value_guard_step_{step:04d}.json"))
        state_tensors = checkpoint(inputs, path, step, "snapshot", parent, schema, torch, snapshot["sha256"])
        states[step] = state_digest(state_tensors)
        checkpoint_entries[step] = {"path": str(path), "sha256": snapshot["sha256"]}
        if step == 0:
            require(set(schema) <= set(parent_payload["model_state"]), "Parent tensor coverage")
            for name, tensor in state_tensors.items():
                require(torch.equal(parent_payload["model_state"][name].float(), tensor), "Fresh parent mismatch")
    require(states[0] != states[4], "Training did not change weight identity")
    compare_guard(before_guard, inputs.json(out / f"{ARM}_frozen_value_guard_after.json"))

    final_tensors = checkpoint(
        inputs, out / f"{ARM}_diagnostic_delta.pt", 4, "final", parent, schema, torch
    )
    require(state_digest(final_tensors) == states[4], "Final differs from step4")

    historical = inputs.bound_json(config["historical_baseline_monitor"])
    monitor_identity = ce_report(historical)
    before = inputs.json(out / f"{ARM}_monitor_before.json")
    require(before == historical, "Parent monitor did not replay")
    reports = {}
    for step in BOUNDARIES:
        report = inputs.json(out / f"{ARM}_monitor_step_{step:04d}.json")
        ce_report(report, monitor_identity)
        reports[step] = report
    require(inputs.json(out / f"{ARM}_monitor_after.json") == reports[4], "After monitor differs")
    history = inputs.lines(out / f"{ARM}_monitor_history.jsonl")
    require(len(history) == 2, "Two monitor decisions required")
    for event in history:
        require(event["snapshot"] == next(item for item in snapshots if item["step"] == event["step"]), "Decision snapshot")
    best = replay_history(before, reports, history, summary, config["early_stopping"], helper)
    require(best in (0, 2, 4), "CE best is outside registered boundaries")
    require(
        summary["monitor_candidate_available"] is (best > 0 and summary["engineering_checks_passed"]),
        "Candidate availability differs from CE selection",
    )
    best_path = out / f"{ARM}_best_monitor_delta.pt"
    if best > 0:
        best_tensors = checkpoint(inputs, best_path, best, "best", parent, schema, torch)
        require(state_digest(best_tensors) == states[best], "Best checkpoint differs from CE best")
        require(path_at(summary["best_checkpoint"]) == best_path, "Best path")
    else:
        require(summary["best_checkpoint"] is None and not best_path.exists(), "Step0 must have no copied candidate")

    fit_before = inputs.json(out / f"{ARM}_fit_probe_before.json")
    fit_identity = ce_report(fit_before, expected_count=52)
    fit_after = inputs.json(out / f"{ARM}_fit_probe_after.json")
    ce_report(fit_after, fit_identity, expected_count=52)
    precision = inputs.json(out / "precision_audit.json")
    fields(
        precision,
        {
            "optimizer": "AdamW",
            "autocast": "bfloat16",
            "adamw_betas": [0.9, 0.999],
            "adamw_eps": 1e-8,
            "clipping": config["clipping"],
        },
        "Precision",
    )
    rows = inputs.lines(out / f"{ARM}_training.jsonl")
    training_audit = validate_training_rows(
        rows, plan, phase, config["conservative_learning_rates"], config["answer_mode_weights"]
    )
    teacher = inputs.json(out / f"{ARM}_parent_teacher_manifest.json")
    teacher_rows = [
        {"sample_id": sample["sample_id"], "answer_mode": sample["answer_mode"]}
        for row in rows
        for sample in row["samples"]
        if sample["answer_mode"] in ("generation", "choice")
    ]
    fields(
        teacher,
        {
            "teacher": "fresh_frozen_parent_before_any_optimizer_update",
            "top_k": 32,
            "mode_weights": CONSISTENCY_WEIGHTS,
            "sample_count": 69,
            "sample_counts_by_mode": {"choice": 10, "generation": 59},
            "rng_unchanged": True,
        },
        "Parent teacher manifest",
    )
    require(
        [
            {"sample_id": row["sample_id"], "answer_mode": row["answer_mode"]}
            for row in teacher["rows"]
        ]
        == teacher_rows,
        "Parent teacher identity/order changed",
    )
    for row in teacher["rows"]:
        require(row["answer_tokens_including_eos"] >= 2, "Teacher answer token count")
        for key in ("support_ids_sha256", "category_probabilities_sha256"):
            require(re.fullmatch(r"[0-9a-f]{64}", row[key]) is not None, "Teacher tensor SHA")
    require(training_audit["candidate_score_calls"] == result["forward_counts"]["candidate_score_calls"], "Candidate calls")
    expected_labeled = 2 * (332 + 52) + 2 * 332 + 128 + training_audit["candidate_score_calls"]
    require(result["forward_counts"]["labeled_answer"] == expected_labeled, "Forward accounting")
    require(result["forward_counts"]["parent_teacher_answer"] == 69, "Teacher forward accounting")
    cleanup = inputs.json(out / f"{ARM}_cleanup.json")
    fields(cleanup, {"legacy_reference_cleared": True, "model_collected": True}, "Cleanup")

    cases = [
        {
            "name": "parent",
            "checkpoint": parent,
            "aliases": ["parent"],
            "weight_identity": "parent:" + parent["sha256"],
        }
    ]
    if best > 0:
        cases.append(
            {
                "name": f"{ARM}_exposure_{best * ACCUMULATION:04d}",
                "checkpoint": checkpoint_entries[best],
                "arm": ARM,
                "optimizer_updates": best,
                "sample_exposures": best * ACCUMULATION,
                "aliases": [f"{ARM}:ce_best"],
                "weight_identity": states[best],
            }
        )
    proposal = {
        "status": (
            "PROPOSED_REQUIRES_BLIND_OUTPUT_REGISTRATION" if best > 0 else "NO_CE_CANDIDATE"
        ),
        "scope": "Train-only",
        "automatic_promotion": False,
        "development_or_test": False,
        **ZERO,
        "cases": cases,
    }
    audit = {
        "status": "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_GPU5_TERMINAL_AUDIT_PASS",
        "scope": "Train-only",
        "config_sha256": TRAIN_CONFIG_SHA,
        "training_result_sha256": completion["result_sha256"],
        "best_step": best,
        "best_exposures": best * ACCUMULATION,
        "terminal_ce_candidate": cases[1]["name"] if best > 0 else None,
        "candidate_weight_identity": states[best] if best > 0 else None,
        "engineering_checks": summary["checks"],
        "training_audit": training_audit,
        "monitor_before": summary["before"]["monitor"],
        "monitor_after": summary["after"]["monitor"],
        "forward_counts": result["forward_counts"],
        "automatic_promotion": False,
        **ZERO,
    }
    return audit, proposal


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def publish(output, audit, proposal, inputs):
    inputs.recheck()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "audit.json", audit)
    write_json(output / "output_proposal.json", proposal)
    candidate_line = (
        f"- 候选状态：CE best step={audit['best_step']}，仅获准进入独立登记的 332 条 label-blind 输出筛选。"
        if audit["terminal_ce_candidate"]
        else "- 候选状态：CE best 为 step 0；没有新权重获准进入输出筛选。"
    )
    report = "\n".join(
        [
            "# AgriMoE GPU5 accumulation-32 / 128 曝光 generation-4/choice-1 consistency 终态审计",
            "",
            "- 状态：**PASS**",
            "- 数据边界：仅 Train；Development/Test forwards 均为 0。",
            "- fresh 训练：128 个无放回曝光、gradient accumulation 32、4 次 AdamW 更新。",
            f"- CE 终态：best step={audit['best_step']}（{audit['best_exposures']} 曝光），完整 332 条历史 Train-monitor 重放通过。",
            "- 工程检查：五类角色均收到梯度并更新；冻结参数与 persistent buffers 未改变。",
            candidate_line,
            "- 自动替换/晋升：否。",
            "",
        ]
    )
    (output / "report.md").write_text(report)
    write_json(
        output / "completion.json",
        {
            "status": audit["status"],
            "audit_sha256": file_digest(output / "audit.json"),
            "output_proposal_sha256": file_digest(output / "output_proposal.json"),
            "report_sha256": file_digest(output / "report.md"),
            "consumed_artifacts": list(inputs.artifacts.values()),
            "automatic_promotion": False,
            **ZERO,
        },
    )


def run(path, digest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("Terminal audit must hide all GPUs")
    inputs = Inputs()
    registration, config = load_registration(inputs, path, digest)
    audit, proposal = audit_terminal(inputs, config)
    publish(path_at(registration["output"]), audit, proposal, inputs)
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.config, args.sha256), indent=2), flush=True)


if __name__ == "__main__":
    main()
