"""CPU-only, terminal-only audit of the registered W35 summary-adapter LR v2 rerun.

Registration schema (all paths relative to ROOT or absolute):
  schema_version: 1
  status: W35_SUMMARY_LR_TERMINAL_AUDIT_REGISTERED
  scope: Train-only
  new_model_forwards / parameter_updates / development_forwards / test_forwards: 0
  automatic_promotion: false
  training_config / gpu_launch: {path: ..., sha256: ...}
  implementation: [{path: this script, sha256: ...}, {path: its test, sha256: ...}]
  output: outputs/w35_summary_lr_terminal_audit_20260911_v2

No model is constructed. Only weights_only CPU deserialization is used. Adam
summaries cannot establish a full optimizer replay: no optimizer states were saved.
Unbound terminal files are hashed observations, not independently signed evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/formal_comparisons/stage3/w35_summary_lr_gpu2_v2.json"
CONFIG_SHA = "7f24dd85e8b0c1409f981a7247bf151c998e045012fd4823bc6741f10c0ce144"
TRAIN_OUT = "outputs/w35_summary_lr_gpu2_20260911_v2"
LAUNCH = "logs/w35_summary_lr_gpu2_20260911_v2/launch.json"
AUDIT_OUT = "outputs/w35_summary_lr_terminal_audit_20260911_v2"
PID, START_TICKS = 1578686, "363408959"
ARMS = ("summary_lr_2e5_control", "summary_lr_2e6")
ROLES = ("bridge", "expert_adapter", "lora", "residual", "w25_summary_adapter")
BOUNDARIES = (16, 32, 48, 64, 80)
TENSOR_COUNT, PARAMETER_COUNT = 393, 7217071
ZERO = dict(new_model_forwards=0, parameter_updates=0, development_forwards=0, test_forwards=0)
CE_KEYS = ("gold_ce", "content_ce", "eos_ce", "first_token_ce")
SCOPES = {
    "snapshot": "Train-only summary-LR diagnostic; not deployable",
    "best": "Historical-Train monitor selected diagnostic; not deployable",
    "final": "Train-only controlled diagnostic final state, not deployable",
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


def number(value, label, low=0, high=math.inf):
    require(
        type(value) in (float, int) and math.isfinite(value) and low <= value <= high,
        f"Invalid numeric evidence: {label}",
    )
    return value


def close(a, b, label, *, rtol=2e-5, atol=1e-9):
    number(a, label, -math.inf)
    number(b, label, -math.inf)
    require(math.isclose(a, b, rel_tol=rtol, abs_tol=atol), f"Numeric mismatch: {label}")


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def path_at(value):
    path = Path(value)
    path = path if path.is_absolute() else ROOT / path
    require(path.resolve() == Path(os.path.abspath(path)), f"Symlink input/output: {path}")
    return path.resolve()


def no_duplicates(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def decode_json(data):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")

    def finite_float(value):
        result = float(value)
        require(math.isfinite(result), "Nonfinite JSON number")
        return result

    return json.loads(
        data, object_pairs_hook=no_duplicates, parse_constant=invalid, parse_float=finite_float
    )


class Inputs:
    """Every consumed file is recorded; rehash everything before publishing."""

    def __init__(self):
        self.artifacts = {}

    def record(self, path, digest, expected=None):
        require(expected is None or digest == expected, f"SHA mismatch: {path}")
        key = str(path)
        old = self.artifacts.get(key)
        require(old is None or old["sha256"] == digest, f"Input changed during audit: {path}")
        self.artifacts[key] = {
            "path": key,
            "sha256": digest,
            "binding": "registered"
            if expected or (old and old["binding"] == "registered")
            else "terminal_observation",
        }

    def read(self, path, expected=None):
        path = path_at(path)
        data = path.read_bytes()
        self.record(path, digest_bytes(data), expected)
        return data

    def bind(self, entry):
        require(set(entry) == {"path", "sha256"}, "Artifact entry requires path/sha256")
        require(re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is not None, "Invalid SHA")
        path = path_at(entry["path"])
        self.record(path, file_digest(path), entry["sha256"])
        return path

    def json(self, path, expected=None):
        return decode_json(self.read(path, expected))

    def bound_json(self, entry):
        return self.json(self.bind(entry), entry["sha256"])

    def lines(self, path):
        lines = self.read(path).splitlines()
        require(bool(lines) and all(lines), f"Empty/blank JSONL: {path}")
        return [decode_json(line) for line in lines]

    def tensors(self, path, torch, expected=None):
        return torch.load(
            io.BytesIO(self.read(path, expected)), map_location="cpu", weights_only=True
        )

    def recheck(self):
        for entry in self.artifacts.values():
            require(
                file_digest(path_at(entry["path"])) == entry["sha256"],
                f"Input changed before publication: {entry['path']}",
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
    while running(launch["pid"], launch["start_ticks"]):
        if not wait:
            raise RuntimeError("Bound training process is active; terminal reads forbidden")
        sleep(5)


def registration(inputs, path, digest):
    reg = inputs.bound_json({"path": str(path), "sha256": digest})
    fixed = dict(
        schema_version=1,
        status="W35_SUMMARY_LR_TERMINAL_AUDIT_REGISTERED",
        scope="Train-only",
        automatic_promotion=False,
        output=AUDIT_OUT,
        **ZERO,
    )
    require(
        set(reg) == set(fixed) | {"training_config", "gpu_launch", "implementation"},
        "Unknown/missing registration fields",
    )
    fields(reg, fixed, "Registration")
    require(
        path_at(reg["training_config"]["path"]) == ROOT / CONFIG
        and reg["training_config"]["sha256"] == CONFIG_SHA,
        "Wrong training config binding",
    )
    config = inputs.bound_json(reg["training_config"])
    require(path_at(reg["gpu_launch"]["path"]) == ROOT / LAUNCH, "Wrong launch binding")
    launch = inputs.bound_json(reg["gpu_launch"])
    fields(
        launch,
        {"pid": PID, "start_ticks": START_TICKS, "gpu_uuid": config["gpu_uuid"]},
        "Launch identity",
    )
    command = launch["command"]
    require(
        isinstance(command, list)
        and len(command) == 9
        and command[1:3] == ["-u", "scripts/run_w35_summary_lr_gpu2_v2.py"]
        and command[3] == "--config"
        and path_at(command[4]) == ROOT / CONFIG
        and command[5:] == ["--sha256", CONFIG_SHA, "--mode", "gpu"],
        "Launch command",
    )
    required = {Path(__file__).resolve(), ROOT / "tests/test_w35_summary_lr_terminal_v2.py"}
    actual = [inputs.bind(e) for e in reg["implementation"]]
    require(len(actual) == 2 and set(actual) == required, "Audit implementation coverage")
    require(path_at(reg["output"]) == ROOT / AUDIT_OUT, "Audit output path")
    return reg, config, launch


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
    require(
        before["router_flags"].get("__moe_controller.router_locked") is True,
        "Missing/unlocked plain Python controller",
    )
    noise = {k: v for k, v in before["router_flags"].items() if k.endswith(".active_noise")}
    explicit = [k for k in noise if k.startswith("__moe_controller.layers.")]
    require(
        bool(explicit) and all(type(v) in (int, float) and v == 0 for v in noise.values()),
        "Missing/nonzero controller noise",
    )
    fields(phase, {"router_locked": True, "top_decoder_layers": []}, "Frozen phase")
    require(set(phase["roles"]) == set(ROLES) and len(phase["roles"]) == 5, "Five roles required")
    params = before["parameters"]
    require(
        len({p["object_id"] for p in params.values()}) == len(params), "Parameter identity alias"
    )
    schema = {}
    grouped = {r: [] for r in ROLES}
    for name, spec in params.items():
        require(
            type(spec["requires_grad"]) is bool and type(spec["object_id"]) is int,
            "Invalid parameter guard metadata",
        )
        require(
            isinstance(spec["shape"], list)
            and all(type(n) is int and n >= 0 for n in spec["shape"]),
            "Invalid shape",
        )
        if spec["requires_grad"]:
            require(spec["dtype"] == "torch.float32", "Trainable is not FP32")
            schema[name] = spec["shape"]
            grouped[role_of(name)].append(name)
    require(
        len(schema) == TENSOR_COUNT
        and sum(math.prod(s) for s in schema.values()) == PARAMETER_COUNT,
        "Trainable tensor/parameter count",
    )
    require(set(before["frozen_value_sha256"]) == set(params) - set(schema), "Frozen roster")
    for key in ("frozen_value_sha256", "persistent_buffer_sha256", "nonpersistent_buffer_sha256"):
        require(all(re.fullmatch(r"[0-9a-f]{64}", v) for v in before[key].values()), "Guard digest")
    for role, names in grouped.items():
        require(bool(names), "Empty role")
        require(phase["trainable_tensors"][role] == len(names), "Phase tensor count")
        require(
            phase["trainable_parameters"][role] == sum(math.prod(schema[n]) for n in names),
            "Phase parameter count",
        )
    return schema


def compare_guard(before, after):
    for key in ("parameters", "frozen_value_sha256", "persistent_buffer_sha256", "router_flags"):
        require(before[key] == after[key], f"Frozen guard changed: {key}")
    changed = sorted(
        k
        for k in set(before["nonpersistent_buffer_sha256"])
        | set(after["nonpersistent_buffer_sha256"])
        if before["nonpersistent_buffer_sha256"].get(k)
        != after["nonpersistent_buffer_sha256"].get(k)
    )
    require(after["changed_nonpersistent_buffers"] == changed, "Cache change accounting")


def validate_tensors(state, schema, torch):
    require(isinstance(state, dict) and set(state) == set(schema), "Checkpoint tensor roster")
    for name, tensor in state.items():
        require(
            isinstance(tensor, torch.Tensor)
            and tensor.device.type == "cpu"
            and tensor.dtype == torch.float32
            and list(tensor.shape) == schema[name]
            and not tensor.is_sparse
            and bool(torch.isfinite(tensor).all()),
            f"Checkpoint tensor shape/FP32/finite: {name}",
        )


def state_digest(state):
    result = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().contiguous()
        result.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
        result.update(tensor.numpy().tobytes())
    return result.hexdigest()


def checkpoint(inputs, path, arm, step, kind, parent, schema, torch, expected=None):
    payload = inputs.tensors(path, torch, expected)
    fields(
        payload,
        dict(
            format_version=1,
            scope=SCOPES[kind],
            config_sha256=CONFIG_SHA,
            parent=parent,
            arm=arm,
            optimizer_updates=step,
            sample_exposures=step * 4,
        ),
        "Checkpoint header",
    )
    state = payload["model_state"]
    validate_tensors(state, schema, torch)
    return state


def ce_report(report, identities=None, expected_count=332):
    rows = report["rows"]
    require(
        type(report["count"]) is int and report["count"] == len(rows) == expected_count,
        "Incomplete CE cohort",
    )
    identity = [
        {k: r[k] for k in ("sample_id", "dataset", "task_category", "answer_mode")} for r in rows
    ]
    require(len({r["sample_id"] for r in rows}) == len(rows), "Duplicate CE sample")
    require(identities is None or identity == identities, "CE sample identity/order changed")
    groups = defaultdict(list)
    for row in rows:
        for key in CE_KEYS:
            number(row[key], f"CE {key}")
        groups[f"{row['dataset']}::{row['task_category']}::{row['answer_mode']}"].append(row)
    require(set(groups) == set(report["by_task_mode"]), "CE groups changed")
    for key in CE_KEYS:
        close(
            report["means"][key], sum(r[key] for r in rows) / len(rows), key, rtol=1e-12, atol=1e-12
        )
        for group, members in groups.items():
            close(
                report["by_task_mode"][group][key],
                sum(r[key] for r in members) / len(members),
                f"CE group {group}",
                rtol=1e-12,
                atol=1e-12,
            )
    return identity


def replay_history(before, reports, history, summary, policy, helper):
    steps = [s for s in BOUNDARIES if s <= summary["optimizer_updates"]]
    require(
        summary["optimizer_updates"] in BOUNDARIES and len(history) == len(steps),
        "Incomplete boundary history",
    )
    baseline = best = helper.monitor_metrics(before)
    best_step, stale, stopped = 0, 0, False
    for step, event in zip(steps, history):
        require(not stopped, "Training continued after original early stop")
        current = helper.monitor_metrics(reports[step])
        decision = helper.early_stop_decision(baseline, best, current, stale, policy)
        if decision["improved"]:
            best, best_step = current, step
        fields(
            event,
            dict(step=step, exposures=step * 4, metrics=current, best_step=best_step, **decision),
            "Early stop replay",
        )
        stale, stopped = decision["stale_evaluations"], decision["stop"]
    reason = decision["reason"] if stopped else "budget_or_unique_coverage_exhausted"
    require(stopped or steps[-1] == 80, "Unexplained early termination")
    fields(
        summary,
        dict(
            best_step=best_step,
            best_exposures=best_step * 4,
            best_monitor_metrics=best,
            stop_reason=reason,
        ),
        "Final CE selection",
    )
    require(
        summary["monitor_history"]
        == [dict(step=0, exposures=0, metrics=baseline, parent_reference=True), *history],
        "Result/history mismatch",
    )
    return best_step


def validate_step(row, step, ids, arm, phase, rates):
    fields(row, {"step": step, "learning_rates": rates}, "Training step")
    samples = row["samples"]
    require(
        len(samples) == 4 and [s["sample_id"] for s in samples] == ids[4 * (step - 1) : 4 * step],
        "Four-micro sample identity/order",
    )
    for sample in samples:
        for key, value in sample.items():
            if type(value) in (int, float):
                number(value, f"Sample {key}", -math.inf)
    close(
        row["optimized_mean_loss"],
        sum(s["optimized_total"] for s in samples) / 4,
        "Mean loss",
        rtol=1e-12,
    )
    a = row["clipping_audit"]
    fields(a, {"arm": arm, "global_budget": 1.0}, "Clip audit")
    for key in (
        "before",
        "after",
        "caps",
        "coefficients",
        "missing_grad_tensors",
        "zero_grad_tensors",
    ):
        require(set(a[key]) == set(ROLES), f"Clip role coverage: {key}")
    require(set(row["role_gradient_norms_before_clip"]) == set(ROLES), "Gradient role coverage")
    total = math.sqrt(sum(number(v, "Gradient norm") ** 2 for v in a["before"].values()))
    close(row["total_grad_norm_before_clip"], total, "Total gradient")
    for role in ROLES:
        pre, post, coefficient = a["before"][role], a["after"][role], a["coefficients"][role]
        cap = None
        require(a["caps"][role] == cap, "Clip cap changed")
        expected = min(1, 1 / (total + 1e-6))
        close(coefficient, expected, "Clip coefficient")
        number(coefficient, "Clip coefficient", 0, 1)
        close(pre, row["role_gradient_norms_before_clip"][role], "Independent preclip norm")
        close(post, pre * coefficient, "Postclip norm")
        counts = [a[k][role] for k in ("missing_grad_tensors", "zero_grad_tensors")]
        require(
            all(type(n) is int and n >= 0 for n in counts)
            and sum(counts) <= phase["trainable_tensors"][role],
            "Gradient counts",
        )
    close(a["total_after"], math.sqrt(sum(v * v for v in a["after"].values())), "Postclip total")
    number(a["total_after"], "Global budget", 0, 1 + 1e-5)
    applied = any(v < 1 for v in a["coefficients"].values())
    fields(a, {"any_clipped": applied}, "Clip flag")
    fields(row, {"clip_applied": applied}, "Clip flag")
    require(
        set(row["actual_parameter_update"]) == set(row["adam_moments"]) == set(ROLES),
        "Update/Adam role coverage",
    )
    for role in ROLES:
        update = row["actual_parameter_update"][role]
        delta = number(update["delta_l2"], "Actual update")
        norm = number(update["parameter_l2_before"], "Parameter norm")
        if norm:
            close(update["relative_delta"], delta / norm, "Relative update")
        else:
            require(update["relative_delta"] is None, "Zero parameter norm ratio")
        moment = row["adam_moments"][role]
        for key in ("first_moment_l2", "second_moment_l2"):
            number(moment[key], key)
        steps = moment["steps"]
        count = moment["state_parameter_count"]
        require(
            type(count) is int and 0 < count <= phase["trainable_parameters"][role], "Adam count"
        )
        require(
            bool(steps)
            and steps == sorted(set(steps))
            and all(type(s) is int and 1 <= s <= step for s in steps),
            "Adam steps",
        )
        number(moment["mean_epsilon_fraction_of_denominator"], "Adam epsilon fraction", 0, 1)
    rng = row["rng_before_update"]
    require(
        set(rng) == {"python", "numpy", "torch_cpu", "torch_cuda"}
        and isinstance(rng["torch_cuda"], list)
        and len(rng["torch_cuda"]) == 1,
        "RNG audit inventory",
    )
    require(
        all(
            re.fullmatch(r"[0-9a-f]{64}", v)
            for v in [rng["python"], rng["numpy"], rng["torch_cpu"], *rng["torch_cuda"]]
        ),
        "RNG digest",
    )


def vector_norms(state):
    squared = dict.fromkeys(ROLES, 0.0)
    for name, tensor in state.items():
        squared[role_of(name)] += float(tensor.double().square().sum())
    return {r: math.sqrt(v) for r, v in squared.items()}


def proposed_cases(parent, snapshots, summaries):
    cases = {
        "parent": {
            "name": "parent",
            "checkpoint": parent,
            "aliases": ["parent"],
            "weight_identity": "parent:" + parent["sha256"],
        }
    }
    common = sorted(set(snapshots[ARMS[0]]) & set(snapshots[ARMS[1]]) - {0})
    by_identity = {cases["parent"]["weight_identity"]: cases["parent"]}

    def add(arm, step, alias):
        entry = snapshots[arm][step]
        identity = cases["parent"]["weight_identity"] if step == 0 else entry["weight_identity"]
        if identity not in by_identity:
            case = dict(
                name=f"{arm}_exposure_{step * 4:04d}",
                checkpoint=entry["checkpoint"],
                arm=arm,
                optimizer_updates=step,
                sample_exposures=step * 4,
                weight_identity=identity,
                aliases=[],
            )
            by_identity[identity] = case
        by_identity[identity]["aliases"].append(alias)

    for arm in ARMS:
        add(arm, summaries[arm]["best_step"], f"{arm}:ce_best")
        if summaries[arm]["optimizer_updates"] == summaries[arm]["best_step"]:
            add(arm, summaries[arm]["best_step"], f"{arm}:final")
    result = list(by_identity.values())
    require(len(result) <= 3, "More than three pre-registered output cases")
    return dict(
        scope="Train-only",
        status="PROPOSED_REQUIRES_BLIND_OUTPUT_REGISTRATION",
        automatic_promotion=False,
        development_or_test=False,
        **ZERO,
        common_exposures=[s * 4 for s in common],
        cases=result,
    )


def load_helper(inputs, config):
    path = ROOT / "scripts/w35_controlled_alignment.py"
    entry = next(e for e in config["implementation"] if path_at(e["path"]) == path)
    inputs.bind(entry)
    helper = ModuleType("_w35_terminal_policy")
    exec(compile(inputs.read(path, entry["sha256"]), str(path), "exec"), helper.__dict__)
    return helper


def audit_terminal(inputs, config):
    """Caller must establish process exit before this function reads any CE."""
    import torch

    out = ROOT / TRAIN_OUT
    fields(
        config,
        {
            "output": TRAIN_OUT,
            "arms": list(ARMS),
            "accumulations": dict.fromkeys(ARMS, 4),
            "exposure_cap": 320,
            "maximum_optimizer_updates": 160,
        },
        "Training scope",
    )
    fields(
        config["clipping"],
        {
            "policy": "global_l2_1_both_arms",
            "global_max_norm": 1.0,
            "threshold_source": "unchanged_parent_training_contract",
        },
        "Global clipping contract",
    )
    intervention = config["learning_rate_intervention"]
    fields(
        intervention,
        {
            "only_changed_role": "w25_summary_adapter",
            "ratio": 0.1,
            "selection_source": "Train-only role-update terminal audit; no Development/Test fit",
        },
        "LR intervention",
    )
    control_rates = {
        "w25_summary_adapter": 2e-5,
        "bridge": 2e-6,
        "residual": 2e-6,
        "lora": 1e-6,
        "expert_adapter": 2e-6,
    }
    treatment_rates = {**control_rates, "w25_summary_adapter": 2e-6}
    require(
        intervention["control"] == control_rates
        and intervention["treatment"] == treatment_rates
        and {
            role
            for role in ROLES
            if intervention["control"][role] != intervention["treatment"][role]
        }
        == {"w25_summary_adapter"},
        "More than the registered summary LR changed",
    )
    for entry in config["implementation"]:
        inputs.bind(entry)
    helper = load_helper(inputs, config)
    state = inputs.json(out / "state.json")
    fields(
        state,
        dict(phase="COMPLETED", config_sha256=CONFIG_SHA, development_forwards=0, test_forwards=0),
        "Terminal state",
    )
    completion = inputs.json(out / "completion.json")
    terminal = dict(
        status="TRAIN_SUMMARY_LR_CONTROLLED_COMPLETED",
        config_sha256=CONFIG_SHA,
        development_forwards=0,
        test_forwards=0,
    )
    fields(completion, terminal, "Completion")
    result = inputs.json(out / "result.json", completion["result_sha256"])
    fields(result, dict(terminal, automatic_model_replacement=False), "Result")
    require(set(result["arms"]) == set(ARMS), "Both arms required")
    pre_dir = path_at(config["audit_output"])
    pre_state = inputs.json(pre_dir / "state.json")
    fields(pre_state, dict(phase="CPU_PREFLIGHT_PASS", config_sha256=CONFIG_SHA), "Preflight state")
    pre = inputs.json(pre_dir / "audit.json", pre_state["audit_sha256"])
    fields(
        pre,
        dict(
            status="SUMMARY_LR_CPU_PREFLIGHT_PASS",
            config_sha256=CONFIG_SHA,
            counts=dict(fit=1449, monitor=332, fit_probe=52),
            group_overlap=0,
        ),
        "Preflight",
    )
    identity = inputs.json(out / "identity.json")
    fields(
        identity,
        dict(config_sha256=CONFIG_SHA, small_pack_sha256=pre["small_pack_sha256"]),
        "Training identity",
    )
    inputs.bind(dict(path=str(pre_dir / "small_train_pack.pt"), sha256=pre["small_pack_sha256"]))
    parent = identity["parent"]
    frozen_config = inputs.bound_json(config["frozen_config"])
    original_protocol = inputs.bound_json(frozen_config["original_protocol"])
    require(parent == original_protocol["artifacts"]["w35_checkpoint"], "Source parent SHA binding")
    inputs.bind(parent)
    parent_payload = inputs.tensors(path_at(parent["path"]), torch, parent["sha256"])
    require(
        parent_payload["format_version"] == 1 and isinstance(parent_payload["model_state"], dict),
        "Source parent checkpoint format",
    )
    parent_audit = inputs.bound_json(config["parent_audit"])
    grouping = inputs.bound_json(config["batch_grouping_plan"])["profiles"]["4"]
    ids = [sid for batch in grouping["batches"] for sid in batch["sample_ids"]]
    require(
        len(ids) == len(set(ids)) == 320 and grouping["updates_at_cap"] == 80,
        "Source exposure order/budget",
    )
    historical = inputs.bound_json(config["historical_baseline_monitor"])
    monitor_identity = ce_report(historical)
    require(
        [r["sample_id"] for r in monitor_identity] == parent_audit["monitor_sample_ids"],
        "Source monitor cohort",
    )
    precision = inputs.json(out / "precision_audit.json")
    fields(
        precision,
        dict(
            optimizer="AdamW",
            autocast="bfloat16",
            adamw_betas=[0.9, 0.999],
            adamw_eps=1e-8,
            clipping=config["clipping"],
        ),
        "Precision/optimizer",
    )
    manifest = inputs.bound_json(config["runtime_dependency_manifest"])
    all_snapshots, rows_by_arm, schemas, reports, guards = {}, {}, {}, {}, {}
    parent_state = None
    total_updates = 0
    for arm in ARMS:
        summary = result["arms"][arm]
        updates = summary["optimizer_updates"]
        require(type(updates) is int and updates in BOUNDARIES, "Terminal update boundary")
        total_updates += updates
        fields(
            summary,
            dict(accumulation=4, sample_exposures=4 * updates, engineering_checks_passed=True),
            "Arm budget/engineering",
        )
        fields(
            summary["checks"],
            dict.fromkeys(
                (
                    "all_modes_exercised",
                    "all_roles_received_gradient",
                    "all_roles_updated",
                    "frozen_parameters_unchanged",
                    "persistent_buffers_unchanged",
                ),
                True,
            ),
            "Engineering checks",
        )
        dep = inputs.json(out / f"{arm}_dependency_check.json")
        fields(
            dep,
            dict(
                manifest_sha256=config["runtime_dependency_manifest"]["sha256"],
                verified_file_count=len(manifest["files"]),
            ),
            "Runtime source closure",
        )
        plan = inputs.json(out / f"{arm}_exposure_plan.json")
        expected_plan = dict(
            accumulation=4,
            optimizer_update_budget=80,
            ordered_sample_ids=ids,
            checkpoints=[dict(exposures=s * 4, step=s) for s in BOUNDARIES],
        )
        require(plan == pre["exposure_schedules"][arm] == expected_plan, "Exposure plan drift")
        phase = inputs.json(out / f"{arm}_model_audit.json")["phase"]
        registered_rates = config["learning_rate_intervention"][
            "control" if arm == ARMS[0] else "treatment"
        ]
        require(
            pre["phases"][arm]["learning_rates"] == registered_rates,
            "Preflight learning rates changed",
        )
        before_guard = inputs.json(out / f"{arm}_frozen_value_guard_before.json")
        guards[arm] = before_guard
        schema = guard_schema(before_guard, phase)
        schemas[arm] = schema
        snapshots = inputs.json(out / f"{arm}_snapshots.json")
        require(
            snapshots == summary["snapshots"]
            and [s["step"] for s in snapshots] == [0, *[s for s in BOUNDARIES if s <= updates]],
            "Snapshot boundary inventory",
        )
        all_snapshots[arm] = {}
        for snap in snapshots:
            step = snap["step"]
            expected_path = out / f"{arm}_step_{step:04d}_delta.pt"
            require(path_at(snap["path"]) == expected_path, "Snapshot path escaped arm")
            fields(snap, dict(exposures=4 * step, trainable_dtypes=["torch.float32"]), "Snapshot")
            compare_guard(
                before_guard, inputs.json(out / f"{arm}_frozen_value_guard_step_{step:04d}.json")
            )
            tensors = checkpoint(
                inputs, expected_path, arm, step, "snapshot", parent, schema, torch, snap["sha256"]
            )
            weight_id = state_digest(tensors)
            if step == 0:
                require(
                    set(schema) <= set(parent_payload["model_state"]),
                    "Source parent tensor coverage",
                )
                for name, tensor in tensors.items():
                    source = parent_payload["model_state"][name]
                    require(
                        isinstance(source, torch.Tensor) and torch.equal(source.float(), tensor),
                        f"Source parent initialization differs: {name}",
                    )
                initial_tensors = {n: t.clone() for n, t in tensors.items()}
                if parent_state is None:
                    parent_state = weight_id
                require(weight_id == parent_state, "Fresh parent tensors differ between arms")
                for role in ROLES:
                    names = [n for n in tensors if role_of(n) == role]
                    require(
                        digest_bytes("\n".join(names).encode())
                        == phase["trainable_names_sha256"][role],
                        "Role names SHA",
                    )
            all_snapshots[arm][step] = dict(
                weight_identity=weight_id,
                checkpoint=dict(path=str(expected_path), sha256=snap["sha256"]),
            )
            del tensors
        compare_guard(before_guard, inputs.json(out / f"{arm}_frozen_value_guard_after.json"))
        before = inputs.json(out / f"{arm}_monitor_before.json")
        require(before == historical, "Historical parent CE did not replay")
        boundary_reports = {}
        for step in BOUNDARIES:
            if step <= updates:
                report = inputs.json(out / f"{arm}_monitor_step_{step:04d}.json")
                ce_report(report, monitor_identity)
                boundary_reports[step] = report
        history = inputs.lines(out / f"{arm}_monitor_history.jsonl")
        for event in history:
            require(
                event["snapshot"] == next(s for s in snapshots if s["step"] == event["step"]),
                "History checkpoint binding",
            )
        best = replay_history(
            before, boundary_reports, history, summary, config["early_stopping"], helper
        )
        fields(summary, dict(monitor_candidate_available=best > 0), "CE eligibility")
        for kind, step, path in (
            ("final", updates, out / f"{arm}_diagnostic_delta.pt"),
            ("best", best, out / f"{arm}_best_monitor_delta.pt"),
        ):
            if kind == "best" and not best:
                require(
                    summary["best_checkpoint"] is None and not path.exists(),
                    "Parent best mislabelled",
                )
                continue
            if kind == "best":
                require(path_at(summary["best_checkpoint"]) == path, "Best checkpoint path")
            tensors = checkpoint(inputs, path, arm, step, kind, parent, schema, torch)
            require(
                state_digest(tensors) == all_snapshots[arm][step]["weight_identity"],
                "Best/final tensor values differ from boundary",
            )
            if kind == "final":
                changed = dict.fromkeys(ROLES, 0)
                for name, value in tensors.items():
                    changed[role_of(name)] += int(not torch.equal(initial_tensors[name], value))
                require(
                    changed == summary["changed_tensors_by_role"], "Actual changed tensor counts"
                )
            del tensors
        for partition in ("monitor", "fit_probe"):
            b = (
                before
                if partition == "monitor"
                else inputs.json(out / f"{arm}_{partition}_before.json")
            )
            a = inputs.json(out / f"{arm}_{partition}_after.json")
            cohort = ce_report(b, expected_count=332 if partition == "monitor" else 52)
            ce_report(a, cohort, expected_count=len(cohort))
            require(
                summary["before"][partition] == b["means"]
                and summary["after"][partition] == a["means"],
                "Result CE means",
            )
            if partition == "monitor":
                require(a == boundary_reports[updates], "After CE differs from last checkpoint")
        rows = inputs.lines(out / f"{arm}_training.jsonl")
        require(len(rows) == updates, "Missing/extra training updates")
        for step, row in enumerate(rows, 1):
            validate_step(row, step, ids, arm, phase, registered_rates)
            if step > 1:
                for role in ROLES:
                    previous = rows[step - 2]["adam_moments"][role]
                    current = row["adam_moments"][role]
                    require(
                        current["state_parameter_count"] >= previous["state_parameter_count"]
                        and max(current["steps"]) >= max(previous["steps"]),
                        "Adam state reset",
                    )
        require(rows[0]["rng_before_update"] == snapshots[0]["rng"], "First update RNG differs")
        require(
            {s["answer_mode"] for row in rows for s in row["samples"]}
            == set(config["answer_mode_weights"]),
            "All modes not exercised",
        )
        for role in ROLES:
            require(
                any(r["clipping_audit"]["before"][role] > 0 for r in rows), "Role lacks gradients"
            )
            count = summary["changed_tensors_by_role"][role]
            require(
                type(count) is int and 0 < count <= phase["trainable_tensors"][role],
                "Changed tensors",
            )
        rows_by_arm[arm] = rows
        cleanup = inputs.json(out / f"{arm}_cleanup.json")
        fields(cleanup, dict(legacy_reference_cleared=True, model_collected=True), "Cleanup")
        for key in ("cuda_allocated_bytes", "cuda_reserved_bytes"):
            require(type(cleanup[key]) is int and cleanup[key] >= 0, "Cleanup byte count")
        reports[arm] = dict(
            optimizer_updates=updates,
            sample_exposures=4 * updates,
            ce_best_exposures=4 * best,
            stop_reason=summary["stop_reason"],
            clipped_updates=sum(r["clip_applied"] for r in rows),
            median_norm_before=statistics.median(r["total_grad_norm_before_clip"] for r in rows),
            median_norm_after=statistics.median(r["clipping_audit"]["total_after"] for r in rows),
            median_actual_delta={
                role: statistics.median(
                    r["actual_parameter_update"][role]["delta_l2"] for r in rows
                )
                for role in ROLES
            },
            cleanup=cleanup,
        )
    require(schemas[ARMS[0]] == schemas[ARMS[1]], "Paired tensor schema")
    for key in ("frozen_value_sha256", "persistent_buffer_sha256", "router_flags"):
        require(
            guards[ARMS[0]][key] == guards[ARMS[1]][key], f"Paired frozen parent differs: {key}"
        )
    rosters = [
        {
            n: {k: v for k, v in spec.items() if k != "object_id"}
            for n, spec in guards[arm]["parameters"].items()
        }
        for arm in ARMS
    ]
    require(rosters[0] == rosters[1], "Paired frozen parameter roster differs")
    require(
        result["arms"][ARMS[0]]["snapshots"][0]["rng"]
        == result["arms"][ARMS[1]]["snapshots"][0]["rng"],
        "Fresh parent RNG differs",
    )
    for step in (1, *BOUNDARIES):
        vectors = {}
        for arm in ARMS:
            if step > len(rows_by_arm[arm]):
                continue
            tensor = inputs.tensors(out / f"{arm}_update_step_{step:04d}.pt", torch)
            validate_tensors(tensor, schemas[arm], torch)
            norms = vector_norms(tensor)
            for role in ROLES:
                close(
                    norms[role],
                    rows_by_arm[arm][step - 1]["actual_parameter_update"][role]["delta_l2"],
                    "Saved update norm",
                )
            vectors[arm] = tensor
        if set(vectors) == set(ARMS):
            logged = rows_by_arm[ARMS[1]][step - 1]["paired_update_cosine_at_registered_steps"]
            require(
                isinstance(logged, dict) and set(logged) == set(ROLES), "Missing paired cosines"
            )
            for role in ROLES:
                pairs = [
                    (
                        vectors[ARMS[0]][n].double().reshape(-1),
                        vectors[ARMS[1]][n].double().reshape(-1),
                    )
                    for n in vectors[ARMS[0]]
                    if role_of(n) == role
                ]
                dot = sum(float(a.dot(b)) for a, b in pairs)
                denom = math.sqrt(
                    sum(float(a.dot(a)) for a, _ in pairs) * sum(float(b.dot(b)) for _, b in pairs)
                )
                if denom:
                    close(logged[role], max(-1, min(1, dot / denom)), "Paired update cosine")
                else:
                    require(logged[role] is None, "Zero-vector cosine")
        del vectors
    for arm, rows in rows_by_arm.items():
        for step, row in enumerate(rows, 1):
            expected = (
                arm == ARMS[1] and step in (1, *BOUNDARIES) and step <= len(rows_by_arm[ARMS[0]])
            )
            if not expected:
                require(
                    row["paired_update_cosine_at_registered_steps"] is None, "Unexpected cosine"
                )
    for item in (state, completion, result):
        fields(item, dict(optimizer_updates=total_updates), "Total update accounting")
    require(total_updates <= 160, "Total budget exceeded")
    cases = proposed_cases(parent, all_snapshots, result["arms"])
    require(cases["common_exposures"] == result["common_exposures"], "Common exposure accounting")
    rank_calls = sum(
        s["used_candidate_ranking"] for rs in rows_by_arm.values() for r in rs for s in r["samples"]
    )
    ce_calls = sum(
        (2 * (332 + 52) + 332 * (len(s["snapshots"]) - 1)) for s in result["arms"].values()
    )
    fields(
        result["forward_counts"],
        dict(
            candidate_score_calls=rank_calls,
            labeled_answer=4 * total_updates + rank_calls + ce_calls,
        ),
        "Historical forward accounting",
    )
    return dict(
        status="TRAIN_SUMMARY_LR_TERMINAL_AUDIT_PASS",
        scope="Train-only",
        **ZERO,
        automatic_promotion=False,
        training_config_sha256=CONFIG_SHA,
        arms=reports,
        common_exposures=cases["common_exposures"],
        limitations=[
            "历史 Train-monitor 非独立验证；CE 不等于生成性能。",
            "只比较本轮同期 fresh control 与仅降低summary LR的treatment。",
            "选择题契约、ranking目标、样本顺序、global clip和其他角色LR保持不变。",
            "实际更新向量仅在已保存步骤复算；其余步更新及 Adam 矩为日志一致性审计。",
            "冻结对象/值审计核对保存的 guard，不能重建未保存的冻结模型或中间状态。",
            "终态未独立绑定的文件 SHA 是本次输入快照，不是训练时签名。",
            "待另行注册完整 blind outputs；不是 Development/Test，不得晋升。",
        ],
    ), cases


def publish(output, audit, cases, inputs):
    require(not output.exists(), "Audit output already exists; never overwrite")
    lines = [
        "# W35 summary LR CPU 终态审计",
        "",
        "仅 Train 学习率诊断；不是 Development/Test，不得晋升。",
        "",
        "| arm | 曝光 | 更新 | CE best 曝光 | clip 次数 | 裁剪前/后范数中位数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, r in audit["arms"].items():
        lines.append(
            f"| {arm} | {r['sample_exposures']} | {r['optimizer_updates']} | "
            f"{r['ce_best_exposures']} | {r['clipped_updates']} | "
            f"{r['median_norm_before']:.6g} / {r['median_norm_after']:.6g} |"
        )
    lines.extend(
        [
            "",
            *[f"- {v}" for v in audit["limitations"]],
            "",
            f"待注册 blind outputs：{len(cases['cases'])} 组去重权重；未生成或评分任何输出。",
            "",
        ]
    )
    payloads = {
        "report.md": "\n".join(lines),
        "input_artifacts.json": dict(
            schema_version=1, artifacts=sorted(inputs.artifacts.values(), key=lambda e: e["path"])
        ),
        "proposed_output_cases.json": cases,
        "audit.json": audit,
    }
    encoded = {
        n: v
        if isinstance(v, str)
        else json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        for n, v in payloads.items()
    }
    inputs.recheck()
    output.mkdir(exist_ok=False)
    written = []
    try:
        for name, text in encoded.items():
            path = output / name
            with path.open("x") as handle:
                written.append(path)
                handle.write(text)
    except BaseException:
        for path in written:
            path.unlink()
        output.rmdir()
        raise


def run(path, digest, wait=False):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True
    inputs = Inputs()
    reg, config, launch = registration(inputs, path, digest)
    output = path_at(reg["output"])
    require(not output.exists(), "Audit output already exists; never overwrite")
    wait_for_exit(launch, wait)
    inputs.bind(reg["gpu_launch"])
    audit, cases = audit_terminal(inputs, config)
    wait_for_exit(launch, False)
    audit["registration_sha256"] = digest
    publish(output, audit, cases, inputs)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    try:
        run(args.registration, args.sha256, args.wait)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, StopIteration) as error:
        parser.exit(1, f"Terminal audit rejected; no success report: {error}\n")
    print("TRAIN_SUMMARY_LR_TERMINAL_AUDIT_PASS")


if __name__ == "__main__":
    main()
