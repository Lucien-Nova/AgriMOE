"""GPU5 generation-4/choice-1-consistency CE-best Train-monitor label-blind outputs.

Printing the template never writes a registration. GPU execution requires the SHA
of a separately completed CPU audit. The SHA-bound parent outputs are inherited;
only the candidate receives 332 new requests. There are no prefixes, retries or
automatic promotion.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import random
import weakref
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from scripts import (
    audit_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_terminal_v1 as terminal,
)
from scripts import evaluate_w35_equal_exposure_outputs as shared
from scripts import evaluate_w35_equal_exposure_outputs_v2 as batches
from scripts import (
    run_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_v1 as training_runner,
)
from scripts import w35_accum32_horizon128_generation4_choice1_consistency as experiment
from scripts import (
    w35_accum32_horizon128_generation4_choice1_consistency_gpu5_outputs_v1 as contract,
)
from scripts import w35_role_clip_v2 as role
from scripts.evaluate_w35_label_blind_development import append_row, checked, sha256, write_json
from scripts.w35_complete_monitor_audit import public_monitor_plan
from scripts.w35_delta_tensor_audit import validate_delta_tensors
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge
from scripts.w35_lora_rollback import assert_state_exact, copy_state_exact
from scripts.w35_runtime_integrity import (
    release_legacy_model_reference,
    validate_bound_artifact,
    verify_runtime_manifest,
)

source = shared.source
ZERO = shared.ZERO_WORK
HISTORICAL_PUBLIC_GPU_UUID = shared.FIXED["gpu_uuid"]
OUTPUT = (
    "outputs/w35_accum32_horizon128_generation4_choice1_consistency_monitor_outputs_gpu5_20260914_v1"
)
LOGDIR = (
    "logs/w35_accum32_horizon128_generation4_choice1_consistency_monitor_outputs_gpu5_20260914_v1"
)
TRAINING_LAUNCH = (
    "logs/w35_accum32_horizon128_generation4_choice1_consistency_gpu5_20260914_v1/"
    "launch_identity.json"
)
FIXED = {
    "schema_version": 1,
    "status": "W35_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_OUTPUTS_REGISTERED",
    "scope": "Train-only",
    "sample_count": 332,
    "decoder_variant": "aligned_native",
    "output_review_policy": contract.OUTPUT_REVIEW_POLICY,
    "parent_prediction_policy": "sha_bound_historical_reuse_no_new_request",
    "new_prediction_case_count": 1,
    "inherited_prediction_case_count": 1,
    "new_sample_request_budget": 332,
    "inherited_prediction_count": 332,
    "automatic_training": False,
    "automatic_promotion": False,
    "gpu_uuid": "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82",
    "cuda_memory_fraction": 0.45,
    "minimum_free_mib_at_launch": 28000,
    "minimum_free_mib_runtime": 8192,
    "seed": 20260907,
    "torch_num_threads": 1,
    "output": OUTPUT,
    "logdir": LOGDIR,
    "gpu_lock": LOGDIR + "/run.lock",
    **ZERO,
}
IMPLEMENTATION = (
    "scripts/evaluate_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_outputs_v1.py",
    "tests/test_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_output_runner_v1.py",
    "tests/test_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_outputs_v1.py",
    "scripts/w35_accum32_horizon128_generation4_choice1_consistency_gpu5_outputs_v1.py",
    "scripts/audit_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_terminal_v1.py",
    "tests/test_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_terminal_v1.py",
    "scripts/run_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_v1.py",
    "tests/test_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_runner_v1.py",
    "scripts/w35_summary_lr_resource_v2.py",
    "scripts/w35_accum32_horizon128_generation4_choice1_consistency.py",
    "scripts/w35_accum32_horizon128.py",
    "scripts/w35_role_clip_v2.py",
    "scripts/evaluate_w35_equal_exposure_outputs.py",
    "scripts/evaluate_w35_equal_exposure_outputs_v2.py",
    "scripts/evaluate_w35_lora_rollback.py",
    "scripts/w35_lora_rollback.py",
    "scripts/w35_delta_tensor_audit.py",
    "scripts/w35_equal_exposure_report.py",
    "scripts/report_w35_lora_rollback.py",
    "scripts/w35_equal_exposure.py",
    "scripts/w35_runtime_integrity.py",
    "scripts/w35_visual_dependence.py",
    "scripts/evaluate_w35_visual_dependence.py",
    "scripts/w35_complete_monitor_audit.py",
    "scripts/evaluate_uft_r2s_w24_development_answer_modes.py",
    "scripts/evaluate_uft_r2s_w35_answer_mode_development.py",
    "agrimoe/data/stage2.py",
    "agrimoe/data/vision_language.py",
)


def binding(path):
    path = (ROOT / path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def load_historical_public_registration(path, digest, mode):
    """Validate immutable public GPU2 registration before restoring GPU5 visibility."""

    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if mode == "cpu" else HISTORICAL_PUBLIC_GPU_UUID
    try:
        return source.load_registration(path, digest, mode)
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous


def registration_template():
    train_entry = binding(terminal.TRAIN_CONFIG)
    train = source.read_bound(train_entry)
    public_entry = binding(shared.PUBLIC_CONFIG)
    public = source.read_bound(public_entry)
    public_source = source.read_bound(public["source_config"])
    frozen = source.read_bound(train["frozen_config"])
    entries = {
        "training_config": train_entry,
        "training_result": binding(Path(train["output"]) / "result.json"),
        "training_completion": binding(Path(train["output"]) / "completion.json"),
        "training_cpu_audit": binding(Path(train["audit_output"]) / "audit.json"),
        "training_pack": binding(Path(train["audit_output"]) / "small_train_pack.pt"),
        "training_launch_identity": binding(TRAINING_LAUNCH),
        "terminal_config": binding(
            "configs/formal_comparisons/stage3/"
            "w35_accum32_horizon128_generation4_choice1_consistency_gpu5_terminal_audit_v1.json"
        ),
        "terminal_audit": binding(Path(terminal.AUDIT_OUT) / "audit.json"),
        "proposal": binding(Path(terminal.AUDIT_OUT) / "output_proposal.json"),
        "terminal_completion": binding(Path(terminal.AUDIT_OUT) / "completion.json"),
        "input_manifest": binding(Path(terminal.AUDIT_OUT) / "completion.json"),
        "public_source_config": public_entry,
        "input_plan_config": public_source["input_plan_config"],
        "input_plan_audit": public_source["input_plan_audit"],
        "input_plan": public_source["input_plan"],
        "runtime_dependency_manifest": train["runtime_dependency_manifest"],
        "runtime_snapshot": frozen["runtime_snapshot"],
        "frozen_config": train["frozen_config"],
        "parent_predictions": public["baseline_predictions"]["parent"],
        "parent_metrics_result": public["source_result"],
    }
    proposal = source.read_bound(entries["proposal"])
    cases = proposal["cases"]
    return {
        **FIXED,
        "case_count": len(cases),
        "paired_prediction_row_count": len(cases) * FIXED["sample_count"],
        "sample_request_budget": FIXED["new_sample_request_budget"],
        **entries,
        "cases": cases,
        "implementation": [binding(p) for p in IMPLEMENTATION],
    }


@dataclass(frozen=True)
class Registration:
    path: Path
    digest: str
    config: dict
    train: dict
    training: dict
    audit: dict
    proposal: dict
    manifest: dict
    bound: dict
    aliases: dict

    @property
    def cases(self):
        return self.proposal["cases"]


def verify_input_manifest(manifest):
    source.require_fields(
        manifest,
        {
            "status": (
                "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_GPU5_TERMINAL_AUDIT_PASS"
            )
        },
        "Terminal input manifest",
    )
    entries = manifest["consumed_artifacts"]
    if not entries:
        raise ValueError("Empty terminal input manifest")
    indexed = {}
    for entry in entries:
        path = checked(entry).resolve()
        if path in indexed:
            raise ValueError("Duplicate terminal input manifest path")
        indexed[path] = entry["sha256"]
    return indexed


def verify_completed_training_identity(launch, completion, terminal_completion):
    """Bind the PID-less launch record to two independently completed publications."""

    expected_launch = {
        "screen": "agrimoe_gen4_choice1_gpu5_v1",
        "config": terminal.TRAIN_CONFIG,
        "config_sha256": terminal.TRAIN_CONFIG_SHA,
        "runner": ("scripts/run_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_v1.py"),
        "gpu_uuid": FIXED["gpu_uuid"],
        "mode": "gpu",
        "background_log": (
            "logs/w35_accum32_horizon128_generation4_choice1_consistency_gpu5_20260914_v1/gpu_run.log"
        ),
        "parameter_updates_before_launch": 0,
        "development_forwards": 0,
        "test_forwards": 0,
    }
    if launch != expected_launch:
        raise ValueError("Bound training launch identity differs")
    source.require_fields(
        completion,
        {
            "status": "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_COMPLETED",
            "config_sha256": terminal.TRAIN_CONFIG_SHA,
            "development_forwards": 0,
            "test_forwards": 0,
            "optimizer_updates": 4,
        },
        "Completed training publication",
    )
    source.require_fields(
        terminal_completion,
        {
            "status": (
                "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_GPU5_TERMINAL_AUDIT_PASS"
            ),
            "automatic_promotion": False,
            "new_model_forwards": 0,
            "parameter_updates": 0,
            "development_forwards": 0,
            "test_forwards": 0,
        },
        "Completed terminal audit publication",
    )


def load_registration(path, digest, mode):
    if mode not in ("cpu", "gpu"):
        raise ValueError("Unknown mode")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != ("" if mode == "cpu" else FIXED["gpu_uuid"]):
        raise PermissionError("Wrong CPU/GPU visibility")
    config = source.read_bound({"path": str(path), "sha256": digest})
    source.require_fields(config, FIXED, "Independent accum32-horizon128 outputs")
    if checked(config["training_launch_identity"]).resolve() != ROOT / TRAINING_LAUNCH:
        raise ValueError("Wrong training launch path")
    expected = registration_template()
    if config != expected:
        raise ValueError("Unknown, missing or changed independent registration bindings")
    if config["training_config"]["sha256"] != terminal.TRAIN_CONFIG_SHA:
        raise ValueError("Wrong accum32-horizon128 training SHA")
    if config["public_source_config"]["sha256"] != shared.PUBLIC_SHA:
        raise ValueError("Wrong public source SHA")
    for key in ("output", "logdir", "gpu_lock"):
        if (ROOT / config[key]).resolve() != ROOT / config[key]:
            raise ValueError("No symlinked output paths")
    manifest = source.read_bound(config["input_manifest"])
    indexed = verify_input_manifest(manifest)
    for key in (
        "training_config",
        "training_result",
        "training_completion",
        "training_cpu_audit",
        "training_pack",
        "terminal_config",
    ):
        entry = config[key]
        if indexed.get(checked(entry).resolve()) != entry["sha256"]:
            raise ValueError(f"Terminal manifest does not bind {key}")
    train = training_runner.verify_config(
        checked(config["training_config"]), terminal.TRAIN_CONFIG_SHA
    )
    training = source.read_bound(config["training_result"])
    completion = source.read_bound(config["training_completion"])
    source.require_fields(
        completion,
        {
            "status": "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_COMPLETED",
            "config_sha256": terminal.TRAIN_CONFIG_SHA,
            "result_sha256": config["training_result"]["sha256"],
            "optimizer_updates": training["optimizer_updates"],
            "development_forwards": 0,
            "test_forwards": 0,
        },
        "Accum32-horizon128 completion",
    )
    audit, proposal = (source.read_bound(config[k]) for k in ("terminal_audit", "proposal"))
    terminal_completion = source.read_bound(config["terminal_completion"])
    launch = source.read_bound(config["training_launch_identity"])
    verify_completed_training_identity(launch, completion, terminal_completion)
    if (
        terminal_completion["audit_sha256"] != config["terminal_audit"]["sha256"]
        or terminal_completion["output_proposal_sha256"] != config["proposal"]["sha256"]
    ):
        raise ValueError("Terminal audit publication differs")
    aliases = contract.validate_cases(proposal, audit, training)
    if len(proposal["cases"]) != 2:
        raise ValueError("Exactly one inherited parent and one candidate are required")
    if (
        config["case_count"] != len(proposal["cases"])
        or config["paired_prediction_row_count"] != 332 * len(proposal["cases"])
        or config["sample_request_budget"] != 332
    ):
        raise ValueError("Case/request budget differs from audited proposal")
    bound = load_historical_public_registration(shared.PUBLIC_CONFIG, shared.PUBLIC_SHA, mode)
    if config["runtime_snapshot"] != bound["frozen"]["runtime_snapshot"]:
        raise ValueError("Public/training runtime bridge differs")
    return Registration(
        path.resolve(), digest, config, train, training, audit, proposal, manifest, bound, aliases
    )


def replay_deltas(reg, parent, torch, w29):
    indexed = verify_input_manifest(reg.manifest)
    inputs = terminal.Inputs()

    def entry(path):
        path = (ROOT / path).resolve()
        if path not in indexed:
            raise ValueError("Delta/phase outside terminal input manifest")
        return {"path": str(path), "sha256": indexed[path]}

    parent_payload = inputs.tensors(checked(parent), torch, parent["sha256"])
    parent_state = parent_payload["model_state"]
    snapshots, states, audits, zeros = {}, {}, {}, {}
    train_out = ROOT / reg.train["output"]
    for arm in experiment.ARMS:
        phase = inputs.bound_json(entry(train_out / f"{arm}_model_audit.json"))["phase"]
        guard = inputs.bound_json(entry(train_out / f"{arm}_frozen_value_guard_before.json"))
        schema = terminal.guard_schema(guard, phase)
        snapshots[arm], states[arm], audits[arm] = {}, {}, {}
        for snapshot in reg.training["arms"][arm]["snapshots"]:
            step = snapshot["step"]
            checkpoint = entry(train_out / f"{arm}_step_{step:04d}_delta.pt")
            if checkpoint != {k: snapshot[k] for k in ("path", "sha256")}:
                raise ValueError("Snapshot binding differs from training result")
            state = terminal.checkpoint(
                inputs,
                checked(checkpoint),
                step,
                "snapshot",
                parent,
                schema,
                torch,
                checkpoint["sha256"],
            )
            tensor_audit = validate_delta_tensors(
                state, phase, lambda n: w29.parameter_role(n, top_decoder_layers=set())
            )
            identity = terminal.state_digest(state)
            snapshots[arm][step] = {"checkpoint": checkpoint, "weight_identity": identity}
            audits[arm][str(step)] = {**tensor_audit, "state_sha256": identity}
            states[arm][step] = state
            if step == 0:
                zeros[arm] = state
                if any(
                    n not in parent_state or not torch.equal(parent_state[n].float(), v)
                    for n, v in state.items()
                ):
                    raise ValueError("Step0 must exactly equal original FP32 parent")
        for kind, suffix, step in (
            ("best", "best_monitor_delta.pt", reg.training["arms"][arm]["best_step"]),
            ("final", "diagnostic_delta.pt", reg.training["arms"][arm]["optimizer_updates"]),
        ):
            checkpoint = entry(train_out / f"{arm}_{suffix}")
            state = terminal.checkpoint(
                inputs,
                checked(checkpoint),
                step,
                kind,
                parent,
                schema,
                torch,
                checkpoint["sha256"],
            )
            if terminal.state_digest(state) != snapshots[arm][step]["weight_identity"]:
                raise ValueError("CE-best/final tensor alias differs")
    contract.validate_cases(reg.proposal, reg.audit, reg.training)
    candidate = next(case for case in reg.cases if case["name"] != "parent")
    selected_snapshot = snapshots[candidate["arm"]][candidate["optimizer_updates"]]
    if (
        candidate["checkpoint"] != selected_snapshot["checkpoint"]
        or candidate["weight_identity"] != selected_snapshot["weight_identity"]
    ):
        raise ValueError("Actual tensor identity/alias proposal did not replay")
    selected = {
        c["name"]: states[c["arm"]][c["optimizer_updates"]]
        for c in reg.cases
        if c["name"] != "parent"
    }
    return selected, zeros[experiment.ARMS[0]], audits


def prepare(reg, torch, w29):
    from agrimoe.data import ConceptVocabulary, Stage2Collator

    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", FIXED["gpu_uuid"])
        or torch.cuda.is_initialized()
    ):
        raise PermissionError("CPU preparation must precede CUDA initialization")
    torch.set_num_threads(reg.config["torch_num_threads"])
    runtime = verify_runtime_manifest(reg.config["runtime_dependency_manifest"])
    manifest = source.read_bound(reg.config["runtime_dependency_manifest"])
    pack = torch.load(checked(reg.config["training_pack"]), map_location="cpu", weights_only=False)
    pre = source.read_bound(reg.config["training_cpu_audit"])
    source.require_fields(
        pre,
        {
            "status": ("ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_CPU_PREFLIGHT_PASS"),
            "config_sha256": terminal.TRAIN_CONFIG_SHA,
            "small_pack_sha256": reg.config["training_pack"]["sha256"],
            "counts": {"fit": 1449, "monitor": 332, "fit_probe": 52},
        },
        "Accum32-horizon128 training CPU pack",
    )
    if pack["config_sha256"] != terminal.TRAIN_CONFIG_SHA:
        raise ValueError("Packed training config differs")
    context = pack["context"]
    if context["original"] != source.read_bound(reg.bound["frozen"]["original_protocol"]):
        raise ValueError("Frozen parent protocol changed")
    parent = context["original"]["artifacts"]["w35_checkpoint"]
    validate_bound_artifact(parent, manifest)
    for key in ("w24_protocol", "w25_protocol", "w24_checkpoint", "w25_checkpoint"):
        validate_bound_artifact(context["training_audit"]["parents"][key], manifest)
    protocol = w29.read_protocol(
        checked(context["original"]["artifacts"]["parent_training_protocol"])
    )
    w29.validate_protocol_shape(protocol)
    if context["training_protocol"] != protocol:
        raise ValueError("Packed model construction differs")
    dictionary = {
        key: {
            "canonical": tuple(v["canonical"] for v in values),
            "aligned": tuple(v["train_fit_surface"] for v in values),
        }
        for key, values in reg.bound["source_audit"]["train_fit_surface_dictionary"].items()
    }
    plans_by_arm = {
        arm: [
            public_monitor_plan(r["sample"], r["metadata"], dictionary)
            for r in pack["arms"][arm]["monitor"]
        ]
        for arm in experiment.ARMS
    }
    if any(plans != reg.bound["plans"] for plans in plans_by_arm.values()):
        raise ValueError("Complete public monitor plans did not replay")
    records = pack["arms"][experiment.ARMS[0]]["monitor"]
    plans = plans_by_arm[experiment.ARMS[0]]
    collator = Stage2Collator(
        ConceptVocabulary.load(
            validate_bound_artifact(
                context["training_audit"]["training_inputs"]["concept_vocabulary"], manifest
            )
        )
    )
    prepared = {
        "context": context,
        "parent": parent,
        "records": records,
        "plans": plans,
        "collator": collator,
    }
    boundary = batches.preflight_batches(prepared, torch)
    states, step0, delta_audits = replay_deltas(reg, parent, torch, w29)
    prepared.update(
        states=states,
        step0=step0,
        parent_baseline=source.baseline_rows(reg.config["parent_predictions"], plans),
    )
    prepared["cpu"] = {
        "status": ("ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_OUTPUTS_CPU_PREFLIGHT_PASS"),
        "config_sha256": reg.digest,
        "training_config_sha256": terminal.TRAIN_CONFIG_SHA,
        "sample_count": 332,
        "cases": reg.cases,
        "aliases": reg.aliases,
        "sample_request_budget": reg.config["sample_request_budget"],
        "paired_prediction_row_count": reg.config["paired_prediction_row_count"],
        "new_prediction_requests": 332,
        "inherited_parent_predictions": 332,
        "public_plan_sha256": source.json_digest(plans),
        "boundary": boundary,
        "delta_audits": delta_audits,
        "step0_state_sha256": terminal.state_digest(step0),
        "runtime": runtime,
        "input_manifest": reg.config["input_manifest"],
        "terminal_audit": reg.config["terminal_audit"],
        "model_forwards": 0,
        "cuda_initialized": False,
        **ZERO,
    }
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preflight initialized CUDA")
    return prepared


def require_controller(guard):
    flags = guard["router_flags"]
    explicit = [v for k, v in flags.items() if k.startswith("__moe_controller.layers.")]
    if (
        flags.get("__moe_controller.router_locked") is not True
        or not explicit
        or any(v != 0 for k, v in flags.items() if k.endswith(".active_noise"))
    ):
        raise ValueError("Explicit controller must remain locked with zero noise")


def switch_state(model, state, torch):
    before = role.value_guard(model, torch)
    require_controller(before)
    copy_state_exact(model, state)
    after = role.value_guard(model, torch)
    for key in ("parameters", "persistent_buffer_sha256", "router_flags"):
        if before[key] != after[key]:
            raise RuntimeError(f"Delta changed frozen identity: {key}")
    if any(
        before["frozen_value_sha256"][n] != after["frozen_value_sha256"].get(n)
        for n in before["frozen_value_sha256"]
        if n not in state
    ):
        raise RuntimeError("Delta changed a value outside registered roles")
    require_controller(after)
    return after


def initialize_fp32_roles(model, step0, torch, role_for_name):
    wanted = {n for n, _ in model.named_parameters() if role_for_name(n) in role.ROLES}
    if wanted != set(step0) or len(wanted) != 393:
        raise ValueError("Complete FP32 role roster differs")
    for name, parameter in model.named_parameters():
        if name in wanted and parameter.dtype != torch.float32:
            # The native builder materializes these parameters in BF16. Restore
            # storage precision before copying the original, unrounded FP32 values.
            parameter.data = parameter.data.to(dtype=torch.float32)
    model.requires_grad_(False).eval()
    switch_state(model, step0, torch)
    assert_state_exact(model, step0)


class ResourceCheckedVisual:
    """One resource check per engine request, preserving its scoring context."""

    def __init__(self, visual, config):
        self.visual = visual
        self.config = config

    def predict_aligned_native(self, *args, **kwargs):
        training_runner.ensure_gpu(self.config, starting=False)
        return self.visual.predict_aligned_native(*args, **kwargs)


def render_report(analysis, counts):
    lines = [
        "# AgriMoE generation-4/choice-1-consistency accumulation-32/128 Train-monitor outputs",
        "",
        "历史 Train-monitor，非独立验证；不自动训练或晋升。",
        f"CE eligibility: {contract.OUTPUT_REVIEW_POLICY['ce_eligibility']}。",
        "评分：generation=token F1；short/choice/numeric/numeric_range=task-correct。",
        "Macro dataset/task 对全部 22 个 dataset::task_category 组等权；"
        "micro 与各 mode 为样本均值，Macro answer mode 为五个 mode 等权均值。",
        "下表采用 analysis.json 中逐样本复算的 canonical primary；"
        "result.json 完整保留原 grouped_metrics。",
        "父模型 332 条预测来自 SHA 绑定的既有冻结输出；候选执行 332 条全新请求；"
        f"候选 engine/API 调用：{counts}；底层 forwards 未计量。",
        "",
        "| Case | Micro | Macro dataset/task | Macro answer mode | Generation F1 | "
        "Short task-correct | Output screen | CE eligible |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, case in analysis["cases"].items():
        primary = case["primary"]
        lines.append(
            f"| {name} | {primary['micro']:.12g} | {primary['macro_dataset_task']:.12g} "
            f"| {primary['macro_answer_mode']:.12g} "
            f"| {primary['answer_mode']['generation']:.12g} "
            f"| {primary['answer_mode']['short']:.12g} "
            f"| {case['screen']['output_screen_pass']} | {case['ce_selected_eligible']} |"
        )
    lines.extend(
        [
            "",
            "待独立 Development 注册的候选："
            + json.dumps(analysis["candidates_for_development_registration"], ensure_ascii=False),
            "",
        ]
    )
    return "\n".join(lines)


def validate_raw(rows, plans):
    if len(rows) != 332 or len(plans) != 332 or len({r["sample_id"] for r in rows}) != 332:
        raise ValueError("Full 332-row raw output required")
    prediction_keys = {"prediction", "candidates", "candidate_scores", "decoder_variant"}
    for row, plan in zip(rows, plans):
        identity = {k: v for k, v in plan.items() if k not in {"question", "candidates"}}
        if set(row) != set(identity) | prediction_keys or any(
            row[k] != v for k, v in identity.items()
        ):
            raise ValueError("Reference-free public output schema/order differs")
        source.validate_prediction(row, plan)


def materialize_inherited_parent(run, rows, plans):
    """Save the SHA-validated parent baseline without issuing a model request."""

    validate_raw(rows, plans)
    path = run / "parent_raw.jsonl"
    if path.exists():
        raise FileExistsError("Inherited parent output path must be fresh")
    for row in rows:
        append_row(path, row)
    saved = [json.loads(line) for line in path.read_text().splitlines()]
    if saved != rows:
        raise ValueError("Inherited parent outputs changed while materializing")
    return {
        "sample_count": 332,
        "high_level_calls": {"generation_calls": 0, "candidate_score_calls": 0},
        "parameters_unchanged": True,
        "buffers_unchanged": True,
        "baseline_replayed_exactly": True,
        "new_prediction_requests": 0,
        "inherited_predictions": 332,
        "model_loaded_for_case": False,
        "reference_stripped_before_materialization": True,
    }


def output_barrier(out, raw, reg, prepared):
    if set(raw) != {c["name"] for c in reg.cases}:
        raise ValueError("All cases required before reference attachment")
    hashes = {}
    for case in reg.cases:
        name = case["name"]
        validate_raw(raw[name], prepared["plans"])
        path = out / "gpu" / f"{name}_raw.jsonl"
        data = path.read_bytes()
        if (
            not data.endswith(b"\n")
            or [json.loads(line) for line in data.splitlines()] != raw[name]
        ):
            raise ValueError("Saved complete raw output differs")
        hashes[str(path.relative_to(out))] = sha256(path)
    write_json(
        out / "public_output_barrier.json",
        {
            "status": "ALL_CASES_SAVED_BEFORE_REFERENCE_SCORING",
            "config_sha256": reg.digest,
            "cases": reg.cases,
            "sample_count": 332,
            "artifacts_sha256": hashes,
            **ZERO,
        },
    )
    for path, digest in hashes.items():
        checked({"path": str(out / path), "sha256": digest})
    return shared.attach_references(raw, reg.cases, prepared)


def verify_cpu(reg, prepared, digest):
    if not digest:
        raise ValueError("GPU requires explicit --cpu-audit-sha256")
    out = ROOT / reg.config["output"]
    cpu = source.read_bound({"path": str(out / "cpu_audit.json"), "sha256": digest})
    if cpu != prepared["cpu"]:
        raise ValueError("Independent CPU audit did not replay")
    if {p.name for p in out.iterdir()} != {"cpu_audit.json"}:
        raise FileExistsError("Fresh complete inference only; no prior GPU artifacts")


@contextmanager
def stage_lock(reg):
    logdir = ROOT / reg.config["logdir"]
    logdir.mkdir(parents=True, exist_ok=True)
    with (ROOT / reg.config["gpu_lock"]).open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run_gpu(reg, prepared, cpu_digest, torch, np, w29, w35, visual, common):
    from scripts.evaluate_w35_lora_rollback import predict_case

    verify_cpu(reg, prepared, cpu_digest)
    launch = training_runner.ensure_gpu(reg.config, starting=True)
    out = ROOT / reg.config["output"]
    run = out / "gpu"
    run.mkdir(exist_ok=False)
    write_json(run / "resource_launch.json", launch)

    def status(phase, **values):
        value = {
            "phase": phase,
            "config_sha256": reg.digest,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            **values,
            **ZERO,
        }
        write_json(out / "state.json", value)
        print(json.dumps(value), flush=True)

    def progress(_phase, **values):
        training_runner.ensure_gpu(reg.config, starting=False)
        status("ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_BLIND_OUTPUTS", **values)

    model = None
    try:
        torch.cuda.set_per_process_memory_fraction(reg.config["cuda_memory_fraction"], device=0)
        random.seed(reg.config["seed"])
        np.random.seed(reg.config["seed"])
        torch.manual_seed(reg.config["seed"])
        torch.cuda.manual_seed_all(reg.config["seed"])
        verify_runtime_manifest(reg.config["runtime_dependency_manifest"])
        context = prepared["context"]
        device = torch.device("cuda:0")
        status("MATERIALIZING_SHA_BOUND_PARENT_OUTPUTS")
        raw = {"parent": prepared["parent_baseline"]}
        case_audits = {
            "parent": materialize_inherited_parent(run, raw["parent"], prepared["plans"])
        }
        status("LOADING_FROZEN_PARENT_FOR_CANDIDATE_ONLY")
        model, model_audit = w35.build_frozen_w35(
            context["training_protocol"],
            context["training_audit"],
            prepared["parent"],
            context["original"]["artifacts"]["w35_training_protocol"]["sha256"],
            device,
        )
        parent_state = torch.load(
            checked(prepared["parent"]), map_location="cpu", weights_only=True
        )["model_state"]
        initialize_fp32_roles(
            model,
            prepared["step0"],
            torch,
            lambda n: w29.parameter_role(n, top_decoder_layers=set()),
        )
        source.assert_loaded_state(model, parent_state, torch)
        del parent_state
        require_controller(role.value_guard(model, torch))
        persistent = training_runner.persistent_buffer_snapshot(model)
        write_json(
            run / "model_identity.json",
            {
                "model": model_audit,
                "parent": prepared["parent"],
                "step0_exact": True,
                "config_sha256": reg.digest,
            },
        )
        checked_visual = ResourceCheckedVisual(visual, reg.config)
        candidates = [case for case in reg.cases if case["name"] != "parent"]
        if len(candidates) != 1:
            raise ValueError("Exactly one new candidate inference is required")
        candidate = candidates[0]
        name = candidate["name"]
        training_runner.ensure_gpu(reg.config, starting=False)
        checked(candidate["checkpoint"])
        before = switch_state(model, prepared["states"][name], torch)
        raw[name], case_audits[name] = predict_case(
            model,
            name,
            prepared,
            run,
            device,
            torch,
            checked_visual,
            progress,
        )
        after = role.assert_value_guard(model, before, torch)
        require_controller(after)
        training_runner.assert_persistent_buffers_unchanged(model, persistent, torch)
        validate_raw(raw[name], prepared["plans"])
        if case_audits[name]["high_level_calls"] != {
            "generation_calls": 239,
            "candidate_score_calls": 93,
        }:
            raise ValueError("Complete candidate engine/API accounting differs")
        write_json(run / f"{name}_value_guard.json", after)
        case_audits[name].update(
            new_prediction_requests=332,
            inherited_predictions=0,
            frozen_value_object_controller_guard=True,
            model_loaded_for_case=True,
        )
        model_ref = weakref.ref(model)
        release_legacy_model_reference(model)
        del model
        model = None
        gc.collect()
        torch.cuda.empty_cache()
        if model_ref() is not None:
            raise RuntimeError("Frozen model retained after inference")
        scored = output_barrier(out, raw, reg, prepared)
        metrics = {name: common.grouped_metrics(rows) for name, rows in scored.items()}
        parent_metrics = source.read_bound(reg.config["parent_metrics_result"])["cases"]["parent"][
            "metrics"
        ]["aligned_native"]
        if metrics["parent"] != parent_metrics:
            raise ValueError("Original parent metrics did not replay exactly")
        analysis = contract.analyze_cases(metrics, reg.proposal, reg.audit, reg.training)
        for name, rows in scored.items():
            for row in rows:
                append_row(run / f"{name}_scored.jsonl", row)
        if load_registration(reg.path, reg.digest, "gpu") != reg:
            raise ValueError("Independent registration changed during inference")
        counts = Counter()
        for audit in case_audits.values():
            counts.update(audit["high_level_calls"])
        result = {
            "status": (
                "ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_"
                "COMPLETE_MONITOR_OUTPUTS_COMPLETED"
            ),
            "config_sha256": reg.digest,
            "cpu_audit_sha256": cpu_digest,
            "cases": reg.cases,
            "aliases": reg.aliases,
            "sample_count": 332,
            "sample_requests": reg.config["sample_request_budget"],
            "paired_prediction_rows": reg.config["paired_prediction_row_count"],
            "new_prediction_requests": 332,
            "inherited_parent_predictions": 332,
            "high_level_calls": dict(counts),
            "internal_autoregressive_calls": "not instrumented",
            "metrics": metrics,
            "case_audits": case_audits,
            "model_collected": True,
            "automatic_promotion": False,
            "automatic_training": False,
            **ZERO,
        }
        write_json(out / "result.json", result)
        write_json(out / "analysis.json", analysis)
        with (out / "report.md").open("x") as stream:
            stream.write(render_report(analysis, dict(counts)))
        artifacts = {
            str(p.relative_to(out)): sha256(p)
            for p in sorted(out.rglob("*"))
            if p.is_file() and p.name != "state.json"
        }
        write_json(
            out / "completion.json",
            {
                "status": "COMPLETED",
                "config_sha256": reg.digest,
                "cpu_audit_sha256": cpu_digest,
                "artifacts_sha256": artifacts,
                "sample_requests": reg.config["sample_request_budget"],
                "paired_prediction_rows": reg.config["paired_prediction_row_count"],
                "new_prediction_requests": 332,
                "inherited_parent_predictions": 332,
                **ZERO,
            },
        )
        status("COMPLETED_REQUIRES_REVIEW")
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if model is not None:
            release_legacy_model_reference(model)
            del model
            gc.collect()
            torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-registration-template", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--mode", choices=("cpu", "gpu"))
    parser.add_argument("--cpu-audit-sha256")
    args = parser.parse_args(argv)
    if args.print_registration_template:
        if args.config or args.sha256 or args.mode or args.cpu_audit_sha256:
            parser.error("Template printing cannot execute a mode")
        print(json.dumps(registration_template(), indent=2, ensure_ascii=False))
        return
    if not args.config or not args.sha256 or not args.mode:
        parser.error("Execution requires --config --sha256 --mode")
    if bool(args.cpu_audit_sha256) != (args.mode == "gpu"):
        parser.error("Only GPU mode requires --cpu-audit-sha256")
    reg = load_registration(args.config, args.sha256, args.mode)
    # Visibility stays fixed for the entire process. GPU-mode preparation still
    # loads/collates on CPU; changing visibility after importing torch can cache
    # an unusable zero-device runtime even while is_initialized() remains false.
    install_registered_bridge(checked(reg.config["runtime_snapshot"]))
    import torch

    from scripts import train_uft_r2s_w29_unified_batch1 as w29

    prepared = prepare(reg, torch, w29)
    with stage_lock(reg):
        if args.mode == "cpu":
            if load_registration(reg.path, reg.digest, "cpu") != reg:
                raise ValueError("Independent registration changed during CPU preflight")
            out = ROOT / reg.config["output"]
            out.mkdir(parents=True, exist_ok=False)
            write_json(out / "cpu_audit.json", prepared["cpu"])
            print(
                json.dumps(
                    {
                        "status": prepared["cpu"]["status"],
                        "config_sha256": reg.digest,
                        "cpu_audit_sha256": sha256(out / "cpu_audit.json"),
                        **ZERO,
                    }
                )
            )
        else:
            import numpy as np

            from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
            from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
            from scripts import w35_visual_dependence as visual

            run_gpu(reg, prepared, args.cpu_audit_sha256, torch, np, w29, w35, visual, common)


if __name__ == "__main__":
    main()
