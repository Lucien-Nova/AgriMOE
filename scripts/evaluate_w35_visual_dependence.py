"""Frozen Train-monitor cached-token intervention; no training or Dev/Test forwards."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import weakref
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from scripts.evaluate_w35_label_blind_development import append_row, checked, sha256, write_json
from scripts.run_w35_lr_control_gpu2_v2 import verify_config as verify_old_config
from scripts.run_w35_lr_control_gpu2_v3 import verify_config
from scripts.w35_complete_monitor_audit import (
    TOKEN_LIMITS,
    blind_monitor_batch,
    common_step_cases,
    public_monitor_plan,
)
from scripts.w35_delta_tensor_audit import validate_delta_tensors
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge
from scripts.w35_monitor_case_inference import validate_delta_header, validate_plan_rebinding
from scripts.w35_runtime_integrity import (
    release_legacy_model_reference,
    validate_bound_artifact,
    verify_runtime_manifest,
)
from scripts.w35_structured_output_audit import VARIANTS

CASES = ["parent", "original_adapter_lr"]
CONDITIONS = ["matched", "train_fit_visual_replacement"]
SOURCE_CONFIG = ROOT / "configs/formal_comparisons/stage3/w35_complete_monitor_outputs_gpu2_v2.json"
SOURCE_OUTPUT = ROOT / "outputs/w35_complete_monitor_outputs_20260907_v2"
ZERO_WORK = {"parameter_updates": 0, "development_forwards": 0, "test_forwards": 0}


def require_fields(payload: dict, expected: dict, label: str) -> None:
    for key, value in expected.items():
        if type(payload.get(key)) is not type(value) or payload[key] != value:
            raise ValueError(f"{label}: missing or changed field {key}")


def json_digest(value) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def read_bound(entry: dict) -> dict:
    return json.loads(checked(entry).read_text())


def check_implementation(config: dict) -> set[Path]:
    entries = config["implementation"]
    paths = [checked(entry).resolve() for entry in entries]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Implementation list is empty or contains duplicate paths")
    return set(paths)


def load_registration(config_path: Path, digest: str, mode: str) -> dict:
    config = read_bound({"path": str(config_path), "sha256": digest})
    require_fields(config, {
        "status": "TRAIN_VISUAL_DEPENDENCE_REGISTERED", "sample_count": 332,
        "donor_partition": "fit", "cases": CASES, "conditions": CONDITIONS,
        "decoder_variant": "aligned_native", "seed": 20260907, **ZERO_WORK,
        "automatic_promotion": False, "cuda_memory_fraction": .45,
        "torch_num_threads": 1,
        "gpu_uuid": "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0",
    }, "Visual-dependence registration")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != ("" if mode == "cpu" else config["gpu_uuid"]):
        raise PermissionError("Wrong CPU/GPU visibility")
    required = {Path(__file__).resolve(), ROOT / "scripts/w35_visual_dependence.py"}
    if not required <= check_implementation(config):
        raise ValueError("Implementation must bind both the new runner and helper")
    for key in ("output", "logdir", "gpu_lock"):
        value = config.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"Missing registered local path: {key}")
        path = (ROOT / value).resolve()
        if ROOT not in path.parents:
            raise ValueError(f"Registered {key} must stay inside the workspace")
    minimum = config.get("minimum_free_mib_at_launch")
    if type(minimum) is not int or minimum < 24000:
        raise ValueError("minimum_free_mib_at_launch must be an integer >= 24000")
    if (ROOT / config["gpu_lock"]).resolve().parent != (ROOT / config["logdir"]).resolve():
        raise ValueError("gpu_lock must be inside the registered logdir")
    if checked(config["source_config"]).resolve() != SOURCE_CONFIG.resolve():
        raise ValueError("Only the completed complete-monitor v2 source is registered")
    source = read_bound(config["source_config"])
    if (ROOT / source["output"]).resolve() != SOURCE_OUTPUT.resolve():
        raise ValueError("Source output directory changed")
    out = (ROOT / config["output"]).resolve()
    if out == SOURCE_OUTPUT or SOURCE_OUTPUT in out.parents or out in SOURCE_OUTPUT.parents:
        raise ValueError("Intervention output must be separate from source output")
    require_fields(source, {
        "status": "COMPLETE_MONITOR_FROZEN_OUTPUTS_REGISTERED", "sample_count": 332,
        **ZERO_WORK, "automatic_promotion": False, "variants": list(VARIANTS),
        "token_limits": TOKEN_LIMITS, "seed": 20260907, "cuda_memory_fraction": .45,
        "gpu_uuid": config["gpu_uuid"],
    }, "Source registration")
    check_implementation(source)
    documents = {}
    for key, filename in (("source_result", "result.json"),
                          ("source_completion", "completion.json"),
                          ("source_cpu_audit", "cpu_audit.json")):
        if checked(config[key]).resolve() != (SOURCE_OUTPUT / filename).resolve():
            raise ValueError(f"{key} is not from the registered source run")
        documents[key] = read_bound(config[key])
    require_fields(documents["source_completion"], {
        "status": "COMPLETED", "config_sha256": config["source_config"]["sha256"],
        "result_sha256": config["source_result"]["sha256"], "sample_count": 332, **ZERO_WORK,
    }, "Source completion")
    require_fields(documents["source_result"], {
        "status": "COMPLETE_MONITOR_FROZEN_OUTPUTS_COMPLETED",
        "config_sha256": config["source_config"]["sha256"], "sample_count": 332,
        **ZERO_WORK, "automatic_promotion": False,
    }, "Source result")
    train = verify_config(checked(source["training_config"]), source["training_config"]["sha256"])
    training = read_bound(source["training_result"])
    completion = read_bound(source["training_completion"])
    require_fields(completion, {
        "status": "TRAIN_LR_ONLY_CONTROLLED_COMPLETED",
        "config_sha256": source["training_config"]["sha256"],
        "result_sha256": source["training_result"]["sha256"],
        "optimizer_updates": training["optimizer_updates"],
        "development_forwards": 0, "test_forwards": 0,
    }, "Training completion")
    all_cases = common_step_cases(
        training, source["training_config"]["sha256"], ROOT / train["output"],
    )
    if source["cases"] != all_cases:
        raise ValueError("Source cases are not the registered common-step cases")
    source_results = documents["source_result"]["cases"]
    if set(source_results) != {case["name"] for case in all_cases}:
        raise ValueError("Source result case coverage changed")
    for case in all_cases:
        require_fields(source_results[case["name"]], {
            "case": case, "parameters_unchanged": True,
        }, "Source case")
        if case["delta"] is not None:
            checked(case["delta"])
    old_plan = read_bound(source["input_plan_config"])
    require_fields(old_plan, {
        "status": "COMPLETE_TRAIN_MONITOR_PLAN_REGISTERED", "sample_count": 332,
        "variants": list(VARIANTS), "token_limits": TOKEN_LIMITS, "common_step": 10,
        "model_forwards": 0, **ZERO_WORK, "automatic_promotion": False,
    }, "Original input registration")
    check_implementation(old_plan)
    old_train = verify_old_config(checked(old_plan["training_config"]),
                                  old_plan["training_config"]["sha256"])
    validate_plan_rebinding(old_train, train)
    controlled = read_bound(train["controlled_parent_config"])
    check_implementation(controlled)
    for entry in controlled["tokenizer_artifacts"]:
        checked(entry)
    plan_audit = read_bound(source["input_plan_audit"])
    require_fields(plan_audit, {
        "status": "COMPLETE_TRAIN_MONITOR_CPU_PREFLIGHT_PASS",
        "config_sha256": source["input_plan_config"]["sha256"],
        "training_config": old_plan["training_config"],
        "public_plan_sha256": source["input_plan"]["sha256"], "sample_count": 332,
        "model_forwards": 0, **ZERO_WORK,
    }, "Original CPU input plan")
    plans = read_bound(source["input_plan"])
    source_audit_path = checked(train["parent_audit"])
    source_audit = read_bound(train["parent_audit"])
    pack_path = checked(plan_audit["source_pack"])
    if (pack_path.resolve() != (source_audit_path.parent / "small_train_pack.pt").resolve()
            or plan_audit["source_pack"]["sha256"] != source_audit["small_pack_sha256"]
            or source_audit["config_sha256"] != train["controlled_parent_config"]["sha256"]):
        raise ValueError("Source Train pack identity differs")
    frozen = read_bound(train["frozen_config"])
    check_implementation(frozen)
    baselines = config["baseline_predictions"]
    if set(baselines) != set(CASES):
        raise ValueError("Exactly two baseline prediction files are required")
    for name, entry in baselines.items():
        expected = SOURCE_OUTPUT / "gpu" / f"{name}_aligned_native.jsonl"
        if checked(entry).resolve() != expected.resolve():
            raise ValueError("Baseline must be the source case's aligned_native JSONL")
    return {"config": config, "source": source, "train": train, "old_plan": old_plan,
            "plan_audit": plan_audit, "plans": plans, "source_audit": source_audit,
            "pack_path": pack_path, "frozen": frozen, "all_cases": all_cases, **documents}


def baseline_rows(entry: dict, plans: list[dict]) -> list[dict]:
    # Stored references are deliberately discarded before replay validation or inference.
    rows = [{k: v for k, v in json.loads(line).items() if k != "reference"}
            for line in checked(entry).read_text().splitlines()]
    if len(rows) != 332 or len(plans) != 332:
        raise ValueError("Baseline must contain exactly 332 rows, without blank/dropped rows")
    for row, plan in zip(rows, plans):
        expected = {k: v for k, v in plan.items() if k not in {"question", "candidates"}}
        expected.update(candidates=plan["candidates"]["aligned_native"],
                        decoder_variant="aligned_native")
        require_fields(row, expected, "Baseline public identity/order")
        validate_prediction(row, plan)
    return rows


def validate_prediction(row: dict, plan: dict) -> None:
    candidates = plan["candidates"]["aligned_native"]
    require_fields(row, {"candidates": candidates, "decoder_variant": "aligned_native"},
                   "Prediction decoder")
    if not isinstance(row.get("prediction"), str) or "candidate_scores" not in row:
        raise ValueError("Prediction must contain raw text and candidate_scores")
    scores = row["candidate_scores"]
    if candidates:
        if (not isinstance(scores, list) or len(scores) != len(candidates)
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in scores)):
            raise ValueError("Candidate scores must be finite and cover every candidate")
        if row["prediction"] != candidates[max(range(len(scores)), key=lambda i: scores[i])]:
            raise ValueError("Prediction differs from native candidate argmax")
    elif scores is not None:
        raise ValueError("Native generation must have null candidate_scores")


def assert_baseline_prediction(row: dict, baseline: dict, plan: dict) -> None:
    validate_prediction(row, plan)
    for key in ("prediction", "candidates", "decoder_variant"):
        if row[key] != baseline[key]:
            raise ValueError(f"Matched baseline drift: {plan['sample_id']} / {key}")
    scores, expected = row["candidate_scores"], baseline["candidate_scores"]
    if (scores is None) != (expected is None) or (
        scores is not None and (len(scores) != len(expected)
                               or any(abs(a - b) > 1e-6 for a, b in zip(scores, expected)))
    ):
        raise ValueError(f"Matched baseline score drift exceeds 1e-6: {plan['sample_id']}")


def audit_delta(case: dict, source: dict, train: dict, parent: dict, torch, w29) -> dict:
    delta = torch.load(checked(case["delta"]), map_location="cpu", weights_only=False)
    validate_delta_header(delta, case, source["training_config"]["sha256"], parent)
    phase = read_bound(source["training_model_audits"][case["name"]])["phase"]
    if phase["roles"] != train["train_phase"]["train_roles"] or phase["top_decoder_layers"]:
        raise ValueError("Training phase is not the registered adapter-only role set")
    audit = validate_delta_tensors(delta["model_state"], phase,
                                  lambda n: w29.parameter_role(n, top_decoder_layers=set()))
    if audit["tensor_count"] != 393:
        raise ValueError("Registered common-step delta must contain exactly 393 tensors")
    return {"case": case["name"], **audit}


def prepare_inputs(bound: dict, digest: str, torch, w29, visual, collator_class, vocabulary,
                   normalize) -> dict:
    config, source, train = (bound[k] for k in ("config", "source", "train"))
    pack = torch.load(bound["pack_path"], map_location="cpu", weights_only=False)
    if pack["config_sha256"] != train["controlled_parent_config"]["sha256"]:
        raise ValueError("Pack registration mismatch")
    context = pack["context"]
    parent = context["original"]["artifacts"]["w35_checkpoint"]
    manifest = read_bound(train["runtime_dependency_manifest"])
    runtime = verify_runtime_manifest(train["runtime_dependency_manifest"])
    validate_bound_artifact(parent, manifest)
    for key in ("w24_protocol", "w25_protocol", "w24_checkpoint", "w25_checkpoint"):
        validate_bound_artifact(context["training_audit"]["parents"][key], manifest)
    original = read_bound(bound["frozen"]["original_protocol"])
    if original != context["original"]:
        raise ValueError("Packed original protocol differs from registered frozen protocol")
    for path, expected in original["implementation_sha256"].items():
        checked({"path": path, "sha256": expected})
    training_protocol = w29.read_protocol(
        checked(original["artifacts"]["parent_training_protocol"]),
    )
    w29.validate_protocol_shape(training_protocol)
    if training_protocol != context["training_protocol"]:
        raise ValueError("Packed model construction protocol changed")
    checked(original["artifacts"]["w35_training_protocol"])
    require_fields(context, {"development_shards_loaded": 0, "test_forwards": 0},
                   "Source Train context")
    groups_path = checked(context["training_audit"]["parents"]["train_only_candidate_audit"])
    if sha256(groups_path) != bound["plan_audit"]["candidate_source_sha256"]:
        raise ValueError("Train candidate source changed")
    groups = w29.load_candidate_groups(json.loads(groups_path.read_text()))
    dictionaries = {}
    for key, group in groups.items():
        canonical = tuple(v for v, _ in group["candidates"])
        surfaces = bound["source_audit"]["train_fit_surface_dictionary"][key]
        aligned = tuple(v["train_fit_surface"] for v in surfaces)
        if (tuple(v["canonical"] for v in surfaces) != canonical
                or [normalize(v) for v in canonical] != [normalize(v) for v in aligned]):
            raise ValueError("Train-derived candidate dictionary semantics changed")
        dictionaries[key] = {"canonical": canonical, "aligned": aligned}
    arm = pack["arms"]["format_aligned"]
    records, donors = arm["monitor"], arm["fit"]
    if len(records) != 332 or len(donors) != 1449:
        raise ValueError("Require all 332 monitor targets and all 1449 fit donors")
    plans = [public_monitor_plan(r["sample"], r["metadata"], dictionaries) for r in records]
    if plans != bound["plans"] or len({r["sample_id"] for r in plans}) != 332:
        raise ValueError("Full source_data public_monitor_plan replay differs")
    vocab_path = validate_bound_artifact(
        context["training_audit"]["training_inputs"]["concept_vocabulary"], manifest,
    )
    collator = collator_class(vocabulary.load(vocab_path))
    delta_audits = [audit_delta(case, source, train, parent, torch, w29)
                    for case in bound["all_cases"] if case["delta"] is not None]
    source_cpu = {
        "config_sha256": config["source_config"]["sha256"], "input_plan_replayed_exactly": True,
        "sample_count": 332, "input_plan": source["input_plan"], "cases": bound["all_cases"],
        "plan_rebinding": {"from": bound["old_plan"]["training_config"],
                           "to": source["training_config"], "scientific_fields_unchanged": True},
        "mode_counts": dict(Counter(r["answer_mode"] for r in plans)),
        "dataset_task_groups": len({(r["dataset"], r["task_category"]) for r in plans}),
        "delta_audits": delta_audits, "model_forwards": 0, "parameter_updates": 0,
    }
    if source_cpu != bound["source_cpu_audit"]:
        raise ValueError("Complete source CPU input/case/delta audit did not replay exactly")
    targets_desc = [visual.describe_visual_record(r, group_id=w29.group_identity(r["sample"]))
                    for r in records]
    donors_desc = [visual.describe_visual_record(r, group_id=w29.group_identity(r["sample"]))
                   for r in donors]
    target_groups = {w29.group_identity(r["sample"]) for r in records}
    donor_groups = {w29.group_identity(r["sample"]) for r in donors}
    donor_by_id = {r["sample"].stage2.sample_id: r for r in donors}
    if (target_groups & donor_groups or len(donor_by_id) != 1449
            or set(donor_by_id) & {p["sample_id"] for p in plans}):
        raise ValueError("Fit/monitor overlap or duplicate donor identity")
    donor_plan = visual.build_donor_plan(targets_desc, donors_desc, seed=config["seed"])
    if (len(donor_plan) != 332
            or [r["target_sample_id"] for r in donor_plan] != [p["sample_id"] for p in plans]
            or len({r["donor_sample_id"] for r in donor_plan}) != 332):
        raise ValueError("Donor plan must be one-to-one and preserve all target positions")
    visual_input_distances = []
    for record, mapping in zip(records, donor_plan):
        donor = donor_by_id.get(mapping["donor_sample_id"])
        if donor is None:
            raise ValueError("Donor is outside the registered fit partition")
        require_fields(mapping, {
            "target_group_id": w29.group_identity(record["sample"]),
            "donor_group_id": w29.group_identity(donor["sample"]),
        }, "Donor group identity")
        matched = blind_monitor_batch(record["sample"], collator)
        altered = visual.visual_intervention_batch(
            record["sample"], donor["sample"], collator,
            target_group_id=mapping["target_group_id"], donor_group_id=mapping["donor_group_id"],
        )
        visual.assert_visual_only_change(matched, altered)
        distance = visual.visual_pair_distance(matched, altered)
        if set(distance) != {
            "target_l2", "donor_l2", "relative_l2", "global_cosine", "mean_token_cosine",
        }:
            raise ValueError("Visual distance helper must return the five registered measurements")
        json_digest(distance)
        visual_input_distances.append({"target_sample_id": mapping["target_sample_id"], **distance})
    baselines = {name: baseline_rows(config["baseline_predictions"][name], plans) for name in CASES}
    cases = [next(case for case in bound["all_cases"] if case["name"] == name) for name in CASES]
    cpu = {
        "status": "TRAIN_VISUAL_DEPENDENCE_CPU_PREFLIGHT_PASS", "config_sha256": digest,
        "sample_count": 332, "donor_count": 1449, "donor_partition": "fit", "cases": cases,
        "conditions": CONDITIONS, "decoder_variant": "aligned_native", "seed": config["seed"],
        "source_config": config["source_config"], "source_result": config["source_result"],
        "source_completion": config["source_completion"],
        "source_cpu_audit": config["source_cpu_audit"],
        "source_cpu_replayed_exactly": True, "source_pack": bound["plan_audit"]["source_pack"],
        "input_plan": source["input_plan"], "mode_counts": source_cpu["mode_counts"],
        "dataset_task_groups": source_cpu["dataset_task_groups"], "runtime": runtime,
        "parent": parent, "delta_audits": [v for v in delta_audits if v["case"] in CASES],
        "target_descriptors_sha256": json_digest(targets_desc),
        "donor_descriptors_sha256": json_digest(donors_desc),
        "public_donor_plan_sha256": hashlib.sha256(
            (json.dumps(donor_plan, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        ).hexdigest(), "visual_only_pairs_checked": 332,
        "unique_donors_selected": 332, "fit_monitor_group_overlap": 0,
        "visual_input_distances": visual_input_distances,
        "baseline_predictions": config["baseline_predictions"], "baseline_rows_checked": 332,
        "model_forwards": 0, **ZERO_WORK, "automatic_promotion": False,
        "intervention": "cached visual_tokens only; no raw-image backbone forward",
    }
    return {"cpu": cpu, "context": context, "parent": parent, "cases": cases,
            "records": records, "plans": plans, "donor_by_id": donor_by_id,
            "donor_plan": donor_plan, "collator": collator, "baselines": baselines}


def assert_loaded_state(model, state: dict, torch) -> None:
    actual = model.state_dict()
    for name, tensor in state.items():
        if (name not in actual or actual[name].shape != tensor.shape
                or actual[name].dtype != tensor.dtype
                or not torch.equal(actual[name].detach().cpu(), tensor)):
            raise ValueError(f"Loaded checkpoint tensor differs exactly: {name}")


@contextmanager
def gpu_guard(config: dict):
    logdir = ROOT / config["logdir"]
    logdir.mkdir(parents=True, exist_ok=True)
    with (ROOT / config["gpu_lock"]).open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run([
            "nvidia-smi", "-i", config["gpu_uuid"], "--query-gpu=uuid,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ], check=True, text=True, capture_output=True, timeout=30)
        fields = [v.strip() for v in result.stdout.strip().split(",")]
        if len(fields) != 3 or fields[0] != config["gpu_uuid"]:
            raise RuntimeError("GPU query did not return the registered UUID and memory totals")
        free_mib, total_mib = int(fields[1]), int(fields[2])
        if total_mib <= 0 or not 0 <= free_mib <= total_mib:
            raise ValueError("GPU query returned invalid free/total memory")
        required_mib = max(config["minimum_free_mib_at_launch"], 24000,
                           math.ceil(total_mib * config["cuda_memory_fraction"]) + 3000)
        if free_mib < required_mib:
            raise RuntimeError("Registered GPU/free-memory launch requirement failed; no retry")
        yield {"gpu_uuid": fields[0], "free_mib": free_mib, "total_mib": total_mib,
               "cuda_memory_fraction": config["cuda_memory_fraction"], "headroom_mib": 3000,
               "minimum_free_mib_at_launch": config["minimum_free_mib_at_launch"],
               "required_free_mib": required_mib,
               "checked_at": datetime.now(timezone.utc).isoformat()}


def predict_case(model, name: str, prepared: dict, run: Path, device, torch, visual, common,
                 status) -> dict:
    rows = {condition: [] for condition in CONDITIONS}
    calls = {condition: Counter() for condition in CONDITIONS}
    versions = {n: p._version for n, p in model.named_parameters()}
    buffers = {n: b.detach().cpu().clone() for n, b in model.named_buffers()}
    for index in range(332):
        record, plan, mapping = (prepared[key][index] for key in ("records", "plans", "donor_plan"))
        donor = prepared["donor_by_id"][mapping["donor_sample_id"]]
        matched = blind_monitor_batch(record["sample"], prepared["collator"])
        altered = visual.visual_intervention_batch(
            record["sample"], donor["sample"], prepared["collator"],
            target_group_id=mapping["target_group_id"], donor_group_id=mapping["donor_group_id"],
        )
        visual.assert_visual_only_change(matched, altered)
        predictions = {}
        for condition, batch in zip(CONDITIONS, (matched, altered)):
            with torch.no_grad():
                prediction, counts = visual.predict_aligned_native(
                    model, batch.to(device), plan,
                    score_context=lambda: torch.autocast("cuda", dtype=torch.bfloat16),
                )
            validate_prediction(prediction, plan)
            if set(prediction) != {
                "prediction", "candidates", "candidate_scores", "decoder_variant",
            }:
                raise ValueError("Helper prediction must match the original aligned output schema")
            expected_calls = {"generation_calls": int(not prediction["candidates"]),
                              "candidate_score_calls": int(bool(prediction["candidates"]))}
            require_fields(counts, expected_calls, "Aligned-only forward accounting")
            if set(counts) != set(expected_calls):
                raise ValueError("Unexpected helper forward call category")
            predictions[condition] = prediction
            calls[condition].update(counts)
        assert_baseline_prediction(predictions["matched"], prepared["baselines"][name][index], plan)
        identity = {k: v for k, v in plan.items() if k not in {"question", "candidates"}}
        # Gold enters only scoring rows, after both predictions and baseline replay checks.
        identity["reference"] = record["sample"].answer
        for condition in CONDITIONS:
            row = {**identity, **predictions[condition]}
            append_row(run / f"{name}_{condition}.jsonl", row)
            rows[condition].append(row)
        if (index + 1) % 10 == 0 or index == 331:
            status("TRAIN_VISUAL_DEPENDENCE_OUTPUTS", case=name, completed=index + 1, target=332)
    if (versions != {n: p._version for n, p in model.named_parameters()}
            or any(p.requires_grad for p in model.parameters())
            or model.training or set(buffers) != {n for n, _ in model.named_buffers()}
            or any(not torch.equal(buffers[n], b.detach().cpu())
                   for n, b in model.named_buffers())):
        raise ValueError("Frozen evaluation mutated parameters/buffers or training state")
    if any(len(values) != 332 for values in rows.values()):
        raise ValueError("Incomplete condition outputs")
    public_rows = {condition: [{k: v for k, v in row.items() if k != "reference"} for row in values]
                   for condition, values in rows.items()}
    return {"metrics": {condition: common.grouped_metrics(values)
                        for condition, values in rows.items()},
            "paired_visual_summary": visual.paired_visual_summary(
                public_rows["matched"], public_rows["train_fit_visual_replacement"]),
            "forward_calls": {k: dict(v) for k, v in calls.items()}, "sample_count": 332,
            "parameters_unchanged": True, "buffers_unchanged": True,
            "matched_baseline_replayed_exactly": True, "candidate_scores_absolute_tolerance": 1e-6}


def run_gpu(bound: dict, prepared: dict, digest: str, torch, np, w29, w35, visual, common) -> None:
    config, train, source = (bound[k] for k in ("config", "train", "source"))
    out = ROOT / config["output"]
    cpu_path, donor_path = out / "cpu_audit.json", out / "public_donor_plan.json"
    if (json.loads(cpu_path.read_text()) != prepared["cpu"]
            or json.loads(donor_path.read_text()) != prepared["donor_plan"]):
        raise ValueError("GPU replay differs from CPU audit or public donor plan")
    run = out / "gpu"
    run.mkdir(parents=True, exist_ok=False)

    def status(phase, **values):
        row = {"phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(),
               "config_sha256": digest, **ZERO_WORK, **values}
        write_json(out / "state.json", row)
        print(json.dumps(row), flush=True)

    results, artifacts = {}, {}
    model = None
    try:
        with gpu_guard(config) as launch:
            launch_path = run / "resource_launch.json"
            write_json(launch_path, {"config_sha256": digest, **launch})
            artifacts[str(launch_path.relative_to(out))] = sha256(launch_path)
            device = torch.device("cuda:0")
            torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], device=0)
            for case in prepared["cases"]:
                name = case["name"]
                try:
                    status("LOADING_FROZEN_CASE", case=name)
                    verify_runtime_manifest(train["runtime_dependency_manifest"])
                    checked(prepared["parent"])
                    random.seed(config["seed"])
                    np.random.seed(config["seed"])
                    torch.manual_seed(config["seed"])
                    torch.cuda.manual_seed_all(config["seed"])
                    context = prepared["context"]
                    model, model_audit = w35.build_frozen_w35(
                        context["training_protocol"], context["training_audit"], prepared["parent"],
                        context["original"]["artifacts"]["w35_training_protocol"]["sha256"], device,
                    )
                    parent_state = torch.load(checked(prepared["parent"]), map_location="cpu",
                                              weights_only=False)["model_state"]
                    assert_loaded_state(model, parent_state, torch)
                    del parent_state
                    if case["delta"] is not None:
                        audit_delta(case, source, train, prepared["parent"], torch, w29)
                        delta = torch.load(checked(case["delta"]), map_location="cpu",
                                           weights_only=False)
                        validate_delta_header(delta, case, source["training_config"]["sha256"],
                                              prepared["parent"])
                        wanted = {n for n, _ in model.named_parameters()
                                  if w29.parameter_role(n, top_decoder_layers=set())
                                  in train["train_phase"]["train_roles"]}
                        if len(wanted) != 393 or set(delta["model_state"]) != wanted:
                            raise ValueError("Delta must exactly cover 393 registered role tensors")
                        w29.load_trainable_state(model, delta["model_state"])
                        assert_loaded_state(model, delta["model_state"], torch)
                        del delta
                    model.requires_grad_(False).eval()
                    identity_path = run / f"{name}_identity.json"
                    write_json(identity_path, {
                        "config_sha256": digest, "case": case, "parent": model_audit,
                        "source_cpu_audit": config["source_cpu_audit"],
                        "baseline_predictions": config["baseline_predictions"][name],
                        "public_donor_plan_sha256": sha256(donor_path),
                        "cpu_audit_sha256": sha256(cpu_path), "parent_values_loaded_exactly": True,
                        "delta_values_loaded_exactly": case["delta"] is not None, **ZERO_WORK,
                        "resource_launch": {"path": str(launch_path),
                                            "sha256": sha256(launch_path)},
                    })
                    results[name] = {"case": case, **predict_case(
                        model, name, prepared, run, device, torch, visual, common, status,
                    )}
                finally:
                    failed = sys.exc_info()[0] is not None
                    # The legacy builder can retain a partial model even if construction raises.
                    legacy = sys.modules.get("scripts.train_uft_r2s_w24_semantic_progress_v4")
                    retained = getattr(legacy, "_LAST_MODEL", None)
                    model_ref = weakref.ref(model) if model is not None else None
                    try:
                        if model is not None:
                            release_legacy_model_reference(model)
                        elif retained is not None:
                            release_legacy_model_reference(retained)
                    finally:
                        model = retained = None
                        gc.collect()
                        torch.cuda.empty_cache()
                    if not failed and model_ref is not None and model_ref() is not None:
                        raise RuntimeError("Completed case model retained after cleanup")
                results[name]["model_collected"] = True
                result_path = run / f"{name}_result.json"
                write_json(result_path, results[name])
                for path in [identity_path, result_path,
                             *(run / f"{name}_{condition}.jsonl" for condition in CONDITIONS)]:
                    artifacts[str(path.relative_to(out))] = sha256(path)
            verify_runtime_manifest(train["runtime_dependency_manifest"])
            checked(prepared["parent"])
            check_implementation(config)
            for key in ("source_config", "source_result", "source_completion", "source_cpu_audit"):
                checked(config[key])
            for entry in config["baseline_predictions"].values():
                checked(entry)
            if (json.loads(cpu_path.read_text()) != prepared["cpu"]
                    or json.loads(donor_path.read_text()) != prepared["donor_plan"]):
                raise ValueError("CPU artifacts changed during GPU evaluation")
            write_json(out / "result.json", {
                "status": "TRAIN_VISUAL_DEPENDENCE_COMPLETED", "config_sha256": digest,
                "sample_count": 332, "cases": results, "conditions": CONDITIONS,
                "decoder_variant": "aligned_native", **ZERO_WORK, "automatic_promotion": False,
                "scope": "Historical Train-monitor only; cached visual_tokens replacement from "
                "Train-fit. No raw-image backbone forwards, independent validation, or promotion.",
            })
            artifacts.update({"cpu_audit.json": sha256(cpu_path),
                              "public_donor_plan.json": sha256(donor_path)})
            write_json(out / "completion.json", {
                "status": "COMPLETED", "config_sha256": digest,
                "result_sha256": sha256(out / "result.json"), "artifacts_sha256": artifacts,
                "sample_count": 332, **ZERO_WORK, "automatic_promotion": False,
            })
            status("COMPLETED")
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args()
    bound = load_registration(args.config, args.sha256, args.mode)
    # Force local-only loading before any model-related import or deserialization.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    install_registered_bridge(checked(bound["frozen"]["runtime_snapshot"]))

    import numpy as np
    import torch

    from agrimoe.data import ConceptVocabulary, Stage2Collator
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import train_uft_r2s_w29_unified_batch1 as w29
    from scripts import w35_visual_dependence as visual

    torch.set_num_threads(bound["config"]["torch_num_threads"])
    prepared = prepare_inputs(bound, args.sha256, torch, w29, visual, Stage2Collator,
                              ConceptVocabulary, normalize_vqa_answer)
    if args.mode == "cpu":
        out = ROOT / bound["config"]["output"]
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "public_donor_plan.json", prepared["donor_plan"])
        write_json(out / "cpu_audit.json", prepared["cpu"])
        print(json.dumps(prepared["cpu"]), flush=True)
        return
    run_gpu(bound, prepared, args.sha256, torch, np, w29, w35, visual, common)


if __name__ == "__main__":
    main()
