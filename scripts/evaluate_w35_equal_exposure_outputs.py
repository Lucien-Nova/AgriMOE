"""Complete, reference-free outputs for all attained common-exposure snapshots."""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import random
import weakref
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts import evaluate_w35_visual_dependence as source
from scripts import run_w35_equal_exposure_gpu2 as training_runner
from scripts import w35_equal_exposure_outputs as contract
from scripts.evaluate_w35_label_blind_development import append_row, checked, sha256, write_json
from scripts.w35_complete_monitor_audit import public_monitor_plan
from scripts.w35_delta_tensor_audit import validate_delta_tensors
from scripts.w35_equal_exposure import ACCUMULATION, ARMS, CHECK_EXPOSURES
from scripts.w35_equal_exposure_report import OUTPUT_REVIEW_POLICY
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge
from scripts.w35_lora_rollback import assert_state_exact, copy_state_exact, state_digest
from scripts.w35_runtime_integrity import (
    release_legacy_model_reference,
    validate_bound_artifact,
    verify_runtime_manifest,
)

TRAIN_CONFIG = ROOT / "configs/formal_comparisons/stage3/w35_equal_exposure_gpu2_v1.json"
TRAIN_SHA = "d84d9a7e74c933fcc4580b15010c3e1969a5727e55aad86c80334f8ab989c25b"
PUBLIC_CONFIG = ROOT / "configs/formal_comparisons/stage3/w35_visual_dependence_gpu2_v1.json"
PUBLIC_SHA = "8fcee59d1f166d4f4d6f45808145835e7a57d29172f6f156723aaa5524f36498"
ZERO_WORK = {"parameter_updates": 0, "development_forwards": 0, "test_forwards": 0}
FIXED = {
    "status": "TRAIN_EQUAL_EXPOSURE_OUTPUTS_REGISTERED",
    "sample_count": 332,
    "decoder_variant": "aligned_native",
    "case_policy": "parent_and_all_common_exposures",
    "automatic_promotion": False,
    "automatic_training": False,
    "candidate_policy": "report_all; no automatic Development or weight replacement",
    "output_review_policy": OUTPUT_REVIEW_POLICY,
    "gpu_uuid": "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0",
    "cuda_memory_fraction": 0.45,
    "minimum_free_mib_at_launch": 24000,
    "minimum_free_mib_runtime": 3072,
    "seed": 20260907,
    **ZERO_WORK,
}


def validate_training_cleanup(cleanup: dict) -> None:
    source.require_fields(
        cleanup,
        {"legacy_reference_cleared": True, "model_collected": True},
        "Original training model collection guard",
    )
    for key in ("cuda_allocated_bytes", "cuda_reserved_bytes"):
        if type(cleanup.get(key)) is not int or cleanup[key] < 0:
            raise ValueError("Training allocator observations must be nonnegative integers")
    if cleanup["cuda_reserved_bytes"] < cleanup["cuda_allocated_bytes"]:
        raise ValueError("Reserved allocator memory cannot be smaller than allocated memory")


def validate_ce_replay(summary: dict, before: dict, reports: dict, policy: dict) -> None:
    """Reproduce the frozen CE guard, independently of generated-output scores."""
    history = summary["monitor_history"]
    baseline = training_runner.monitor_metrics(before)
    if (
        before["count"] != 332
        or summary["before"]["monitor"] != before["means"]
        or history[0] != {"step": 0, "exposures": 0, "metrics": baseline, "parent_reference": True}
    ):
        raise ValueError("Complete CE parent history differs")
    snapshots = summary["snapshots"]
    if [r["exposures"] for r in snapshots[1:]] != [
        e for e in CHECK_EXPOSURES if e <= summary["sample_exposures"]
    ] or len(history) != len(snapshots):
        raise ValueError("Complete ordered CE boundary history required")
    if set(reports) != {s["step"] for s in snapshots[1:]}:
        raise ValueError("Every CE checkpoint report must be bound")
    best, best_step, stale, stopped = baseline, 0, 0, False
    for event, snapshot in zip(history[1:], snapshots[1:]):
        report = reports[snapshot["step"]]
        if (
            stopped
            or report["count"] != 332
            or report["by_task_mode"].keys() != before["by_task_mode"].keys()
            or event["snapshot"] != snapshot
        ):
            raise ValueError("CE coverage, stop boundary or snapshot differs")
        current = training_runner.monitor_metrics(report)
        decision = training_runner.early_stop_decision(baseline, best, current, stale, policy)
        stale, stopped = decision["stale_evaluations"], decision["stop"]
        if decision["improved"]:
            best, best_step = current, snapshot["step"]
        source.require_fields(
            event,
            {
                "step": snapshot["step"],
                "exposures": snapshot["exposures"],
                "metrics": current,
                "best_step": best_step,
                **decision,
            },
            "Original CE decision replay",
        )
    reason = history[-1]["reason"] if stopped else "budget_or_unique_coverage_exhausted"
    if not stopped and summary["sample_exposures"] != CHECK_EXPOSURES[-1]:
        raise ValueError("Training ended before its budget without a CE stop")
    source.require_fields(
        summary,
        {
            "best_step": best_step,
            "best_exposures": best_step * summary["accumulation"],
            "best_monitor_metrics": best,
            "stop_reason": reason,
            "engineering_checks_passed": all(summary["checks"].values()),
            "monitor_candidate_available": best_step > 0 and all(summary["checks"].values()),
        },
        "Terminal original CE selection",
    )


def load_registration(path: Path, digest: str, mode: str):
    if mode not in ("cpu", "gpu"):
        raise ValueError("Unknown mode")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != ("" if mode == "cpu" else FIXED["gpu_uuid"]):
        raise PermissionError("Wrong CPU/GPU visibility")
    config = source.read_bound({"path": str(path), "sha256": digest})
    source.require_fields(config, FIXED, "Fixed equal-exposure outputs")
    for key, expected_path, expected_sha in (
        ("training_config", TRAIN_CONFIG, TRAIN_SHA),
        ("public_source_config", PUBLIC_CONFIG, PUBLIC_SHA),
    ):
        if checked(config[key]).resolve() != expected_path or config[key]["sha256"] != expected_sha:
            raise ValueError("Wrong registered source chain")
    required = {
        Path(__file__).resolve(),
        ROOT / "scripts/w35_equal_exposure_outputs.py",
        ROOT / "tests/test_w35_equal_exposure_outputs.py",
        ROOT / "tests/test_w35_equal_exposure_output_runner.py",
        ROOT / "scripts/evaluate_w35_lora_rollback.py",
        ROOT / "scripts/w35_lora_rollback.py",
        ROOT / "scripts/w35_delta_tensor_audit.py",
        ROOT / "scripts/report_w35_equal_exposure_outputs.py",
        ROOT / "scripts/w35_equal_exposure_report.py",
        ROOT / "tests/test_w35_equal_exposure_report.py",
        ROOT / "tests/test_w35_equal_exposure_report_runner.py",
        ROOT / "scripts/report_w35_lora_rollback.py",
        ROOT / "scripts/queue_w35_equal_exposure_outputs.py",
        ROOT / "tests/test_w35_equal_exposure_queue.py",
    }
    if not required <= source.check_implementation(config):
        raise ValueError("Output implementation, reused loop and tests must be bound")
    if checked(config["protocol"]).resolve() != (
        ROOT / "outputs/w35_equal_exposure_audit_20260908_v1/protocol.md"
    ) or checked(config["followup_request"]).resolve() != (
        ROOT / "configs/formal_comparisons/stage3/w35_equal_exposure_followup_gpu2_v1.json"
    ):
        raise ValueError("Wrong registered output review/followup identity")
    request = source.read_bound(config["followup_request"])
    source.require_fields(
        request,
        {
            "status": "EQUAL_EXPOSURE_SINGLE_FOLLOWUP_REGISTERED",
            "output_fixed": FIXED,
            "protocol": config["protocol"],
            "implementation": config["implementation"],
            "automatic_training": False,
            "automatic_promotion": False,
        },
        "Output review declared before snapshot-output scoring",
    )
    train = training_runner.verify_config(TRAIN_CONFIG, TRAIN_SHA)
    if config["allowed_cotenant"] != train["allowed_cotenant"]:
        raise ValueError("Cotenant identity cannot change between registered stages")
    train_out, train_cpu = ROOT / train["output"], ROOT / train["audit_output"]
    for key, expected in (
        ("training_result", train_out / "result.json"),
        ("training_completion", train_out / "completion.json"),
        ("training_cpu_audit", train_cpu / "audit.json"),
        ("training_pack", train_cpu / "small_train_pack.pt"),
    ):
        if checked(config[key]).resolve() != expected:
            raise ValueError("Wrong training artifact path")
    cpu = source.read_bound(config["training_cpu_audit"])
    source.require_fields(
        cpu,
        {
            "status": "EQUAL_EXPOSURE_CPU_PREFLIGHT_PASS",
            "config_sha256": TRAIN_SHA,
            "small_pack_sha256": config["training_pack"]["sha256"],
            "counts": {"fit": 1449, "monitor": 332, "fit_probe": 52},
        },
        "Training CPU identity",
    )
    result, completion = (
        source.read_bound(config[k]) for k in ("training_result", "training_completion")
    )
    source.require_fields(
        completion,
        {
            "status": "TRAIN_EQUAL_EXPOSURE_CONTROLLED_COMPLETED",
            "config_sha256": TRAIN_SHA,
            "result_sha256": config["training_result"]["sha256"],
            "optimizer_updates": result["optimizer_updates"],
            "development_forwards": 0,
            "test_forwards": 0,
        },
        "Terminal training identity",
    )
    cases = contract.build_output_cases(result, TRAIN_SHA, train_out)
    if config["cases"] != cases or config["sample_request_budget"] != 332 * len(cases):
        raise ValueError("All and only attained common-exposure cases must be evaluated")
    if set(config["training_files"]) != set(ARMS):
        raise ValueError("Both arms' terminal evidence required")
    for arm in ARMS:
        files = config["training_files"][arm]
        suffixes = {
            "phase": "model_audit.json",
            "training": "training.jsonl",
            "plan": "exposure_plan.json",
            "snapshots": "snapshots.json",
            "step0": "step_0000_delta.pt",
            "monitor_before": "monitor_before.json",
            "monitor_history": "monitor_history.jsonl",
            "cleanup": "cleanup.json",
        }
        if set(files) != {*suffixes, "monitor_reports"}:
            raise ValueError("Incomplete training evidence")
        for key, suffix in suffixes.items():
            if checked(files[key]).resolve() != train_out / f"{arm}_{suffix}":
                raise ValueError("Unexpected arm artifact")
        snapshots = source.read_bound(files["snapshots"])
        if snapshots != result["arms"][arm]["snapshots"]:
            raise ValueError("Snapshot index differs from terminal training result")
        reports = files["monitor_reports"]
        if set(reports) != {str(s["step"]) for s in snapshots[1:]}:
            raise ValueError("Incomplete bound CE checkpoint reports")
        for step, entry in reports.items():
            if checked(entry).resolve() != train_out / f"{arm}_monitor_step_{int(step):04d}.json":
                raise ValueError("Wrong CE report path")
        before = source.read_bound(files["monitor_before"])
        if before != source.read_bound(train["historical_baseline_monitor"]):
            raise ValueError("Initial full CE baseline did not replay")
        history = [
            json.loads(line) for line in checked(files["monitor_history"]).read_text().splitlines()
        ]
        if history != result["arms"][arm]["monitor_history"][1:]:
            raise ValueError("Raw CE history differs from terminal result")
        validate_ce_replay(
            result["arms"][arm],
            before,
            {int(step): source.read_bound(entry) for step, entry in reports.items()},
            train["early_stopping"],
        )
        validate_training_cleanup(source.read_bound(files["cleanup"]))
        for snapshot in snapshots:
            if (
                checked(snapshot).resolve()
                != train_out / f"{arm}_step_{snapshot['step']:04d}_delta.pt"
            ):
                raise ValueError("Snapshot file identity differs")
        if files["step0"]["sha256"] != snapshots[0]["sha256"] or snapshots[0]["step"] != 0:
            raise ValueError("Missing bound parent step0")
        plan = source.read_bound(files["plan"])
        if plan != cpu["exposure_schedules"][arm]:
            raise ValueError("Training plan differs from CPU plan")
        logs = [json.loads(line) for line in checked(files["training"]).read_text().splitlines()]
        count = result["arms"][arm]["optimizer_updates"]
        if (
            type(count) is not int
            or count < 1
            or result["arms"][arm]["sample_exposures"] != count * ACCUMULATION[arm]
            or snapshots[-1]["step"] != count
        ):
            raise ValueError("Terminal exposure/update/snapshot accounting differs")
        if len(logs) != count or [row["step"] for row in logs] != list(range(1, count + 1)):
            raise ValueError("Incomplete contiguous training log")
        if any(len(row["samples"]) != ACCUMULATION[arm] for row in logs):
            raise ValueError("Actual gradient accumulation differs")
        actual = [sample["sample_id"] for row in logs for sample in row["samples"]]
        if actual != plan["ordered_sample_ids"][: count * ACCUMULATION[arm]]:
            raise ValueError("Actual exposures differ from fixed prefix")
        rates = cpu["phases"][arm]["learning_rates"]
        if any(row["learning_rates"] != rates for row in logs):
            raise ValueError("Actual paired low learning rates differ")
    if (
        type(result["optimizer_updates"]) is not int
        or result["optimizer_updates"] != sum(result["arms"][a]["optimizer_updates"] for a in ARMS)
        or result["optimizer_updates"] > train["maximum_optimizer_updates"]
    ):
        raise ValueError("Aggregate optimizer accounting differs from the training budget")
    bound = source.load_registration(PUBLIC_CONFIG, PUBLIC_SHA, mode)
    if config["parent_predictions"] != bound["config"]["baseline_predictions"]["parent"]:
        raise ValueError("Parent output replay source changed")
    if config["parent_metrics_result"] != bound["config"]["source_result"]:
        raise ValueError("Original parent metric replay identity changed")
    expected_paths = {
        "output": "outputs/w35_equal_exposure_monitor_outputs_20260908_v1",
        "logdir": "logs/w35_equal_exposure_monitor_outputs_20260908_v1",
        "gpu_lock": "logs/w35_equal_exposure_monitor_outputs_20260908_v1/run.lock",
    }
    for key, value in expected_paths.items():
        if config[key] != value or (ROOT / value).resolve() != ROOT / value:
            raise ValueError("Separate output paths required")
    return config, train, result, bound, cases


def prepare(config, train, result, bound, cases, digest, torch, w29, vocabulary, collator_class):
    pack = torch.load(checked(config["training_pack"]), map_location="cpu", weights_only=False)
    if pack["config_sha256"] != TRAIN_SHA:
        raise ValueError("New Train pack registration changed")
    context = pack["context"]
    if context["original"] != source.read_bound(bound["frozen"]["original_protocol"]):
        raise ValueError("Original frozen parent protocol differs")
    manifest = source.read_bound(train["runtime_dependency_manifest"])
    parent = context["original"]["artifacts"]["w35_checkpoint"]
    validate_bound_artifact(parent, manifest)
    for key in ("w24_protocol", "w25_protocol", "w24_checkpoint", "w25_checkpoint"):
        validate_bound_artifact(context["training_audit"]["parents"][key], manifest)
    protocol = w29.read_protocol(
        checked(context["original"]["artifacts"]["parent_training_protocol"])
    )
    w29.validate_protocol_shape(protocol)
    if protocol != context["training_protocol"]:
        raise ValueError("Packed model construction differs from original source")
    records = pack["arms"][ARMS[0]]["monitor"]
    dictionary = {
        key: {
            "canonical": tuple(v["canonical"] for v in values),
            "aligned": tuple(v["train_fit_surface"] for v in values),
        }
        for key, values in bound["source_audit"]["train_fit_surface_dictionary"].items()
    }
    plans = [public_monitor_plan(r["sample"], r["metadata"], dictionary) for r in records]
    if (
        len(records) != 332
        or plans != bound["plans"]
        or len({p["sample_id"] for p in plans}) != 332
    ):
        raise ValueError("Complete public monitor input plan did not replay")
    collator = collator_class(
        vocabulary.load(
            validate_bound_artifact(
                context["training_audit"]["training_inputs"]["concept_vocabulary"],
                manifest,
            )
        )
    )
    states, audits, zeros = {}, {}, {}
    for arm in ARMS:
        phase = source.read_bound(config["training_files"][arm]["phase"])["phase"]
        if (
            phase["roles"] != train["train_phase"]["train_roles"]
            or phase["top_decoder_layers"]
            or not phase["router_locked"]
        ):
            raise ValueError("Unregistered training role set")
        arm_cases = [c for c in cases if c["arm"] == arm]
        entries = [("step0", 0, 0, config["training_files"][arm]["step0"])] + [
            (c["name"], c["optimizer_updates"], c["sample_exposures"], c["delta"])
            for c in arm_cases
        ]
        for name, step, exposures, entry in entries:
            payload = torch.load(checked(entry), map_location="cpu", weights_only=False)
            contract.validate_snapshot_header(
                payload, arm=arm, step=step, exposures=exposures, train_sha=TRAIN_SHA, parent=parent
            )
            state = payload["model_state"]
            audit = validate_delta_tensors(
                state, phase, lambda n: w29.parameter_role(n, top_decoder_layers=set())
            )
            if audit["tensor_count"] != 393 or audit["parameter_count"] != 7217071:
                raise ValueError("Complete 393-tensor/7217071-parameter delta required")
            if name == "step0":
                zeros[arm] = state
            else:
                if list(state) != list(zeros[arm]) or any(
                    state[n].shape != zeros[arm][n].shape for n in state
                ):
                    raise ValueError("Delta shape/order differs from parent")
                states[name] = state
                audits[name] = {**audit, "state_sha256": state_digest(state)}
    if list(zeros[ARMS[0]]) != list(zeros[ARMS[1]]) or any(
        not torch.equal(zeros[ARMS[0]][n], zeros[ARMS[1]][n]) for n in zeros[ARMS[0]]
    ):
        raise ValueError("Paired training arms started from different weights")
    cpu = {
        "status": "EQUAL_EXPOSURE_OUTPUTS_CPU_PREFLIGHT_PASS",
        "config_sha256": digest,
        "sample_count": 332,
        "cases": cases,
        "parent": parent,
        "sample_request_budget": 332 * len(cases),
        "public_input_plan_replayed": True,
        "mode_counts": dict(Counter(p["answer_mode"] for p in plans)),
        "dataset_task_groups": len({(p["dataset"], p["task_category"]) for p in plans}),
        "delta_audits": audits,
        "common_exposures": result["common_exposures"],
        "training_cleanup_observations": {
            arm: source.read_bound(config["training_files"][arm]["cleanup"]) for arm in ARMS
        },
        "step0_state_sha256": state_digest(zeros[ARMS[0]]),
        "model_forwards": 0,
        **ZERO_WORK,
    }
    return {
        "context": context,
        "parent": parent,
        "records": records,
        "plans": plans,
        "collator": collator,
        "states": states,
        "step0": zeros[ARMS[0]],
        "cpu": cpu,
        "parent_baseline": source.baseline_rows(config["parent_predictions"], plans),
    }


def attach_references(raw: dict, cases: list, prepared: dict) -> dict:
    names = [c["name"] for c in cases]
    ids = [p["sample_id"] for p in prepared["plans"]]
    if len(ids) != 332 or len(set(ids)) != 332 or set(raw) != set(names):
        raise ValueError("Every fixed full case required before reference scoring")
    for name in names:
        if [r["sample_id"] for r in raw[name]] != ids or any(
            "reference" in row or "answer" in row for row in raw[name]
        ):
            raise ValueError("Complete unique reference-free output order required")
    references = [r["sample"].answer for r in prepared["records"]]
    if len(references) != 332:
        raise ValueError("Missing original complete reference cohort")
    return {
        name: [{**row, "reference": ref} for row, ref in zip(raw[name], references)]
        for name in names
    }


def run_gpu(config, train, training, cases, prepared, digest, torch, np, w29, w35, visual, common):
    from scripts.evaluate_w35_lora_rollback import predict_case

    out = ROOT / config["output"]
    if (
        source.read_bound(
            {"path": str(out / "cpu_audit.json"), "sha256": config["cpu_audit_sha256"]}
        )
        != prepared["cpu"]
    ):
        raise ValueError("New complete CPU preflight did not replay")
    (ROOT / config["logdir"]).mkdir(parents=True, exist_ok=True)
    guard = (ROOT / config["gpu_lock"]).open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    launch = training_runner.ensure_gpu(config, starting=True)
    run = out / "gpu"
    run.mkdir(exist_ok=False)
    write_json(run / "resource_launch.json", launch)

    def status(phase, **values):
        value = {
            "phase": phase,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "config_sha256": digest,
            **ZERO_WORK,
            **values,
        }
        write_json(out / "state.json", value)
        print(json.dumps(value), flush=True)

    def progress(_legacy_phase, **values):
        training_runner.ensure_gpu(config, starting=False)
        status("TRAIN_EQUAL_EXPOSURE_FROZEN_OUTPUTS", **values)

    model = None
    try:
        torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], device=0)
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        verify_runtime_manifest(train["runtime_dependency_manifest"])
        status("LOADING_FROZEN_PARENT")
        context = prepared["context"]
        device = torch.device("cuda:0")
        model, model_audit = w35.build_frozen_w35(
            context["training_protocol"],
            context["training_audit"],
            prepared["parent"],
            context["original"]["artifacts"]["w35_training_protocol"]["sha256"],
            device,
        )
        parent_state = torch.load(
            checked(prepared["parent"]), map_location="cpu", weights_only=False
        )["model_state"]
        source.assert_loaded_state(model, parent_state, torch)
        del parent_state
        model.requires_grad_(False).eval()
        wanted = {
            n
            for n, _ in model.named_parameters()
            if w29.parameter_role(n, top_decoder_layers=set())
            in train["train_phase"]["train_roles"]
        }
        if wanted != set(prepared["step0"]) or len(wanted) != 393:
            raise ValueError("Complete initial parent role tensor roster differs")
        assert_state_exact(model, prepared["step0"])
        write_json(
            run / "model_identity.json",
            {
                "model": model_audit,
                "parent": prepared["parent"],
                "step0_exact": True,
                "config_sha256": digest,
            },
        )
        raw, case_results = {}, {}
        for case in cases:
            name = case["name"]
            if case["delta"] is not None:
                checked(case["delta"])
                copy_state_exact(model, prepared["states"][name])
            raw[name], case_results[name] = predict_case(
                model,
                name,
                prepared,
                run,
                device,
                torch,
                visual,
                progress,
                replay=prepared["parent_baseline"] if name == "parent" else None,
            )
        model_ref = weakref.ref(model)
        release_legacy_model_reference(model)
        del model
        model = None
        gc.collect()
        torch.cuda.empty_cache()
        if model_ref() is not None:
            raise RuntimeError("Frozen model retained after complete inference")
        hashes = {
            f"gpu/{c['name']}_raw.jsonl": sha256(run / f"{c['name']}_raw.jsonl") for c in cases
        }
        for case in cases:
            path = run / f"{case['name']}_raw.jsonl"
            if [json.loads(line) for line in path.read_text().splitlines()] != raw[case["name"]]:
                raise ValueError("Saved raw output differs from complete inference values")
        write_json(
            out / "public_output_barrier.json",
            {
                "status": "ALL_COMMON_CASES_SAVED_BEFORE_REFERENCE_SCORING",
                "config_sha256": digest,
                "sample_count": 332,
                "cases": cases,
                "artifacts_sha256": hashes,
                **ZERO_WORK,
            },
        )
        for path, expected in hashes.items():
            checked({"path": str(out / path), "sha256": expected})
        scored = attach_references(raw, cases, prepared)
        metrics = {name: common.grouped_metrics(rows) for name, rows in scored.items()}
        expected_parent = source.read_bound(config["parent_metrics_result"])["cases"]["parent"][
            "metrics"
        ]["aligned_native"]
        if metrics["parent"] != expected_parent:
            raise ValueError("Original complete parent formal metrics did not replay")
        for name, rows in scored.items():
            for row in rows:
                append_row(run / f"{name}_scored.jsonl", row)
        # Original training/output files and source implementations must still match registration.
        load_registration(Path(config["registration_path"]), digest, "gpu")
        result = {
            "status": "EQUAL_EXPOSURE_COMPLETE_MONITOR_OUTPUTS_COMPLETED",
            "config_sha256": digest,
            "sample_count": 332,
            "cases": cases,
            "common_exposures": training["common_exposures"],
            "metrics": metrics,
            "case_audits": case_results,
            "model_collected": True,
            "sample_requests": 332 * len(cases),
            "internal_autoregressive_calls": "not instrumented",
            "automatic_promotion": False,
            **ZERO_WORK,
        }
        write_json(out / "result.json", result)
        artifacts = {
            str(p.relative_to(out)): sha256(p)
            for p in sorted(out.rglob("*"))
            if p.is_file() and p.name != "state.json"
        }
        write_json(
            out / "completion.json",
            {
                "status": "COMPLETED",
                "config_sha256": digest,
                "artifacts_sha256": artifacts,
                "sample_count": 332,
                "cases": cases,
                **ZERO_WORK,
            },
        )
        status("COMPLETED_REQUIRES_FULL_GATE_REVIEW")
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if model is not None:
            release_legacy_model_reference(model)
            del model
            gc.collect()
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args()
    config, train, result, bound, cases = load_registration(args.config, args.sha256, args.mode)
    install_registered_bridge(checked(bound["frozen"]["runtime_snapshot"]))
    import numpy as np
    import torch

    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import train_uft_r2s_w29_unified_batch1 as w29
    from scripts import w35_visual_dependence as visual

    prepared = prepare(
        config,
        train,
        result,
        bound,
        cases,
        args.sha256,
        torch,
        w29,
        ConceptVocabulary,
        VisionLanguageCollator,
    )
    out = ROOT / config["output"]
    if args.mode == "cpu":
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "cpu_audit.json", prepared["cpu"])
        write_json(
            out / "state.json",
            {
                "phase": "CPU_PREFLIGHT_PASS",
                "config_sha256": args.sha256,
                "cpu_audit_sha256": sha256(out / "cpu_audit.json"),
            },
        )
        print(
            json.dumps(
                {
                    "status": prepared["cpu"]["status"],
                    "case_count": len(cases),
                    "sample_request_budget": 332 * len(cases),
                    "model_forwards": 0,
                    **ZERO_WORK,
                }
            )
        )
    else:
        state = json.loads((out / "state.json").read_text())
        source.require_fields(
            state, {"phase": "CPU_PREFLIGHT_PASS", "config_sha256": args.sha256}, "CPU pass"
        )
        config = {
            **config,
            "cpu_audit_sha256": state["cpu_audit_sha256"],
            "registration_path": str(args.config.resolve()),
        }
        run_gpu(
            config, train, result, cases, prepared, args.sha256, torch, np, w29, w35, visual, common
        )


if __name__ == "__main__":
    main()
