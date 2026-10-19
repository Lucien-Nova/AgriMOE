"""Paired all-monitor LoRA rollback with full baseline replay and no new gradients."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import weakref
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts import evaluate_w35_visual_dependence as source
from scripts.evaluate_w35_label_blind_development import append_row, checked, sha256, write_json
from scripts.w35_complete_monitor_audit import blind_monitor_batch
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge
from scripts.w35_lora_rollback import (
    assert_frozen_guard,
    assert_state_exact,
    compose_role_rollback,
    copy_state_exact,
    frozen_guard,
)
from scripts.w35_monitor_case_inference import validate_delta_header
from scripts.w35_runtime_integrity import release_legacy_model_reference, verify_runtime_manifest

CASES = ["original_adapter_lr", "original_adapter_lr_lora_step0"]
ZERO_WORK = source.ZERO_WORK
INPUT_CONFIG = ROOT / "configs/formal_comparisons/stage3/w35_visual_dependence_gpu2_v1.json"
OUTPUT = ROOT / "outputs/w35_lora_rollback_20260908_v1"


def load_registration(path: Path, digest: str, mode: str) -> tuple[dict, dict]:
    config = source.read_bound({"path": str(path), "sha256": digest})
    source.require_fields(config, {
        "status": "TRAIN_LORA_ROLLBACK_REGISTERED", "sample_count": 332,
        "cases": CASES, "rollback_role": "lora", "source_steps": [0, 10],
        "sample_request_budget": 664, "decoder_variant": "aligned_native",
        "visual_condition": "matched", "seed": 20260907, **ZERO_WORK,
        "automatic_promotion": False, "cuda_memory_fraction": .45, "torch_num_threads": 1,
        "gpu_uuid": "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0",
        "minimum_free_mib_at_launch": 24000,
    }, "LoRA rollback registration")
    expected = "" if mode == "cpu" else config["gpu_uuid"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected:
        raise PermissionError("Wrong CPU/GPU visibility")
    implementations = source.check_implementation(config)
    if not {Path(__file__).resolve(), ROOT / "scripts/w35_lora_rollback.py"} <= implementations:
        raise ValueError("Both new implementation files must be frozen")
    if checked(config["input_config"]).resolve() != INPUT_CONFIG.resolve():
        raise ValueError("Input source must be the completed visual-dependence registration")
    for key in ("output", "logdir", "gpu_lock"):
        if (not isinstance(config.get(key), str)
                or ROOT not in (ROOT / config[key]).resolve().parents):
            raise ValueError("Registered paths must stay inside the workspace")
    if ((ROOT / config["output"]).resolve() != OUTPUT.resolve()
            or (ROOT / config["gpu_lock"]).resolve().parent != (ROOT / config["logdir"]).resolve()):
        raise ValueError("Output or local lock path differs")
    bound = source.load_registration(INPUT_CONFIG, config["input_config"]["sha256"], mode)
    input_out = ROOT / bound["config"]["output"]
    for key, filename in (("input_cpu_audit", "cpu_audit.json"),
                          ("input_result", "result.json"), ("input_completion", "completion.json")):
        if checked(config[key]).resolve() != (input_out / filename).resolve():
            raise ValueError(f"{key} is not from the bound input run")
    completion = source.read_bound(config["input_completion"])
    source.require_fields(completion, {
        "status": "COMPLETED", "config_sha256": config["input_config"]["sha256"],
        "result_sha256": config["input_result"]["sha256"], "sample_count": 332,
        **ZERO_WORK, "automatic_promotion": False,
    }, "Completed source")
    for name, artifact_sha in completion["artifacts_sha256"].items():
        artifact_path = (input_out / name).resolve()
        if input_out.resolve() not in artifact_path.parents:
            raise ValueError("Source artifact escaped its directory")
        checked({"path": str(artifact_path), "sha256": artifact_sha})
    training = source.read_bound(bound["source"]["training_result"])
    snapshots = source.read_bound(config["snapshot_index"])
    if snapshots != training["arms"]["original_adapter_lr"]["snapshots"]:
        raise ValueError("Snapshot index differs from completed training")
    train_out = ROOT / bound["train"]["output"]
    if checked(config["snapshot_index"]).resolve() != (
            train_out / "original_adapter_lr_snapshots.json").resolve():
        raise ValueError("Snapshot index is not from the bound training run")
    for step in (0, 10):
        entry = config[f"step{step}"]
        matching = [s for s in snapshots if s["step"] == step]
        expected_path = (train_out / f"original_adapter_lr_step_{step:04d}_delta.pt").resolve()
        if (len(matching) != 1 or checked(entry).resolve() != expected_path
                or Path(matching[0]["path"]).resolve() != expected_path
                or entry["sha256"] != matching[0]["sha256"]):
            raise ValueError("Snapshot path/digest/step not bound to terminal training")
    return config, bound


def prepare(config, bound, digest, torch, w29, visual, collator, vocabulary, normalize):
    prepared = source.prepare_inputs(bound, config["input_config"]["sha256"], torch, w29,
                                     visual, collator, vocabulary, normalize)
    if prepared["cpu"] != source.read_bound(config["input_cpu_audit"]):
        raise ValueError("Completed source CPU audit did not replay exactly")
    parent = prepared["parent"]
    states = {}
    for step in (0, 10):
        delta = torch.load(checked(config[f"step{step}"]), map_location="cpu", weights_only=False)
        validate_delta_header(delta, {"name": "original_adapter_lr", "optimizer_updates": step},
                              bound["source"]["training_config"]["sha256"], parent)
        states[step] = delta["model_state"]
    phase_entry = bound["source"]["training_model_audits"]["original_adapter_lr"]
    phase = source.read_bound(phase_entry)["phase"]

    def role(name):
        return w29.parameter_role(name, top_decoder_layers=set())

    composite, audit = compose_role_rollback(states[0], states[10], phase, role)
    if (audit["source_tensor_audit"]["tensor_count"] != 393
            or audit["source_tensor_audit"]["parameter_count"] != 7217071
            or audit["rollback_tensor_count"] != 144
            or audit["rollback_parameter_count"] != 1843200
            or audit["changed_from_step10_tensor_count"] != 144):
        raise ValueError("Actual parent role coverage differs from the registered experiment")
    cpu = {"status": "TRAIN_LORA_ROLLBACK_CPU_PREFLIGHT_PASS", "config_sha256": digest,
           "sample_count": 332, "sample_request_budget": 664, "cases": CASES,
           "input_cpu_audit": config["input_cpu_audit"], "source_cpu_replayed_exactly": True,
           "parent": parent, "snapshot_index": config["snapshot_index"],
           "step0": config["step0"], "step10": config["step10"], "rollback": audit,
           "mode_counts": prepared["cpu"]["mode_counts"],
           "dataset_task_groups": prepared["cpu"]["dataset_task_groups"],
           "model_forwards": 0, **ZERO_WORK, "automatic_promotion": False}
    return prepared, states, composite, cpu


def predict_case(model, name, prepared, run, device, torch, visual, status, *, replay=None):
    rows, calls = [], Counter()
    before = frozen_guard(model)
    for index, (record, plan) in enumerate(zip(prepared["records"], prepared["plans"])):
        batch = blind_monitor_batch(record["sample"], prepared["collator"])
        with torch.no_grad():
            prediction, counts = visual.predict_aligned_native(
                model, batch.to(device), plan,
                score_context=lambda: torch.autocast("cuda", dtype=torch.bfloat16),
            )
        source.validate_prediction(prediction, plan)
        if set(prediction) != {"prediction", "candidates", "candidate_scores", "decoder_variant"}:
            raise ValueError("Prediction helper schema changed")
        expected = {"generation_calls": int(not prediction["candidates"]),
                    "candidate_score_calls": int(bool(prediction["candidates"]))}
        source.require_fields(counts, expected, "Aligned call accounting")
        if set(counts) != set(expected):
            raise ValueError("Unexpected forward call category")
        if replay is not None:
            source.assert_baseline_prediction(prediction, replay[index], plan)
        identity = {k: v for k, v in plan.items() if k not in {"question", "candidates"}}
        row = {**identity, **prediction}
        if "reference" in row or "answer" in row:
            raise ValueError("Reference crossed raw-output boundary")
        append_row(run / f"{name}_raw.jsonl", row)
        rows.append(row)
        calls.update(counts)
        if (index + 1) % 10 == 0 or index == 331:
            status("TRAIN_LORA_ROLLBACK_OUTPUTS", case=name, completed=index + 1, target=332)
    assert_frozen_guard(model, before)
    if len(rows) != 332 or len({r["sample_id"] for r in rows}) != 332:
        raise ValueError("Full unique monitor coverage required")
    if dict(calls) != {"generation_calls": 239, "candidate_score_calls": 93}:
        raise ValueError("Aligned-only request budget differs")
    return rows, {"sample_count": 332, "high_level_calls": dict(calls),
                  "parameters_unchanged": True, "buffers_unchanged": True,
                  "baseline_replayed_exactly": replay is not None}


def attach_references(raw, prepared):
    # An all-case, all-sample barrier, not a per-case scoring/selection step.
    if set(raw) != set(CASES) or any(len(rows) != 332 for rows in raw.values()):
        raise ValueError("Both complete fixed cases required before any reference access")
    for name in CASES:
        if [r["sample_id"] for r in raw[name]] != [p["sample_id"] for p in prepared["plans"]]:
            raise ValueError("Case identities/order differ before scoring")
    references = [r["sample"].answer for r in prepared["records"]]
    return {name: [{**row, "reference": ref} for row, ref in zip(raw[name], references)]
            for name in CASES}


def run_gpu(config, bound, prepared, states, composite, cpu, digest, torch, np, w29, w35,
            visual, common, registration):
    out = ROOT / config["output"]
    if json.loads((out / "cpu_audit.json").read_text()) != cpu:
        raise ValueError("GPU replay differs from new CPU audit")
    run = out / "gpu"
    run.mkdir(exist_ok=False)

    def status(phase, **values):
        value = {"phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(),
                 "config_sha256": digest, **ZERO_WORK, **values}
        write_json(out / "state.json", value)
        print(json.dumps(value), flush=True)

    model = None
    try:
        with source.gpu_guard(config) as resource:
            write_json(run / "resource_launch.json", {"config_sha256": digest, **resource})
            device = torch.device("cuda:0")
            torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], device=0)
            random.seed(config["seed"])
            np.random.seed(config["seed"])
            torch.manual_seed(config["seed"])
            torch.cuda.manual_seed_all(config["seed"])
            verify_runtime_manifest(bound["train"]["runtime_dependency_manifest"])
            status("LOADING_COMPLETE_PARENT")
            context = prepared["context"]
            model, model_audit = w35.build_frozen_w35(
                context["training_protocol"], context["training_audit"], prepared["parent"],
                context["original"]["artifacts"]["w35_training_protocol"]["sha256"], device,
            )
            parent_state = torch.load(checked(prepared["parent"]), map_location="cpu",
                                      weights_only=False)["model_state"]
            source.assert_loaded_state(model, parent_state, torch)
            del parent_state
            model.requires_grad_(False).eval()
            wanted = {n for n, _ in model.named_parameters()
                      if w29.parameter_role(n, top_decoder_layers=set())
                      in bound["train"]["train_phase"]["train_roles"]}
            if len(wanted) != 393 or wanted != set(states[0]):
                raise ValueError("Complete parent does not expose the exact registered 393 tensors")
            assert_state_exact(model, states[0])
            copy_state_exact(model, states[10])
            write_json(run / "identity.json", {
                "config_sha256": digest, "parent": model_audit, "step0_matches_built_parent": True,
                "step10_loaded_exactly": True, "rollback": cpu["rollback"],
                "cpu_audit_sha256": sha256(out / "cpu_audit.json"), **ZERO_WORK,
            })
            raw, case_audits = {}, {}
            raw[CASES[0]], case_audits[CASES[0]] = predict_case(
                model, CASES[0], prepared, run, device, torch, visual, status,
                replay=prepared["baselines"][CASES[0]],
            )
            assert_state_exact(model, states[10])
            lora = {n: v for n, v in states[0].items()
                    if w29.parameter_role(n, top_decoder_layers=set()) == "lora"}
            before = frozen_guard(model)
            copy_state_exact(model, lora)
            assert_state_exact(model, composite)
            assert_frozen_guard(model, before, allowed=set(lora))
            snapshot = {"format": "w35_role_composite_v1", "scope": "diagnostic; not deployable",
                        "config_sha256": digest, "parent": prepared["parent"],
                        "source_step0": config["step0"], "source_step10": config["step10"],
                        "source_training_updates": 10, "new_optimizer_updates": 0,
                        "rollback_role": "lora", "state_audit": cpu["rollback"],
                        "model_state": composite}
            torch.save(snapshot, run / "lora_step0_composite.pt")
            raw[CASES[1]], case_audits[CASES[1]] = predict_case(
                model, CASES[1], prepared, run, device, torch, visual, status,
            )
            assert_state_exact(model, composite)
            copy_state_exact(model, {n: states[10][n] for n in lora})
            assert_state_exact(model, states[10])
            write_json(run / "restoration.json", {
                "restored_exact_step10": True, "restored_tensor_count": len(lora),
                "restoration_forwards": 0, **ZERO_WORK,
            })
            rows = attach_references(raw, prepared)
            results = {}
            for name in CASES:
                for row in rows[name]:
                    append_row(run / f"{name}_scored.jsonl", row)
                results[name] = {"metrics": common.grouped_metrics(rows[name]), **case_audits[name]}
            prior = source.read_bound(config["input_result"])
            if results[CASES[0]]["metrics"] != prior["cases"][CASES[0]]["metrics"]["matched"]:
                raise ValueError("Replayed baseline metric identity failed")
            sensitivity = visual.paired_visual_summary(raw[CASES[0]], raw[CASES[1]])
            sensitivity["intervention"] = "LoRA step10 -> step0; NOT a visual intervention"
            parent_metrics = prior["cases"]["parent"]["metrics"]["matched"]
            payload = {"status": "TRAIN_LORA_ROLLBACK_COMPLETED", "config_sha256": digest,
                       "sample_count": 332, "sample_request_budget": 664, "cases": results,
                       "parent_metrics_reused_without_new_forwards": parent_metrics,
                       "label_free_prediction_sensitivity": sensitivity,
                       "all_case_raw_prediction_barrier_before_scoring": True,
                       **ZERO_WORK, "automatic_promotion": False,
                       "scope": "Historical Train-monitor diagnosis, not independent validation, "
                                "not frozen-LoRA training, not full Development/Test."}
            checked(prepared["parent"])
            for key in ("step0", "step10", "snapshot_index", "input_config", "input_cpu_audit",
                        "input_result", "input_completion"):
                checked(config[key])
            source.check_implementation(config)
            checked(registration)
            if json.loads((out / "cpu_audit.json").read_text()) != cpu:
                raise ValueError("CPU audit changed during GPU evaluation")
            verify_runtime_manifest(bound["train"]["runtime_dependency_manifest"])
        status("RELEASING_MODEL")
    except BaseException as exc:
        status("FAILED_NO_RETRY", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        failed = sys.exc_info()[0] is not None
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
            status("FAILED_NO_RETRY", error="Model retained after cleanup")
            raise RuntimeError("Model retained after cleanup")
    payload["model_collected"] = True
    write_json(out / "result.json", payload)
    artifacts = {str(path.relative_to(out)): sha256(path) for path in sorted(run.iterdir())
                 if path.is_file()}
    artifacts["cpu_audit.json"] = sha256(out / "cpu_audit.json")
    write_json(out / "completion.json", {
        "status": "COMPLETED", "config_sha256": digest,
        "result_sha256": sha256(out / "result.json"), "artifacts_sha256": artifacts,
        "sample_count": 332, **ZERO_WORK, "automatic_promotion": False,
    })
    status("COMPLETED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args()
    config, bound = load_registration(args.config, args.sha256, args.mode)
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

    torch.set_num_threads(config["torch_num_threads"])
    prepared, states, composite, cpu = prepare(
        config, bound, args.sha256, torch, w29, visual, Stage2Collator,
        ConceptVocabulary, normalize_vqa_answer,
    )
    if args.mode == "cpu":
        out = ROOT / config["output"]
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "cpu_audit.json", cpu)
        print(json.dumps(cpu), flush=True)
        return
    run_gpu(config, bound, prepared, states, composite, cpu, args.sha256, torch, np, w29,
            w35, visual, common, {"path": str(args.config), "sha256": args.sha256})


if __name__ == "__main__":
    main()
