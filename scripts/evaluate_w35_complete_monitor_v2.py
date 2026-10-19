"""Frozen common-step LR output audit on all historical Train-monitor modes, never Test."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import weakref
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts.evaluate_w35_label_blind_development import append_row, checked, sha256, write_json
from scripts.run_w35_lr_control_gpu2_v3 import verify_config
from scripts.w35_complete_monitor_audit import (
    TOKEN_LIMITS,
    blind_monitor_batch,
    common_step_cases,
    public_monitor_plan,
)
from scripts.w35_delta_tensor_audit import validate_delta_tensors
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge
from scripts.w35_monitor_case_inference import (
    predict_public_variants,
    validate_delta_header,
    validate_plan_rebinding,
)
from scripts.w35_runtime_integrity import release_legacy_model_reference, verify_runtime_manifest
from scripts.w35_structured_output_audit import VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args()
    c = json.loads(checked({"path": str(args.config), "sha256": args.sha256}).read_text())
    fixed = {"status": "COMPLETE_MONITOR_FROZEN_OUTPUTS_REGISTERED", "sample_count": 332,
             "parameter_updates": 0, "development_forwards": 0, "test_forwards": 0,
             "automatic_promotion": False, "variants": list(VARIANTS),
             "token_limits": TOKEN_LIMITS, "seed": 20260907, "cuda_memory_fraction": .45,
             "gpu_uuid": "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0"}
    if any(c.get(k) != v for k, v in fixed.items()):
        raise PermissionError("Unregistered complete-monitor output scope")
    expected_device = "" if args.mode == "cpu" else c["gpu_uuid"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected_device:
        raise PermissionError("Wrong CPU/GPU visibility")
    for entry in c["implementation"]:
        checked(entry)
    train = verify_config(checked(c["training_config"]), c["training_config"]["sha256"])
    training = json.loads(checked(c["training_result"]).read_text())
    completion = json.loads(checked(c["training_completion"]).read_text())
    if (completion["status"] != "TRAIN_LR_ONLY_CONTROLLED_COMPLETED"
            or completion["config_sha256"] != c["training_config"]["sha256"]
            or completion["result_sha256"] != c["training_result"]["sha256"]
            or completion["optimizer_updates"] != training["optimizer_updates"]
            or completion["development_forwards"] != 0 or completion["test_forwards"] != 0):
        raise ValueError("Terminal training completion does not match the registered result")
    cases = common_step_cases(training, c["training_config"]["sha256"], ROOT / train["output"])
    if c["cases"] != cases:
        raise ValueError("Evaluate all predeclared common-step cases, not selected last steps")
    for case in cases:
        if case["delta"] is not None:
            checked(case["delta"])
    old_plan_config = json.loads(checked(c["input_plan_config"]).read_text())
    old_training = json.loads(checked(old_plan_config["training_config"]).read_text())
    validate_plan_rebinding(old_training, train)
    for entry in old_plan_config["implementation"]:
        checked(entry)
    plan_audit = json.loads(checked(c["input_plan_audit"]).read_text())
    if (plan_audit["status"] != "COMPLETE_TRAIN_MONITOR_CPU_PREFLIGHT_PASS"
            or plan_audit["config_sha256"] != c["input_plan_config"]["sha256"]
            or plan_audit["training_config"] != old_plan_config["training_config"]
            or plan_audit["public_plan_sha256"] != c["input_plan"]["sha256"]):
        raise ValueError("Original CPU input plan identity changed")
    plans = json.loads(checked(c["input_plan"]).read_text())
    audit_path = checked(train["parent_audit"])
    source_audit = json.loads(audit_path.read_text())
    pack_path = checked(plan_audit["source_pack"])
    if (pack_path.resolve() != (audit_path.parent / "small_train_pack.pt").resolve()
            or plan_audit["source_pack"]["sha256"] != source_audit["small_pack_sha256"]):
        raise ValueError("Input plan is not the unchanged source Train pack")
    frozen = json.loads(checked(train["frozen_config"]).read_text())
    install_registered_bridge(checked(frozen["runtime_snapshot"]))

    import numpy as np
    import torch

    from agrimoe.data import ConceptVocabulary, Stage2Collator
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import train_uft_r2s_w29_unified_batch1 as w29

    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    if pack["config_sha256"] != train["controlled_parent_config"]["sha256"]:
        raise ValueError("Source pack registration mismatch")
    context = pack["context"]
    parent = context["original"]["artifacts"]["w35_checkpoint"]
    checked(parent)
    groups_path = checked(context["training_audit"]["parents"]["train_only_candidate_audit"])
    if sha256(groups_path) != plan_audit["candidate_source_sha256"]:
        raise ValueError("Candidate source changed since public input preflight")
    groups = w29.load_candidate_groups(json.loads(groups_path.read_text()))
    dictionaries = {}
    for key, group in groups.items():
        canonical = tuple(v for v, _ in group["candidates"])
        surfaces = source_audit["train_fit_surface_dictionary"][key]
        if tuple(v["canonical"] for v in surfaces) != canonical:
            raise ValueError("Train-derived surface dictionary changed")
        aligned = tuple(v["train_fit_surface"] for v in surfaces)
        if ([normalize_vqa_answer(v) for v in canonical]
                != [normalize_vqa_answer(v) for v in aligned]):
            raise ValueError("Candidate semantic meanings changed")
        dictionaries[key] = {"canonical": canonical, "aligned": aligned}
    records = pack["arms"]["format_aligned"]["monitor"]
    replay = [public_monitor_plan(r["sample"], r["metadata"], dictionaries) for r in records]
    if replay != plans or len(plans) != 332 or len({r["sample_id"] for r in plans}) != 332:
        raise ValueError("Full public input plan did not replay exactly")
    collator = Stage2Collator(ConceptVocabulary.load(checked(
        context["training_audit"]["training_inputs"]["concept_vocabulary"]
    )))
    delta_audits = []
    for case in cases:
        if case["delta"] is None:
            continue
        delta = torch.load(checked(case["delta"]), map_location="cpu", weights_only=False)
        validate_delta_header(delta, case, c["training_config"]["sha256"], parent)
        state = delta["model_state"]
        phase_audit = json.loads(checked(c["training_model_audits"][case["name"]]).read_text())
        if (phase_audit["phase"]["roles"] != train["train_phase"]["train_roles"]
                or phase_audit["phase"]["top_decoder_layers"]):
            raise ValueError("Training role audit does not match adapter-only registration")
        tensor_audit = validate_delta_tensors(
            state, phase_audit["phase"],
            lambda name: w29.parameter_role(name, top_decoder_layers=set()),
        )
        delta_audits.append({"case": case["name"], **tensor_audit})
        del delta, state
    cpu = {"config_sha256": args.sha256, "input_plan_replayed_exactly": True,
           "sample_count": len(plans), "input_plan": c["input_plan"], "cases": cases,
           "plan_rebinding": {"from": old_plan_config["training_config"],
                              "to": c["training_config"], "scientific_fields_unchanged": True},
           "mode_counts": dict(Counter(r["answer_mode"] for r in plans)),
           "dataset_task_groups": plan_audit["dataset_task_groups"],
           "delta_audits": delta_audits, "model_forwards": 0, "parameter_updates": 0}
    out = ROOT / c["output"]
    if args.mode == "cpu":
        for record in records:
            blind_monitor_batch(record["sample"], collator)
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "cpu_audit.json", cpu)
        print(json.dumps(cpu), flush=True)
        return
    if json.loads((out / "cpu_audit.json").read_text()) != cpu:
        raise ValueError("GPU replay differs from bound CPU case/input preflight")
    run = out / "gpu"
    run.mkdir(parents=True, exist_ok=False)

    def status(phase, **values):
        state = {"phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(),
                 "config_sha256": args.sha256, "parameter_updates": 0,
                 "development_forwards": 0, "test_forwards": 0, **values}
        write_json(out / "state.json", state)
        print(json.dumps(state), flush=True)

    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(c["cuda_memory_fraction"], device=0)
    results = {}
    try:
        for case in cases:
            name = case["name"]
            status("LOADING_FROZEN_CASE", case=name)
            verify_runtime_manifest(train["runtime_dependency_manifest"])
            random.seed(c["seed"])
            np.random.seed(c["seed"])
            torch.manual_seed(c["seed"])
            torch.cuda.manual_seed_all(c["seed"])
            model, model_audit = w35.build_frozen_w35(
                context["training_protocol"], context["training_audit"], parent,
                context["original"]["artifacts"]["w35_training_protocol"]["sha256"], device,
            )
            if case["delta"] is not None:
                delta = torch.load(checked(case["delta"]), map_location="cpu", weights_only=False)
                validate_delta_header(delta, case, c["training_config"]["sha256"], parent)
                wanted = {n for n, _ in model.named_parameters()
                          if w29.parameter_role(n, top_decoder_layers=set())
                          in train["train_phase"]["train_roles"]}
                if set(delta["model_state"]) != wanted:
                    raise ValueError("Delta is not exactly the registered five-role parameter set")
                w29.load_trainable_state(model, delta["model_state"])
                for n, p in model.named_parameters():
                    if n in wanted and not torch.equal(p.detach().cpu(), delta["model_state"][n]):
                        raise ValueError("Loaded delta value differs")
                del delta
            model.requires_grad_(False).eval()
            versions = {n: p._version for n, p in model.named_parameters()}
            write_json(run / f"{name}_identity.json", {"case": case, "parent": model_audit})
            rows = {v: [] for v in VARIANTS}
            calls = Counter()
            for i, (record, plan) in enumerate(zip(records, plans)):
                batch = blind_monitor_batch(record["sample"], collator).to(device)
                with torch.no_grad():
                    predictions, row_calls = predict_public_variants(
                        model, batch, plan,
                        score_context=lambda: torch.autocast("cuda", dtype=torch.bfloat16),
                    )
                calls.update(row_calls)
                # Only attach gold after every variant has produced its fixed output.
                identity = {k: v for k, v in plan.items() if k not in {"question", "candidates"}}
                identity["reference"] = record["sample"].answer
                for variant, prediction in predictions.items():
                    row = {**identity, **prediction}
                    append_row(run / f"{name}_{variant}.jsonl", row)
                    rows[variant].append(row)
                if (i + 1) % 10 == 0 or i + 1 == len(records):
                    status("COMPLETE_MONITOR_OUTPUTS", case=name, completed=i + 1, target=332)
            if (versions != {n: p._version for n, p in model.named_parameters()}
                    or any(p.requires_grad for p in model.parameters())):
                raise ValueError("Frozen evaluation mutated or exposed trainable parameters")
            results[name] = {"metrics": {v: common.grouped_metrics(rs) for v, rs in rows.items()},
                             "forward_calls": dict(calls), "parameters_unchanged": True,
                             "case": case, "scope": "Historical Train-monitor, all five modes"}
            write_json(run / f"{name}_result.json", results[name])
            model_ref = weakref.ref(model)
            release_legacy_model_reference(model)
            del model, batch
            gc.collect()
            torch.cuda.empty_cache()
            if model_ref() is not None:
                raise RuntimeError("Completed case model retained after cleanup")
        write_json(out / "result.json", {
            "status": "COMPLETE_MONITOR_FROZEN_OUTPUTS_COMPLETED", "config_sha256": args.sha256,
            "sample_count": 332, "cases": results, "parameter_updates": 0,
            "development_forwards": 0, "test_forwards": 0, "automatic_promotion": False,
            "scope": "All 332 historical Train-monitor records, 22 dataset-task groups, "
            "not independent validation or full Development. All cases/variants reported. "
            "No per-sample selector or promotion of CE-rejected deltas.",
        })
        checked(parent)
        write_json(out / "completion.json", {
            "status": "COMPLETED", "config_sha256": args.sha256,
            "result_sha256": sha256(out / "result.json"), "sample_count": 332,
            "parameter_updates": 0, "development_forwards": 0, "test_forwards": 0,
        })
        status("COMPLETED")
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
