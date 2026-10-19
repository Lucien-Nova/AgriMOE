"""CPU-only preregistered plan for complete historical Train-monitor output diagnostics."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from scripts.evaluate_w35_label_blind_development import checked, sha256, write_json
from scripts.run_w35_lr_control_gpu2_v2 import verify_config
from scripts.w35_complete_monitor_audit import (
    TOKEN_LIMITS,
    blind_monitor_batch,
    public_monitor_plan,
)
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge
from scripts.w35_structured_output_audit import VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("This preflight is CPU-only")
    config = json.loads(checked({"path": str(args.config), "sha256": args.sha256}).read_text())
    fixed = {"status": "COMPLETE_TRAIN_MONITOR_PLAN_REGISTERED", "sample_count": 332,
             "variants": list(VARIANTS), "token_limits": TOKEN_LIMITS, "common_step": 10,
             "model_forwards": 0, "parameter_updates": 0, "development_forwards": 0,
             "test_forwards": 0, "automatic_promotion": False}
    if any(config.get(k) != value for k, value in fixed.items()):
        raise PermissionError("Complete monitor plan contract changed")
    for entry in config["implementation"]:
        checked(entry)
    train = verify_config(checked(config["training_config"]), config["training_config"]["sha256"])
    audit_path = checked(train["parent_audit"])
    audit = json.loads(audit_path.read_text())
    pack_path = checked({"path": str(audit_path.parent / "small_train_pack.pt"),
                         "sha256": audit["small_pack_sha256"]})
    frozen = json.loads(checked(train["frozen_config"]).read_text())
    install_registered_bridge(checked(frozen["runtime_snapshot"]))

    import torch

    from agrimoe.data import ConceptVocabulary, Stage2Collator
    from agrimoe.evaluation.formal_vlm import build_formal_prompt, normalize_vqa_answer
    from scripts.train_uft_r2s_w29_unified_batch1 import load_candidate_groups

    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    if pack["config_sha256"] != train["controlled_parent_config"]["sha256"]:
        raise ValueError("Source pack registration changed")
    context = pack["context"]
    candidate_source = checked(context["training_audit"]["parents"]["train_only_candidate_audit"])
    groups = load_candidate_groups(json.loads(candidate_source.read_text()))
    dictionaries = {}
    for key, group in groups.items():
        canonical = tuple(v for v, _ in group["candidates"])
        surfaces = audit["train_fit_surface_dictionary"][key]
        if tuple(v["canonical"] for v in surfaces) != canonical:
            raise ValueError("Train candidate surface alignment changed")
        aligned = tuple(v["train_fit_surface"] for v in surfaces)
        if ([normalize_vqa_answer(v) for v in canonical]
                != [normalize_vqa_answer(v) for v in aligned]):
            raise ValueError("Candidate semantic meanings changed")
        dictionaries[key] = {"canonical": canonical, "aligned": aligned}
    collator = Stage2Collator(ConceptVocabulary.load(checked(
        context["training_audit"]["training_inputs"]["concept_vocabulary"]
    )))
    records = pack["arms"]["format_aligned"]["monitor"]
    if len(records) != config["sample_count"]:
        raise ValueError("Complete monitor count changed")
    plans = []
    for record in records:
        sample = record["sample"]
        plan = public_monitor_plan(sample, record["metadata"], dictionaries)
        limits = build_formal_prompt(sample.question, answer_mode=sample.answer_mode,
                                     options=sample.options, valid_letters=sample.valid_letters)
        if limits.max_new_tokens != plan["max_new_tokens"]:
            raise ValueError("Native formal generation limit differs")
        batch = blind_monitor_batch(sample, collator)
        if any(batch.answers) or batch.stage2.concept_mask.any():
            raise ValueError("Reference/concept boundary changed")
        plans.append(plan)
    if len({row["sample_id"] for row in plans}) != len(plans):
        raise ValueError("Duplicate monitor sample IDs")
    modes = dict(Counter(row["answer_mode"] for row in plans))
    if modes != {"generation": 178, "short": 109, "choice": 4, "numeric": 25, "numeric_range": 16}:
        raise ValueError("Fixed five-mode cohort changed")
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "public_inference_plan.json", plans)
    report = {"status": "COMPLETE_TRAIN_MONITOR_CPU_PREFLIGHT_PASS",
              "config_sha256": args.sha256, "training_config": config["training_config"],
              "source_pack": {"path": str(pack_path), "sha256": audit["small_pack_sha256"]},
              "candidate_source_sha256": sha256(candidate_source),
              "public_plan_sha256": sha256(output / "public_inference_plan.json"),
              "sample_count": len(plans), "mode_counts": modes,
              "dataset_task_groups": len({(r["dataset"], r["task_category"]) for r in plans}),
              "candidate_counts": {v: sum(bool(r["candidates"][v]) for r in plans)
                                   for v in VARIANTS},
              "expected_cases": ["parent", *train["arms"]], "common_step": 10,
              "case_weights_bound": False, "model_forwards": 0, "parameter_updates": 0,
              "development_forwards": 0, "test_forwards": 0,
              "limitation": "Historical Train-monitor, not independent validation. GPU evaluation "
              "requires terminal training, hashed common-step case binding and a separate runner. "
              "No accepted candidate or completed model evaluation is implied by this plan."}
    write_json(output / "audit.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
