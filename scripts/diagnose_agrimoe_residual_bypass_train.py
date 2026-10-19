#!/usr/bin/env python3
"""Fixed Train-only causal residual bypass; never update weights or reuse confirmed labels."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from scripts import diagnose_agrimoe_train_contract as probe
from scripts import tune_agrimoe_residual_preservation_dev as gate_api
from scripts import run_gpu2_shared_agrimoe_v2 as resource
from scripts.prepare_w35_candidate_head_pilot import digest
from scripts.resume_native_dense_gpu4_confirmation import atomic_json

ROOT = probe.ROOT


def run(config, sha):
    source = json.loads(probe.checked(config["source_train_probe_registration"]).read_text())
    paths, selected = probe.validate_probe(source)
    if config["probe_id_sha256"] != source["probe_id_sha256"]:
        raise ValueError("Fixed Train96 IDs differ from source")
    dense = json.loads(probe.checked(config["fixed_dense_condition"]).read_text())
    if [r["id_sha256"] for r in dense["records"]] != config["probe_id_sha256"] or dense[
        "summary"
    ] != probe.summarize(dense["records"]):
        raise ValueError("Frozen Dense96 condition differs")
    out = ROOT / config["output"]
    out.mkdir(exist_ok=False)
    atomic_json(out / "registration.json", config)
    import torch
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.native_streaming_frozen_guard import FrozenStreamingGuard

    resource.check_resources(config)
    torch.cuda.set_per_process_memory_fraction(config["memory_fraction"])
    model = gate_api.load_token(paths)
    model.requires_grad_(False).eval()
    guard = FrozenStreamingGuard(model)
    expected = json.loads(probe.checked(config["token_canonical_report"]).read_text())[
        "weight_fingerprint_sha256"
    ]
    if guard.sha256 != expected:
        raise ValueError("Token inherited fingerprint differs")
    samples = [sanitize_sample(s, format_question=True) for s in selected]
    collator = VisionLanguageCollator(ConceptVocabulary.load(paths["concept_vocabulary"]))
    results = {"separately_trained_dense": dense["summary"]}
    for condition, zero in [("token_full_residual", False), ("token_zero_residual", True)]:
        for layer in model.moe_controller.layers:
            layer.router.zero_specialist_routes(
                set(range(layer.config.num_specialists)) if zero else set()
            )
        scored = []
        with torch.no_grad():
            for start in range(0, 96, 4):
                resource.check_resources(config, resident=True)
                part = samples[start : start + 4]
                values = model.generate(
                    collator(part).to("cuda:0"), max_new_tokens=96, min_new_tokens=2
                )
                if len(values) != len(part):
                    raise ValueError("Residual probe count differs")
                scored += [probe.score_output(s, v) for s, v in zip(part, values)]
        guard.check(full=True)
        summary = probe.summarize(scored)
        results[condition] = summary
        atomic_json(
            out / f"{condition}.json",
            {
                "scope": "FIXED96_TRAIN_CAUSAL_BYPASS",
                "config_sha256": sha,
                "weight_fingerprint_sha256": guard.sha256,
                "optimizer_updates": 0,
                "records": scored,
                "summary": summary,
            },
        )
        print(
            "CAUSAL_RESIDUAL_TRAIN_COMPLETE",
            condition,
            summary["macro_dataset_task_token_f1"],
            flush=True,
        )
    comparison = {
        key: results["token_zero_residual"]["groups"][key]["token_f1"]
        - results["token_full_residual"]["groups"][key]["token_f1"]
        for key in results["token_full_residual"]["groups"]
    }
    report = {
        "status": "TRAIN_RESIDUAL_CAUSAL_PROBE_COMPLETE",
        "results": results,
        "zero_minus_full_task_f1": comparison,
        "optimizer_updates": 0,
        "calibration_forwards": 0,
        "test_forwards": 0,
        "promote": False,
        "limits": "Same token-MoE weights bypass is not the separately trained Dense model; Train-fit diagnostic, no generalization claim",
    }
    atomic_json(out / "report.json", report)
    print("TRAIN_CAUSAL_BYPASS_COMPLETE_NO_PROMOTION", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    config = json.loads(
        probe.checked({"path": str(a.config.resolve()), "sha256": a.sha256}).read_text()
    )
    if (
        config.get("status") != "AGRIMOE_TRAIN_RESIDUAL_CAUSAL_REGISTERED"
        or config.get("conditions") != ["token_full_residual", "token_zero_residual"]
        or config.get("sample_count") != 96
        or config.get("generation_requests") != 192
        or config.get("optimizer_updates") != 0
        or config.get("test_forwards") != 0
        or config.get("calibration_forwards") != 0
    ):
        raise PermissionError("Train-only zero-update causal probe required")
    run(config, a.sha256)


if __name__ == "__main__":
    main()
