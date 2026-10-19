"""Frozen output audit on historical Train-monitor structured tasks, never Test."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts.evaluate_w35_label_blind_development import append_row, checked, sha256, write_json
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args()
    if sha256(args.config) != args.sha256:
        raise ValueError("Structured output registration changed")
    c = json.loads(args.config.read_text())
    fixed = {
        "status": "STRUCTURED_TRAIN_MONITOR_OUTPUT_AUDIT_REGISTERED", "parameter_updates": 0,
        "development_forwards": 0, "test_forwards": 0, "sample_count": 154,
        "gpu_uuid": "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0", "cuda_memory_fraction": 0.60,
        "variants": ["canonical_native", "aligned_native", "aligned_choice_constrained"],
    }
    if any(c.get(k) != v for k, v in fixed.items()):
        raise PermissionError("Unregistered output-audit scope")
    for entry in c["implementation"]:
        checked(entry)
    pconfig = json.loads(checked(c["pack_config"]).read_text())
    for entry in pconfig["implementation"] + pconfig["tokenizer_artifacts"]:
        checked(entry)
    train_config = json.loads(checked(c["training_config"]).read_text())
    training = json.loads(checked(c["training_result"]).read_text())
    if training["config_sha256"] != c["training_config"]["sha256"]:
        raise ValueError("Training result identity mismatch")
    if [v["name"] for v in c["cases"]] != ["parent", "format_identity", "format_slot_balanced"]:
        raise ValueError("Audit all predeclared cases, not a result-selected subset")
    if c["cases"][0]["delta"] is not None or any(v["delta"] is None for v in c["cases"][1:]):
        raise ValueError("Only the parent case may omit its delta")
    if training["status"] != "TRAIN_SLOT_BALANCE_CONTROLLED_COMPLETED":
        raise ValueError("Training must be terminal before freezing diagnostic cases")
    audit_path = checked(c["pack_audit"])
    audit = json.loads(audit_path.read_text())
    pack_path = checked({"path": str(audit_path.parent / "small_train_pack.pt"),
                         "sha256": audit["small_pack_sha256"]})
    frozen = json.loads(checked(pconfig["frozen_config"]).read_text())
    install_registered_bridge(checked(frozen["runtime_snapshot"]))

    import torch

    from agrimoe.data import ConceptVocabulary, Stage2Collator
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import train_uft_r2s_w29_unified_batch1 as w29
    from scripts.w35_structured_output_audit import (
        TOKEN_LIMITS,
        VARIANTS,
        blind_structured_batch,
        public_candidates,
    )

    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    if pack["config_sha256"] != c["pack_config"]["sha256"]:
        raise ValueError("Train pack registration mismatch")
    context = pack["context"]
    original = context["original"]
    checked(original["artifacts"]["w35_checkpoint"])
    manifest = json.loads(checked(
        context["training_audit"]["parents"]["train_only_candidate_audit"]
    ).read_text())
    groups = w29.load_candidate_groups(manifest)
    dictionaries = {}
    for key, group in groups.items():
        canonical = tuple(v for v, _ in group["candidates"])
        surfaces = audit["train_fit_surface_dictionary"][key]
        if tuple(v["canonical"] for v in surfaces) != canonical:
            raise ValueError("Train-fit surface dictionary is misaligned")
        aligned = tuple(v["train_fit_surface"] for v in surfaces)
        if ([normalize_vqa_answer(v) for v in canonical]
                != [normalize_vqa_answer(v) for v in aligned]):
            raise ValueError("Candidate semantic meanings changed")
        dictionaries[key] = {"canonical": canonical, "aligned": aligned}
    records = [r for r in pack["arms"]["format_aligned"]["monitor"]
               if r["sample"].answer_mode in TOKEN_LIMITS]
    if len(records) != 154:
        raise ValueError("Structured historical Train-monitor cohort changed")
    expected, plans = [], []
    for record in records:
        sample, meta = record["sample"], record["metadata"]
        plan = {v: public_candidates(
            dataset=meta["dataset"], task_id=meta["task_id"], answer_mode=sample.answer_mode,
            valid_letters=tuple(sample.valid_letters), dictionaries=dictionaries, variant=v,
        ) for v in VARIANTS}
        plans.append(plan)
        # Reference stays in the scoring ledger; it never determines plan or model inputs.
        expected.append({
            "sample_id": sample.stage2.sample_id, "dataset": meta["dataset"],
            "task_category": meta["task_category"], "task_id": meta["task_id"],
            "answer_mode": sample.answer_mode, "reference": sample.answer,
            "options": list(sample.options), "valid_letters": list(sample.valid_letters),
            "prompt_sha256": hashlib.sha256(sample.question.encode()).hexdigest(),
            "max_new_tokens": TOKEN_LIMITS[sample.answer_mode],
        })
    if len({v["sample_id"] for v in expected}) != 154:
        raise ValueError("Duplicate monitor IDs")
    for case in c["cases"]:
        if case["delta"] is not None:
            checked(case["delta"])
    cpu = {
        "config_sha256": args.sha256, "sample_count": 154,
        "mode_counts": dict(Counter(v["answer_mode"] for v in expected)),
        "candidate_counts": {v: sum(bool(p[v]) for p in plans) for v in VARIANTS},
        "eligible_group_count": len(dictionaries), "sample_ids": [v["sample_id"] for v in expected],
        "parameter_updates": 0, "model_forwards": 0, "test_forwards": 0,
        "reference_used_to_construct_candidates": False,
    }
    out = ROOT / c["output"]
    if args.mode == "cpu":
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise PermissionError("CPU preflight must hide GPUs")
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "cpu_audit.json", cpu)
        write_json(out / "state.json", {
            "phase": "CPU_PREFLIGHT_PASS", "config_sha256": args.sha256,
        })
        print(json.dumps({k: v for k, v in cpu.items() if k != "sample_ids"}), flush=True)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != c["gpu_uuid"]:
        raise PermissionError("GPU2 only")
    if json.loads((out / "cpu_audit.json").read_text()) != cpu:
        raise ValueError("CPU preflight replay mismatch")
    run = out / "gpu"
    run.mkdir(parents=True, exist_ok=False)

    def status(phase, **values):
        row = {"phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(),
               "config_sha256": args.sha256, "parameter_updates": 0,
               "development_forwards": 0, "test_forwards": 0, **values}
        write_json(out / "state.json", row)
        print(json.dumps(row), flush=True)

    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(c["cuda_memory_fraction"], device=0)
    collator = Stage2Collator(ConceptVocabulary.load(
        Path(context["training_audit"]["training_inputs"]["concept_vocabulary"]["path"])
    ))
    results = {}
    try:
        for case in c["cases"]:
            name = case["name"]
            status("LOADING_FROZEN_CASE", case=name)
            model, model_audit = w35.build_frozen_w35(
                context["training_protocol"], context["training_audit"],
                original["artifacts"]["w35_checkpoint"],
                original["artifacts"]["w35_training_protocol"]["sha256"], device,
            )
            if case["delta"] is not None:
                delta = torch.load(checked(case["delta"]), map_location="cpu", weights_only=False)
                if (delta["config_sha256"] != c["training_config"]["sha256"]
                        or delta["arm"] != name
                        or delta["parent"] != original["artifacts"]["w35_checkpoint"]):
                    raise ValueError("Delta parent/config/arm does not match frozen case")
                wanted = {n for n, _ in model.named_parameters()
                          if w29.parameter_role(n, top_decoder_layers=set())
                          in train_config["train_phase"]["train_roles"]}
                if set(delta["model_state"]) != wanted:
                    raise ValueError("Delta is not exactly the registered trainable role subset")
                w29.load_trainable_state(model, delta["model_state"])
                for n, p in model.named_parameters():
                    if n in wanted and not torch.equal(p.detach().cpu(), delta["model_state"][n]):
                        raise ValueError("Delta value load was not exact")
                del delta
            model.requires_grad_(False).eval()
            versions = {n: p._version for n, p in model.named_parameters()}
            write_json(run / f"{name}_identity.json", {"case": case, "parent": model_audit})
            rows = {v: [] for v in VARIANTS}
            calls = Counter()
            for i, (record, plan, identity) in enumerate(zip(records, plans, expected)):
                batch = blind_structured_batch(record["sample"], collator).to(device)
                if any(batch.answers) or batch.stage2.concept_mask.any():
                    raise ValueError("Label leaked to model input")
                prediction = None
                if any(not values for values in plan.values()):
                    prediction = model.generate(batch, max_new_tokens=identity["max_new_tokens"])[0]
                    calls["generation_calls"] += 1
                cache = {}
                for variant in VARIANTS:
                    values = plan[variant]
                    if values and values not in cache:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            scores = model.score_candidate_answers(batch, (values,))[0]
                        if (len(scores) != len(values)
                                or not torch.isfinite(torch.tensor(scores)).all()):
                            raise ValueError("Invalid candidate scores")
                        cache[values] = scores
                        calls["candidate_score_calls"] += 1
                    scores = cache.get(values)
                    answer = (
                        values[max(range(len(values)), key=lambda j: scores[j])]
                        if values else prediction
                    )
                    row = {**identity, "prediction": answer, "decoder_variant": variant,
                           "candidates": list(values), "candidate_scores": scores}
                    append_row(run / f"{name}_{variant}.jsonl", row)
                    rows[variant].append(row)
                if (i + 1) % 10 == 0 or i + 1 == len(records):
                    status("FROZEN_STRUCTURED_OUTPUTS", case=name, completed=i + 1, target=154)
            if versions != {n: p._version for n, p in model.named_parameters()}:
                raise ValueError("Frozen evaluation mutated parameters")
            results[name] = {
                "metrics": {v: common.grouped_metrics(rs) for v, rs in rows.items()},
                "forward_calls": dict(calls), "parameters_unchanged": True,
                "case": case, "scope": "Historical Train-monitor structured tasks only",
            }
            write_json(run / f"{name}_result.json", results[name])
            del model, batch
            gc.collect()
            torch.cuda.empty_cache()
        write_json(out / "result.json", {
            "status": "STRUCTURED_TRAIN_MONITOR_OUTPUT_AUDIT_COMPLETED",
            "config_sha256": args.sha256, "sample_count": 154, "cases": results,
            "parameter_updates": 0, "development_forwards": 0, "test_forwards": 0,
            "automatic_promotion": False,
            "limitation": "Exploratory historical Train-monitor diagnostic, not full Development, "
            "not a generation-task evaluation, not an independent holdout. Report all variants; "
            "do not silently choose per-sample outputs by reference or promote CE-rejected deltas.",
        })
        checked(original["artifacts"]["w35_checkpoint"])
        write_json(out / "completion.json", {"status": "COMPLETED",
                                            "result_sha256": sha256(out / "result.json"),
                                            "parameter_updates": 0})
        status("COMPLETED")
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
