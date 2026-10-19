"""Registered Train-only choice contract and gradient diagnostics; zero parameter updates."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import replace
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
        raise ValueError("Diagnostic registration drift")
    config = json.loads(args.config.read_text())
    fixed = {
        "status": "TRAIN_GRADIENT_DIAGNOSTIC_REGISTERED", "parameter_updates": 0,
        "source_partition": "train", "development_forwards": 0, "test_forwards": 0,
        "arms": ["metadata_only", "format_aligned"], "seed": 20260907,
        "gpu_uuid": "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0", "cuda_memory_fraction": 0.60,
        "selection": "all_fit_choices_plus_fixed_nonchoice_fit_probes",
    }
    if any(config.get(k) != v for k, v in fixed.items()):
        raise PermissionError("Diagnostic contract differs")
    for entry in config["implementation"]:
        checked(entry)
    parent = json.loads(checked(config["parent_config"]).read_text())
    for entry in parent["implementation"] + parent["tokenizer_artifacts"]:
        checked(entry)
    audit_path = checked(config["parent_audit"])
    audit = json.loads(audit_path.read_text())
    if audit["config_sha256"] != config["parent_config"]["sha256"]:
        raise ValueError("Parent pack configuration mismatch")
    pack_path = checked({"path": str(audit_path.parent / "small_train_pack.pt"),
                         "sha256": audit["small_pack_sha256"]})
    frozen = json.loads(checked(parent["frozen_config"]).read_text())
    install_registered_bridge(checked(frozen["runtime_snapshot"]))

    import numpy as np
    import torch
    from torch.nn import functional as F

    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import train_uft_r2s_w29_unified_batch1 as w29
    from scripts.w35_gradient_diagnostics import (
        choice_contract,
        component_geometry,
        cosine,
        diagnostic_indices,
        gradient_vector,
    )
    from scripts.w35_training_alignment import (
        MODE_WEIGHTS,
        supervised_content_length,
        token_loss_parts,
    )

    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    if pack["config_sha256"] != audit["config_sha256"]:
        raise ValueError("Payload identity differs")
    context = pack["context"]
    original = context["original"]
    checked(original["artifacts"]["w35_checkpoint"])
    out = ROOT / config["output"]
    selection, cpu = {}, {}
    for arm in config["arms"]:
        parts = pack["arms"][arm]
        selection[arm] = diagnostic_indices(parts)
        selected = [parts["fit"][i] for i in selection[arm]]
        if len(selected) != 68:
            raise ValueError("Expected 20 existing Train choices plus 48 non-choice probes")
        choices = [r for r in selected if r["sample"].answer_mode == "choice"]
        contracts = [choice_contract(r) for r in choices]
        cpu[arm] = {
            "selected_count": len(selected), "choice_count": len(choices),
            "sample_ids": [r["sample"].stage2.sample_id for r in selected],
            "modes": dict(Counter(r["sample"].answer_mode for r in selected)),
            "choice_target_letter_counts": dict(Counter(r["target_letter"] for r in contracts)),
            "choice_by_task": {
                str(task): dict(Counter(r["sample"].answer for r in choices
                                       if r["metadata"]["task_id"] == task))
                for task in sorted({r["metadata"]["task_id"] for r in choices})
            },
            "choice_contracts_passed": True,
        }
    if cpu["metadata_only"]["sample_ids"] != cpu["format_aligned"]["sample_ids"]:
        raise ValueError("Cross-arm diagnostic selection differs")
    cpu_report = {"config_sha256": args.sha256, "source_partition": "train", "arms": cpu,
                  "parameter_updates": 0, "model_forwards": 0, "test_forwards": 0}
    if args.mode == "cpu":
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise PermissionError("CPU preflight must hide GPUs")
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "cpu_audit.json", cpu_report)
        write_json(out / "state.json", {"phase": "CPU_PREFLIGHT_PASS",
                                       "config_sha256": args.sha256})
        print(json.dumps(cpu_report), flush=True)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["gpu_uuid"]:
        raise PermissionError("GPU2 binding required")
    if json.loads((out / "cpu_audit.json").read_text()) != cpu_report:
        raise ValueError("CPU preflight replay differs")
    run = out / "gpu"
    run.mkdir(parents=True, exist_ok=False)

    def status(phase, **values):
        row = {"phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(),
               "config_sha256": args.sha256, "parameter_updates": 0,
               "test_forwards": 0, "development_forwards": 0, **values}
        write_json(out / "state.json", row)
        print(json.dumps(row), flush=True)

    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], device=0)
    collator = VisionLanguageCollator(ConceptVocabulary.load(
        Path(context["training_audit"]["training_inputs"]["concept_vocabulary"]["path"])
    ))
    results = {}
    forwards = {"answer": 0, "candidate_score_calls": 0}
    try:
        for arm in config["arms"]:
            random.seed(config["seed"])
            np.random.seed(config["seed"])
            torch.manual_seed(config["seed"])
            torch.cuda.manual_seed_all(config["seed"])
            status("LOADING_PARENT", arm=arm)
            model, model_audit = w35.build_frozen_w35(
                context["training_protocol"], context["training_audit"],
                original["artifacts"]["w35_checkpoint"],
                original["artifacts"]["w35_training_protocol"]["sha256"], device,
            )
            _, phase = w29.configure_phase(model, parent["train_phase"])
            model.eval()
            names, parameters, roles = [], [], []
            spans = defaultdict(list)
            offset = 0
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    role = w29.parameter_role(name, top_decoder_layers=set())
                    names.append(name)
                    parameters.append(parameter)
                    roles.append(role)
                    spans[role].append((offset, offset + parameter.numel()))
                    offset += parameter.numel()
            initial = torch.cat([p.detach().float().cpu().reshape(-1) for p in parameters])
            versions = {n: p._version for n, p in model.named_parameters()}
            write_json(run / f"{arm}_model_audit.json", {
                "model": model_audit, "phase": phase, "parameter_names": names,
                "parameter_roles": roles, "gradient_vector_size": offset,
                "mode": "eval_with_autograd_dropout_disabled_no_optimizer",
            })
            counts = Counter()
            sums = {}
            choice_counts = Counter()
            choice_sums = {}
            sample_rows = []
            for position, index in enumerate(selection[arm]):
                record = pack["arms"][arm]["fit"][index]
                sample = record["sample"]
                mode = sample.answer_mode
                batch = collator([sample]).to(device)
                if batch.stage2.concept_mask.any() or batch.answer_modes != (mode,):
                    raise ValueError("Annotation concepts or incorrect answer mode")
                candidates = tuple(record["candidates"])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = model.forward_with_answer_logits(batch)
                    forwards["answer"] += 1
                    parts = token_loss_parts(
                        output["answer_logits"], output["answer_labels"],
                        model.tokenizer.eos_token_id,
                    )
                    length = supervised_content_length(
                        model.tokenizer.encode(sample.answer, add_special_tokens=False),
                        mode, model.tokenizer.eos_token_id,
                    )
                    if length != parts["content_tokens"] or not torch.allclose(
                        parts["gold_ce"], output["per_sample_language_loss"].mean(),
                        atol=1e-6, rtol=0,
                    ):
                        raise ValueError("Answer supervision differs from registered runtime")
                    ranking = parts["gold_ce"] * 0.0
                    score_record = None
                    if candidates:
                        scores = model.score_candidate_answers(
                            replace(batch, answers=("",)), (candidates,)
                        )[0]
                        forwards["candidate_score_calls"] += 1
                        target_meaning = normalize_vqa_answer(sample.answer)
                        negatives = [i for i, v in enumerate(candidates)
                                     if normalize_vqa_answer(v) != target_meaning]
                        if not negatives:
                            raise ValueError("Missing ranking negative")
                        negative = max(negatives, key=lambda i: scores[i])
                        negative_output = model.forward_with_answer_logits(
                            replace(batch, answers=(candidates[negative],))
                        )
                        forwards["answer"] += 1
                        negative_ce = negative_output["per_sample_language_loss"].mean()
                        ranking = F.softplus(
                            parts["gold_ce"] - negative_ce + parent["ranking_margin"]
                        )
                        score_record = {
                            "candidates": candidates, "scores": scores,
                            "target": sample.answer, "hard_negative": candidates[negative],
                            "argmax": candidates[max(range(len(scores)), key=lambda i: scores[i])],
                        }
                    weight = MODE_WEIGHTS[mode]
                    gold_component = weight * parts["gold_ce"] * (
                        parent["gold_ce_weight"] if candidates else 1.0
                    )
                    rank_component = weight * parent["ranking_weight"] * ranking
                    auxiliary = weight * (
                        float(model.auxiliary_weight) * output["stage2_loss"] + output["moe_loss"]
                    )
                gold = gradient_vector(gold_component, parameters, retain_graph=True)
                rank = gradient_vector(rank_component, parameters, retain_graph=True)
                aux = gradient_vector(auxiliary, parameters, retain_graph=False)
                geometry = component_geometry(gold, rank, aux)
                by_role = {}
                for role, pieces in spans.items():
                    by_role[role] = component_geometry(*[
                        torch.cat([v[a:b] for a, b in pieces]) for v in (gold, rank, aux)
                    ])
                row = {
                    "sample_id": sample.stage2.sample_id, "dataset": record["metadata"]["dataset"],
                    "task_category": record["metadata"]["task_category"], "mode": mode,
                    "gold_ce": float(parts["gold_ce"].detach()),
                    "gold_component": float(gold_component.detach()),
                    "ranking_component": float(rank_component.detach()),
                    "auxiliary_component": float(auxiliary.detach()),
                    "candidate_mining": score_record, "geometry": geometry, "by_role": by_role,
                }
                append_row(run / f"{arm}_samples.jsonl", row)
                sample_rows.append(row)
                if mode not in sums:
                    sums[mode] = {"gold": torch.zeros_like(gold), "ranking": torch.zeros_like(gold),
                                  "auxiliary": torch.zeros_like(gold)}
                for key, vector in (("gold", gold), ("ranking", rank), ("auxiliary", aux)):
                    sums[mode][key].add_(vector)
                counts[mode] += 1
                if mode == "choice":
                    key = f"{record['metadata']['dataset']}::{record['metadata']['task_category']}"
                    if key not in choice_sums:
                        choice_sums[key] = {k: torch.zeros_like(gold) for k in sums[mode]}
                    components = (("gold", gold), ("ranking", rank), ("auxiliary", aux))
                    for component, vector in components:
                        choice_sums[key][component].add_(vector)
                    choice_counts[key] += 1
                if any(p.grad is not None for p in parameters):
                    raise RuntimeError("Unexpected .grad mutation during autograd-only diagnosis")
                del output, parts, gold_component, rank_component, ranking, auxiliary
                del gold, rank, aux
                if candidates:
                    del negative_output, negative_ce
                if (position + 1) % 8 == 0:
                    status("GRADIENT_DIAGNOSIS", arm=arm, completed=position + 1, target=68)
            if versions != {n: p._version for n, p in model.named_parameters()}:
                raise RuntimeError("Parameter version changed without an optimizer")
            final = torch.cat([p.detach().float().cpu().reshape(-1) for p in parameters])
            if not torch.equal(initial, final):
                raise RuntimeError("Trainable values changed during diagnosis")
            means = {mode: {k: v / counts[mode] for k, v in items.items()}
                     for mode, items in sums.items()}
            totals = {mode: v["gold"] + v["ranking"] + v["auxiliary"] for mode, v in means.items()}
            choice_means = {key: {k: v / choice_counts[key] for k, v in items.items()}
                            for key, items in choice_sums.items()}
            results[arm] = {
                "sample_count": len(sample_rows), "mode_counts": dict(counts),
                "parameters_unchanged": True, "parameter_updates": 0,
                "mode_mean_geometry": {
                    mode: component_geometry(v["gold"], v["ranking"], v["auxiliary"])
                    for mode, v in means.items()
                },
                "mode_total_cosines": {
                    a: {b: cosine(totals[a], totals[b]) for b in sorted(totals)}
                    for a in sorted(totals)
                },
                "mode_gold_cosines": {
                    a: {b: cosine(means[a]["gold"], means[b]["gold"]) for b in sorted(means)}
                    for a in sorted(means)
                },
                "choice_task_mean_geometry": {
                    key: component_geometry(v["gold"], v["ranking"], v["auxiliary"])
                    for key, v in choice_means.items()
                },
                "choice_task_vs_mode_total_cosines": {
                    key: {mode: cosine(v["gold"] + v["ranking"] + v["auxiliary"], totals[mode])
                          for mode in sorted(totals)} for key, v in choice_means.items()
                },
            }
            write_json(run / f"{arm}_summary.json", results[arm])
            del model, parameters, initial, final, sums, means, totals, batch
            del choice_sums, choice_means
            gc.collect()
            torch.cuda.empty_cache()
        checked(original["artifacts"]["w35_checkpoint"])
        write_json(out / "result.json", {
            "status": "TRAIN_GRADIENT_DIAGNOSTIC_COMPLETED", "config_sha256": args.sha256,
            "arms": results, "forward_counts": forwards,
            "parameter_updates": 0, "development_forwards": 0, "test_forwards": 0,
            "limitation": "Local gradient geometry on Train, eval mode without dropout. "
            "No proof of generalization or finite-step causality; no checkpoint promotion.",
        })
        write_json(out / "completion.json", {
            "status": "TRAIN_GRADIENT_DIAGNOSTIC_COMPLETED", "config_sha256": args.sha256,
            "result_sha256": sha256(out / "result.json"), "parameter_updates": 0,
        })
        status("COMPLETED")
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
