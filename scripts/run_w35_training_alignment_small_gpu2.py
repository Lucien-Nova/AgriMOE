"""GPU2 isolated two-arm Train-only small fit with a per-process memory cap."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from scripts.evaluate_w35_label_blind_development import append_row, checked, sha256, write_json
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge


def verify_config(path, digest):
    if sha256(path) != digest:
        raise ValueError("Small-fit configuration changed")
    config = json.loads(path.read_text())
    fixed = {
        "status": "TRAIN_ALIGNMENT_TWO_ARM_SMALL_FIT_REGISTERED",
        "test_allowed": False,
        "source_partition": "train",
        "development_forwards": 0,
        "arms": ["metadata_only", "format_aligned"],
        "seed": 20260907,
        "micro_batch": 1,
        "accumulation": 4,
        "steps_per_arm": 80,
        "fit_samples_per_group": 2,
        "monitor_samples_per_group": 1,
        "automatic_full_finetune": False,
        "automatic_model_replacement": False,
        "target_length_policy": "native_128_prefix_for_generation_only_no_sample_reselection",
        "gpu_uuid": "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0",
        "cuda_memory_fraction": 0.60,
    }
    if any(config.get(k) != v for k, v in fixed.items()):
        raise PermissionError("Small-fit fixed contract changed")
    for entry in config["implementation"] + config["tokenizer_artifacts"]:
        checked(entry)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    config = verify_config(args.config, args.sha256)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["gpu_uuid"]:
        raise PermissionError("Only physical GPU2 is authorized")
    audit_dir = ROOT / config["audit_output"]
    state = json.loads((audit_dir / "state.json").read_text())
    if state["phase"] != "CPU_PREFLIGHT_PASS" or state["config_sha256"] != args.sha256:
        raise ValueError("Registered CPU preflight required")
    audit_path = checked({"path": str(audit_dir / "audit.json"), "sha256": state["audit_sha256"]})
    audit = json.loads(audit_path.read_text())
    pack_path = checked(
        {"path": str(audit_dir / "small_train_pack.pt"), "sha256": audit["small_pack_sha256"]}
    )
    frozen = json.loads(checked(config["frozen_config"]).read_text())
    install_registered_bridge(checked(frozen["runtime_snapshot"]))

    import numpy as np
    import torch
    from torch.nn import functional as F

    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import train_uft_r2s_w29_unified_batch1 as w29
    from scripts.w35_training_alignment import (
        MODE_WEIGHTS,
        role_gradient_norms,
        supervised_content_length,
        token_loss_parts,
        weighted_objective,
    )

    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    if pack["config_sha256"] != args.sha256:
        raise ValueError("Pack registration differs")
    context = pack["context"]
    original = context["original"]
    checked(original["artifacts"]["w35_checkpoint"])
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "identity.json",
        {
            "config_sha256": args.sha256,
            "small_pack_sha256": audit["small_pack_sha256"],
            "parent": original["artifacts"]["w35_checkpoint"],
        },
    )

    def status(phase, **values):
        payload = {
            "phase": phase,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "config_sha256": args.sha256,
            "test_forwards": 0,
            "development_forwards": 0,
            **values,
        }
        write_json(out / "state.json", payload)
        print(json.dumps(payload), flush=True)

    collator = VisionLanguageCollator(
        ConceptVocabulary.load(
            Path(context["training_audit"]["training_inputs"]["concept_vocabulary"]["path"])
        )
    )
    summaries = {}
    forward_counts = {"labeled_answer": 0, "candidate_score_calls": 0}
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], device=0)

    def forward_parts(model, batch):
        output = model.forward_with_answer_logits(batch)
        forward_counts["labeled_answer"] += 1
        parts = token_loss_parts(
            output["answer_logits"], output["answer_labels"], model.tokenizer.eos_token_id
        )
        expected = model.tokenizer.encode(batch.answers[0], add_special_tokens=False)
        length = supervised_content_length(
            expected, batch.answer_modes[0], model.tokenizer.eos_token_id
        )
        if parts["content_tokens"] != length:
            raise ValueError("Supervision differs from the declared native answer prefix")
        parts["original_content_tokens"] = len(expected)
        parts["native_prefix_truncated"] = int(len(expected) > 128)
        if not torch.allclose(
            parts["gold_ce"], output["per_sample_language_loss"].mean(), atol=1e-6, rtol=0
        ):
            raise ValueError("Differentiable CE disagrees with frozen bridge reduction")
        return output, parts

    def evaluate(model, records, arm, partition, phase):
        model.eval()
        rows = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for record in records:
                sample = record["sample"]
                batch = collator([sample]).to(device)
                output, parts = forward_parts(model, batch)
                rows.append(
                    {
                        "sample_id": sample.stage2.sample_id,
                        "answer_mode": sample.answer_mode,
                        "dataset": record["metadata"]["dataset"],
                        "task_category": record["metadata"]["task_category"],
                        **{
                            k: float(v) if isinstance(v, torch.Tensor) else v
                            for k, v in parts.items()
                        },
                    }
                )
                del output, parts
        grouped = defaultdict(list)
        for row in rows:
            grouped[f"{row['dataset']}::{row['task_category']}::{row['answer_mode']}"].append(row)
        report = {
            "count": len(rows),
            "means": {
                k: sum(r[k] for r in rows) / len(rows)
                for k in ["gold_ce", "content_ce", "eos_ce", "first_token_ce"]
            },
            "by_task_mode": {
                g: {
                    k: sum(r[k] for r in rs) / len(rs)
                    for k in ["gold_ce", "content_ce", "eos_ce", "first_token_ce"]
                }
                for g, rs in grouped.items()
            },
            "rows": rows,
        }
        write_json(out / f"{arm}_{partition}_{phase}.json", report)
        return report

    try:
        for arm in config["arms"]:
            random.seed(config["seed"])
            np.random.seed(config["seed"])
            torch.manual_seed(config["seed"])
            torch.cuda.manual_seed_all(config["seed"])
            status("LOADING_FROZEN_PARENT", arm=arm)
            model, model_audit = w35.build_frozen_w35(
                context["training_protocol"],
                context["training_audit"],
                original["artifacts"]["w35_checkpoint"],
                original["artifacts"]["w35_training_protocol"]["sha256"],
                device,
            )
            optimizer_groups, phase_audit = w29.configure_phase(model, config["train_phase"])
            if not phase_audit["router_locked"] or phase_audit["top_decoder_layers"]:
                raise ValueError("Small-fit must not unlock router or full decoder")
            frozen_versions = {
                n: p._version for n, p in model.named_parameters() if not p.requires_grad
            }
            initial = {
                n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad
            }
            write_json(
                out / f"{arm}_model_audit.json", {"model": model_audit, "phase": phase_audit}
            )
            records = pack["arms"][arm]
            before = {
                partition: evaluate(model, records[partition], arm, partition, "before")
                for partition in ["fit", "monitor"]
            }
            optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=config["weight_decay"])
            order = list(range(len(records["fit"])))
            random.Random(config["seed"]).shuffle(order)
            seen_modes, role_max = set(), defaultdict(float)
            start = time.monotonic()
            for step in range(config["steps_per_arm"]):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                audits = []
                for micro in range(config["accumulation"]):
                    record = records["fit"][
                        order[(step * config["accumulation"] + micro) % len(order)]
                    ]
                    sample = record["sample"]
                    batch = collator([sample]).to(device)
                    if (
                        batch.answer_modes != (sample.answer_mode,)
                        or batch.stage2.concept_mask.any()
                    ):
                        raise ValueError("Training contract or label-blind concepts differ")
                    seen_modes.add(sample.answer_mode)
                    candidates = tuple(record["candidates"])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        output, parts = forward_parts(model, batch)
                        ranking = parts["gold_ce"] * 0.0
                        if candidates:
                            forward_counts["candidate_score_calls"] += 1
                            scores = model.score_candidate_answers(batch, (candidates,))[0]
                            negatives = [
                                i
                                for i, v in enumerate(candidates)
                                if normalize_vqa_answer(v) != normalize_vqa_answer(sample.answer)
                            ]
                            if not negatives:
                                raise ValueError("Ranking lacks a negative candidate")
                            negative = max(negatives, key=lambda i: scores[i])
                            negative_output, negative_parts = forward_parts(
                                model, replace(batch, answers=(candidates[negative],))
                            )
                            ranking = F.softplus(
                                -negative_parts["gold_ce"]
                                + parts["gold_ce"]
                                + config["ranking_margin"]
                            )
                        loss, metrics = weighted_objective(
                            parts,
                            mode=sample.answer_mode,
                            stage2_loss=output["stage2_loss"],
                            moe_loss=output["moe_loss"],
                            auxiliary_weight=float(model.auxiliary_weight),
                            ranking_loss=ranking,
                            gold_ce_weight=config["gold_ce_weight"],
                            ranking_weight=config["ranking_weight"],
                            has_candidates=bool(candidates),
                        )
                    (loss / config["accumulation"]).backward()
                    audits.append(
                        {
                            "sample_id": sample.stage2.sample_id,
                            "answer_mode": sample.answer_mode,
                            "dataset": record["metadata"]["dataset"],
                            "task_category": record["metadata"]["task_category"],
                            **metrics,
                        }
                    )
                    del output, parts, loss, ranking
                    if candidates:
                        del negative_output, negative_parts
                grads = role_gradient_norms(
                    model, lambda n: w29.parameter_role(n, top_decoder_layers=set())
                )
                for role, value in grads.items():
                    role_max[role] = max(role_max[role], value)
                norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                if not torch.isfinite(norm):
                    raise FloatingPointError("Nonfinite clipped gradient norm")
                optimizer.step()
                append_row(
                    out / f"{arm}_training.jsonl",
                    {
                        "step": step + 1,
                        "optimized_mean_loss": sum(r["optimized_total"] for r in audits)
                        / len(audits),
                        "role_gradient_norms_before_clip": grads,
                        "total_grad_norm_before_clip": float(norm),
                        "clip_applied": float(norm) > 1.0,
                        "learning_rates": {g["name"]: g["lr"] for g in optimizer.param_groups},
                        "samples": audits,
                    },
                )
                if (step + 1) % 10 == 0:
                    status(
                        "SMALL_TRAIN_FIT",
                        arm=arm,
                        step=step + 1,
                        target=config["steps_per_arm"],
                        elapsed_seconds=time.monotonic() - start,
                    )
            optimizer.zero_grad(set_to_none=True)
            if frozen_versions != {
                n: p._version for n, p in model.named_parameters() if not p.requires_grad
            }:
                raise RuntimeError("A frozen parameter was modified")
            changed_roles = defaultdict(int)
            for n, p in model.named_parameters():
                if n in initial and not torch.equal(initial[n], p.detach().cpu()):
                    changed_roles[w29.parameter_role(n, top_decoder_layers=set())] += 1
            after = {
                partition: evaluate(model, records[partition], arm, partition, "after")
                for partition in ["fit", "monitor"]
            }
            checks = {
                "all_modes_exercised": seen_modes == set(MODE_WEIGHTS),
                "all_roles_received_gradient": all(role_max[r] > 0 for r in phase_audit["roles"]),
                "all_roles_updated": all(changed_roles[r] > 0 for r in phase_audit["roles"]),
                "fit_content_ce_reduced_5pct": after["fit"]["means"]["content_ce"]
                <= before["fit"]["means"]["content_ce"] * 0.95,
                "fit_gold_ce_reduced_5pct": after["fit"]["means"]["gold_ce"]
                <= before["fit"]["means"]["gold_ce"] * 0.95,
                "frozen_parameters_unchanged": True,
            }
            summaries[arm] = {
                "before": {k: v["means"] for k, v in before.items()},
                "after": {k: v["means"] for k, v in after.items()},
                "checks": checks,
                "engineering_gate_passed": all(checks.values()),
                "changed_tensors_by_role": dict(changed_roles),
                "optimizer_updates": config["steps_per_arm"],
            }
            torch.save(
                {
                    "format_version": 1,
                    "scope": "Train-only small-fit diagnostic, not deployable",
                    "config_sha256": args.sha256,
                    "parent": original["artifacts"]["w35_checkpoint"],
                    "arm": arm,
                    "model_state": {
                        n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad
                    },
                },
                out / f"{arm}_diagnostic_delta.pt",
            )
            del model, optimizer, optimizer_groups, initial, batch
            gc.collect()
            torch.cuda.empty_cache()
        write_json(
            out / "result.json",
            {
                "status": "TRAIN_ALIGNMENT_SMALL_FIT_COMPLETED",
                "config_sha256": args.sha256,
                "arms": summaries,
                "forward_counts": forward_counts,
                "optimizer_updates": config["steps_per_arm"] * len(config["arms"]),
                "development_forwards": 0,
                "test_forwards": 0,
                "automatic_model_replacement": False,
                "next_action": (
                    "Review per-task loss and gradient evidence before registering "
                    "any longer run; no automatic promotion."
                ),
                "limitation": (
                    "Repeated fixed Train-fit cohort. Monitor is historical Train, "
                    "not independent validation."
                ),
            },
        )
        checked(original["artifacts"]["w35_checkpoint"])
        write_json(
            out / "completion.json",
            {
                "status": "TRAIN_ALIGNMENT_SMALL_FIT_COMPLETED",
                "config_sha256": args.sha256,
                "result_sha256": sha256(out / "result.json"),
                "test_forwards": 0,
                "development_forwards": 0,
                "optimizer_updates": 160,
            },
        )
        status("COMPLETED", optimizer_updates=160)
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
