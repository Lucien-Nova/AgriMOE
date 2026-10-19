#!/usr/bin/env python3
"""Tune a zero-initialized label-free Router posterior gate on Train-only data."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.moe.entity_conditioned import attach_entity_conditioned_controller
from agrimoe.models.moe.label_free_gate import LabelFreePosteriorGate
from scripts.diagnose_uft_r2s_w20_label_free_factor import (
    predicted_entity_targets,
    zero_semantics_batch,
)
from scripts.train_evaluate_uft_r2s_factor import R2SCacheDataset, balanced_indices
from scripts.train_uft_r2s_strong_baseline_seed import build_strong_baseline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-sha256", required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-optimizer-steps", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def model_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        seed=args.seed,
        r6_run_dir=args.r6_run_dir,
        u2_checkpoint=args.u2_checkpoint,
        qwen_model=args.qwen_model,
        concept_vocabulary=args.concept_vocabulary,
        query_config=args.query_config,
        r5_model_config=args.r5_model_config,
    )


def slices(vocabulary: ConceptVocabulary) -> dict[str, tuple[int, int]]:
    result: dict[str, tuple[int, int]] = {}
    start = 0
    for name, terms in vocabulary.categories.items():
        result[name] = (start, start + len(terms))
        start += len(terms)
    return {name: result[name] for name in ("crop", "disease")}


def gated_targets(
    predicted: tuple[torch.Tensor, torch.Tensor],
    gate: torch.Tensor,
    vocabulary: ConceptVocabulary,
) -> torch.Tensor:
    targets = predicted[0].clone()
    for category_index, (start, end) in enumerate(slices(vocabulary).values()):
        targets[:, start:end] *= gate[:, category_index, None]
    return targets


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.max_optimizer_steps < 0:
        raise ValueError("invalid batch size or optimizer-step budget")
    if args.smoke and not args.max_optimizer_steps:
        raise ValueError("smoke requires a bounded optimizer-step budget")
    if not args.smoke and args.max_optimizer_steps:
        raise ValueError("formal gate training must use the complete Train-only budget")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite gate output: {args.output_dir}")
    if sha256_file(args.cache) != args.cache_sha256:
        raise ValueError("W20 gate cache SHA-256 mismatch")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    payload = load_private_mmap_cache(args.cache)
    per_group = 2 if args.smoke else 500
    indices = balanced_indices(payload, "train", per_group)
    dataset = R2SCacheDataset(payload, indices)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    protocol = {"architecture": {"dedicated_question_queries": 4}}
    bridge, model_audit = build_strong_baseline(model_args(args), protocol, device)
    controller = attach_entity_conditioned_controller(bridge)
    bridge.eval()
    gate = LabelFreePosteriorGate(
        crop_classes=len(vocabulary.categories["crop"]),
        disease_classes=len(vocabulary.categories["disease"]),
        num_tasks=max(1, max(int(record["task_id"]) for record in payload["records"]) + 1),
    ).to(device)
    gate.train()
    optimizer = torch.optim.AdamW(gate.parameters(), lr=2e-4, weight_decay=1e-2)
    step = 0
    history: list[dict[str, float]] = []
    initial_gate_max: float | None = None
    max_gate_observed = 0.0
    for batch in loader:
        batch = batch.to(device)
        zero_batch = zero_semantics_batch(batch)
        zero_targets = torch.zeros_like(zero_batch.stage2.concept_targets)
        zero_mask = torch.zeros_like(zero_batch.stage2.concept_mask)
        with torch.no_grad():
            with controller.predicted_entity_concepts(zero_targets, zero_mask):
                control = bridge(zero_batch)
            predicted = predicted_entity_targets(
                control["stage2_output"]["predictions"]["concept_logits"], vocabulary
            )
            control_per_sample = control["per_sample_language_loss"].float().detach()
        crop_start, crop_end = slices(vocabulary)["crop"]
        disease_start, disease_end = slices(vocabulary)["disease"]
        crop_posterior = predicted[0][:, crop_start:crop_end].detach()
        disease_posterior = predicted[0][:, disease_start:disease_end].detach()
        gate_values = gate(
            crop_posterior,
            disease_posterior,
            zero_batch.stage2.task_ids,
            zero_batch.stage2.task_mask,
        )
        observed_gate_max = float(gate_values.detach().max().cpu())
        if initial_gate_max is None:
            initial_gate_max = observed_gate_max
        max_gate_observed = max(max_gate_observed, observed_gate_max)
        candidate_targets = gated_targets(predicted, gate_values, vocabulary)
        with controller.soft_predicted_entity_concepts(
            candidate_targets,
            predicted[1],
            torch.ones(len(candidate_targets), device=candidate_targets.device),
        ):
            candidate = bridge(zero_batch)
        candidate_per_sample = candidate["per_sample_language_loss"].float()
        non_degradation = functional.relu(candidate_per_sample - control_per_sample).mean()
        sparsity = gate_values.mean()
        loss = candidate["language_loss"] + non_degradation + 0.01 * sparsity
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        unclipped_gradient_norm = torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        optimizer.step()
        step += 1
        history.append(
            {
                "optimizer_step": float(step),
                "loss": float(loss.detach().cpu()),
                "control_loss": float(control_per_sample.mean().cpu()),
                "candidate_loss": float(candidate_per_sample.mean().detach().cpu()),
                "gate_mean": float(gate_values.detach().mean().cpu()),
                "gate_max": float(gate_values.detach().max().cpu()),
                "gate_gradient_norm": float(unclipped_gradient_norm.detach().cpu()),
            }
        )
        if step % 10 == 0:
            print(
                f"W20 gate step={step} loss={history[-1]['loss']:.6f} "
                f"control={history[-1]['control_loss']:.6f} "
                f"candidate={history[-1]['candidate_loss']:.6f} "
                f"gate={history[-1]['gate_mean']:.6f}",
                flush=True,
            )
        if args.max_optimizer_steps and step >= args.max_optimizer_steps:
            break

    if not step or initial_gate_max is None or not all(
        np.isfinite(item["loss"]) for item in history
    ):
        raise RuntimeError("W20 gate training did not produce finite optimizer steps")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output_dir / "gate.pt"
    atomic_torch_save(
        checkpoint,
        {
            "format_version": 1,
            "seed": args.seed,
            "trainable_model": {name: value.detach().cpu() for name, value in gate.state_dict().items()},
        },
    )
    report = {
        "format_version": 1,
        "scope": "AgriMoE UFT-R2-S W20 zero-initialized label-free Router posterior gate",
        "status": "SMOKE_ONLY" if args.smoke else "TRAIN_ONLY_TUNING",
        "seed": args.seed,
        "records": len(indices),
        "optimizer_steps": step,
        "train_mean_control_loss": float(np.mean([item["control_loss"] for item in history])),
        "train_mean_candidate_loss": float(np.mean([item["candidate_loss"] for item in history])),
        "train_candidate_minus_control": float(
            np.mean([item["candidate_loss"] - item["control_loss"] for item in history])
        ),
        "final_gate_mean": history[-1]["gate_mean"],
        "final_gate_max": history[-1]["gate_max"],
        "history_tail": history[-20:],
        "initial_gate_max_observed": initial_gate_max,
        "max_gate_observed": max_gate_observed,
        "checkpoint": {"path": str(checkpoint.resolve()), "sha256": sha256_file(checkpoint)},
        "model": model_audit,
        "policy": {
            "qformer_concept_conditioning": False,
            "router_only_posterior_gate": True,
            "source_concept_labels_used_as_model_input": False,
            "calibration_forward_count": 0,
            "holdout_forward_count": 0,
            "formal_test_forward_count": 0,
        },
    }
    atomic_write_json(args.output_dir / "result.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
