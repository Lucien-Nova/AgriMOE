#!/usr/bin/env python3
"""Train one pre-registered Stage 3 Revision 6 causal expert-binding Seed."""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)
from agrimoe.trainers import VisionLanguageTrainerConfig
from agrimoe.trainers.stage3_revision6_causal_trainer import (
    Stage3Revision6CausalTrainer,
)

from scripts.evaluate_stage3_revision5_development import load_r5_overlay
from scripts.train_stage3_revision5_seed import (
    REGISTERED_SEEDS,
    SpectralTripletBatchSampler,
    build_bridge,
    data_order_sha,
    flatten_pair_samples,
    load_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint-sha256", required=True)
    parser.add_argument("--m2-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--m2-parent-sha256", required=True)
    parser.add_argument("--r4-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--r4-parent-sha256", required=True)
    parser.add_argument("--r5-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--r5-parent-sha256", required=True)
    parser.add_argument("--r5-parent-summary", type=Path, required=True)
    parser.add_argument("--r4-cache", type=Path, required=True)
    parser.add_argument("--r4-cache-sha256", required=True)
    parser.add_argument("--r5-cache", type=Path, required=True)
    parser.add_argument("--r5-cache-sha256", required=True)
    parser.add_argument("--r5-cache-report", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--r6-config", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def load_r6_config(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text())
    if document.get("candidate_id") != "R6-CausalExpertBindingTop2":
        raise ValueError("R6 runner accepts only the pre-registered candidate")
    if float(document.get("absolute_spectral_anchor_weight", -1.0)) != 0.0:
        raise ValueError("Revision 6 forbids an absolute spectral anchor")
    if int(document["phase_a_epochs"]) != 3 or int(document["phase_b_epochs"]) != 2:
        raise ValueError("Revision 6 formal schedule must remain 3+2 Epoch")
    return document


def overlay_names(model: torch.nn.Module) -> set[str]:
    """Return exactly the E3 Adapter and modality branch names saved by R6."""

    fragments = (
        ".specialists.3.adapter.",
        ".condition_encoder.modality_embedding.",
        ".condition_encoder.modality_norm.",
        ".router.modality_projection.",
    )
    return {
        name
        for name, _ in model.named_parameters()
        if any(fragment in name for fragment in fragments)
    }


def main() -> None:
    args = parse_args()
    is_smoke = args.max_train_batches > 0 and "smoke" in args.output_dir.name
    if args.seed not in REGISTERED_SEEDS:
        raise ValueError("R6 requires one of the three registered Seeds")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite R6 output: {args.output_dir}")
    checked = (
        (args.stage2_trainable_checkpoint, args.stage2_checkpoint_sha256, "Stage2"),
        (args.m2_parent_checkpoint, args.m2_parent_sha256, "M2 parent"),
        (args.r4_parent_checkpoint, args.r4_parent_sha256, "R4 parent"),
        (args.r5_parent_checkpoint, args.r5_parent_sha256, "R5 parent"),
        (args.r4_cache, args.r4_cache_sha256, "R4 cache"),
        (args.r5_cache, args.r5_cache_sha256, "R5 cache"),
    )
    for path, expected, label in checked:
        if sha256_file(path) != expected:
            raise ValueError(f"{label} SHA-256 mismatch")
    parent_summary = json.loads(args.r5_parent_summary.read_text())
    if (
        parent_summary.get("passed") is not True
        or parent_summary.get("seed") != args.seed
        or parent_summary["checkpoint"]["sha256"] != args.r5_parent_sha256
        or parent_summary["engineering_checks"].get("auxiliary_loss_applied") is not True
    ):
        raise ValueError("R5 parent summary does not authorize Revision 6")
    cache_report = json.loads(args.r5_cache_report.read_text())
    if cache_report.get("passed") is not True or cache_report.get("cache_sha256") != args.r5_cache_sha256:
        raise ValueError("R5 cache report does not authorize Revision 6")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("R6 training requires CUDA")

    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    r6 = load_r6_config(args.r6_config)
    _, r5_model_config = load_config(args.r5_model_config, vocabulary.size)
    stage2_checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.stage2_checkpoint_sha256,
    )
    r4_cache = load_private_mmap_cache(args.r4_cache)
    r5_cache = load_private_mmap_cache(args.r5_cache)
    if not r5_cache.get("audit", {}).get("passed"):
        raise ValueError("paired spectral cache audit did not pass")
    rehearsal = r4_cache["train"]
    pair_records = r5_cache["train_pairs"]
    train_samples = rehearsal + flatten_pair_samples(pair_records)

    bridge, load_audit = build_bridge(
        args, vocabulary, r5_model_config, stage2_checkpoint, device
    )
    r5_load = load_r5_overlay(
        bridge, args.r5_parent_checkpoint, args.r5_parent_sha256
    )
    controller = bridge.moe_controller
    controller.capture_revision5_parent_state()
    controller.configure_revision6_expert_binding()

    adapter = build_frozen_revision3_rgb_adapter(stage2_checkpoint, bottleneck_dim=128)
    collator = Revision3VisionLanguageCollator(vocabulary, adapter)
    phase_a_epochs = 1 if is_smoke else int(r6["phase_a_epochs"])
    phase_b_epochs = 1 if is_smoke else int(r6["phase_b_epochs"])
    sampler_seed = args.seed + 800_003
    batch_sampler = SpectralTripletBatchSampler(
        rehearsal,
        pair_records,
        groups_per_dataset=int(r6["groups_per_dataset"]),
        seed=sampler_seed,
        max_batches=args.max_train_batches,
    )
    train_loader = DataLoader(
        train_samples,
        batch_sampler=batch_sampler,
        collate_fn=collator,
    )
    initial_trainable = [parameter for parameter in bridge.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        initial_trainable,
        lr=float(r6["phase_a_learning_rate"]),
        weight_decay=float(r6["weight_decay"]),
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    trainer = Stage3Revision6CausalTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir),
            epochs=phase_a_epochs + phase_b_epochs,
            accumulation_steps=int(r6["accumulation_steps"]),
            max_grad_norm=float(r6["max_grad_norm"]),
            amp=True,
            generation_samples=1,
            max_new_tokens=16,
            evaluate_each_epoch=False,
            evaluate_final=False,
        ),
        device,
        run_config={
            "stage": "Stage 3 Revision 6 causal expert binding",
            "seed": args.seed,
            "smoke_only": is_smoke,
            "candidate": r6,
            "protocol_sha256": sha256_file(args.protocol),
            "r6_config_sha256": sha256_file(args.r6_config),
            "r5_parent": r5_load,
            "parent_load": load_audit,
            "r4_cache_sha256": args.r4_cache_sha256,
            "r5_cache_sha256": args.r5_cache_sha256,
            "sampler_seed": sampler_seed,
            "data_order_sha256": data_order_sha(
                batch_sampler, phase_a_epochs + phase_b_epochs
            ),
            "development_forward_count": 0,
            "bigearthnet_formal_forward_count": 0,
        },
        language_objective="sample-balanced",
        phase_a_epochs=phase_a_epochs,
        phase_b_epochs=phase_b_epochs,
        phase_a_learning_rate=float(r6["phase_a_learning_rate"]),
        phase_b_learning_rate=float(r6["phase_b_learning_rate"]),
        weight_decay=float(r6["weight_decay"]),
        warmup_ratio=float(r6["warmup_ratio"]),
        distillation_top_k=int(r6["token_distillation_top_k"]),
        rgb_token_distillation_weight=float(r6["rgb_token_distillation_weight"]),
        rgb_route_distillation_weight=float(r6["rgb_route_distillation_weight"]),
        causal_margin=float(r6["causal_margin"]),
        causal_margin_weight=float(r6["causal_margin_weight"]),
        specificity_margin=float(r6["specificity_margin"]),
        specificity_margin_weight=float(r6["specificity_margin_weight"]),
    )
    expected_overlay = overlay_names(bridge)
    trainer.checkpoint_parameter_names = expected_overlay
    history = trainer.fit_two_phase(train_loader)
    checkpoint_path = args.output_dir / "checkpoint_trainable.pt"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    change_norms = controller.revision6_parent_change_norms()
    finite_counterfactual = all(
        math.isfinite(record["train"][name])
        for record in history
        for name in (
            "causal_margin_loss",
            "specificity_margin_loss",
            "spectral_e3_effect",
            "rgb_e3_effect",
        )
    )
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 6 causal expert-binding Seed",
        "seed": args.seed,
        "smoke_only": is_smoke,
        "candidate_id": r6["candidate_id"],
        "history": history,
        "phase_gradient_verified": trainer.phase_gradient_verified,
        "parent_change_norms": change_norms,
        "overlay_parameter_count": sum(
            parameter.numel()
            for name, parameter in bridge.named_parameters()
            if name in expected_overlay
        ),
        "overlay_parameter_names": sorted(expected_overlay),
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "engineering_checks": {
            "exact_r5_parent_loaded": r5_load["exact_load"],
            "overlay_key_set_exact": set(payload["trainable_model"]) == expected_overlay,
            "two_phase_gradients_verified": all(trainer.phase_gradient_verified.values()),
            "expert_parameters_changed": change_norms["expert_l2"] > 0.0,
            "modality_parameters_changed": change_norms["modality_l2"] > 0.0,
            "finite_training": all(math.isfinite(record["train"]["loss"]) for record in history),
            "finite_counterfactual_losses": finite_counterfactual,
            "development_not_used": True,
            "bigearthnet_formal_not_used": True,
        },
    }
    summary["passed"] = all(summary["engineering_checks"].values())
    (args.output_dir / "seed_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not summary["passed"]:
        raise RuntimeError("R6 Seed failed engineering checks")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
