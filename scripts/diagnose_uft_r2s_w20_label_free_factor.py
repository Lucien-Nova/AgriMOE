#!/usr/bin/env python3
"""Diagnose label-free Q-Former and Router concept injection on Train-only data.

The factor runner never reads Calibration or Test manifests. It obtains crop and
disease posteriors from the frozen Stage 2 concept head, then evaluates the four
registered combinations of Q-Former and Router conditioning against Q0-R0.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.train_evaluate_uft_r2s_factor import R2SCacheDataset, balanced_indices
from scripts.train_uft_r2s_strong_baseline_seed import build_strong_baseline
from agrimoe.models.moe.entity_conditioned import attach_entity_conditioned_controller


FACTORS = ("Q0-R0", "QP-R0", "Q0-RP", "QP-RP")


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
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def zero_semantics_batch(batch: Any) -> Any:
    """Remove all source metadata concepts before Q-Former or Router execution."""

    stage2 = replace(
        batch.stage2,
        concept_targets=torch.zeros_like(batch.stage2.concept_targets),
        concept_mask=torch.zeros_like(batch.stage2.concept_mask),
    )
    return replace(batch, stage2=stage2)


def entity_slices(vocabulary: ConceptVocabulary) -> dict[str, tuple[int, int]]:
    offsets: dict[str, tuple[int, int]] = {}
    start = 0
    for name, terms in vocabulary.categories.items():
        offsets[name] = (start, start + len(terms))
        start += len(terms)
    return {name: offsets[name] for name in ("crop", "disease")}


def predicted_entity_targets(
    logits: torch.Tensor, vocabulary: ConceptVocabulary
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep only frozen-head crop/disease posteriors as model-derived concepts."""

    targets = torch.zeros_like(logits)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    for start, end in entity_slices(vocabulary).values():
        targets[:, start:end] = logits[:, start:end].float().softmax(dim=-1)
        mask[:, start:end] = True
    return targets, mask


@contextlib.contextmanager
def optional_router_override(
    controller: Any,
    override: tuple[torch.Tensor, torch.Tensor] | None,
) -> Iterator[None]:
    if override is None:
        yield
    else:
        with controller.predicted_entity_concepts(*override):
            yield


def run_factor(
    bridge: torch.nn.Module,
    controller: Any,
    batch: Any,
    *,
    factor: str,
    predicted: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, Any]:
    q_predicted = factor in {"QP-R0", "QP-RP"}
    r_predicted = factor in {"Q0-RP", "QP-RP"}
    bridge.stage2_model.query_model.set_concept_conditioning(q_predicted)
    zero_targets = torch.zeros_like(batch.stage2.concept_targets)
    zero_mask = torch.zeros_like(batch.stage2.concept_mask)
    predicted_batch = replace(
        batch,
        stage2=replace(
            batch.stage2,
            concept_targets=predicted[0],
            concept_mask=predicted[1],
        ),
    )
    # QP receives only frozen-head posteriors. The Router is independently overridden
    # so QP-R0 cannot accidentally inherit the Q-Former's predicted concepts.
    stage2_batch = predicted_batch if q_predicted else zero_semantics_batch(batch)
    router_override = predicted if r_predicted else (zero_targets, zero_mask)
    with optional_router_override(controller, router_override):
        output = bridge(stage2_batch)
    losses = output["per_sample_language_loss"].float().detach().cpu()
    return {
        "mean_language_loss": float(losses.mean()),
        "per_sample_language_loss": losses.tolist(),
        "finite": bool(torch.isfinite(losses).all()),
        "factor": factor,
    }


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


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.max_samples < 0:
        raise ValueError("batch size and sample limit must be non-negative/positive")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W20 output: {args.output_dir}")
    if sha256_file(args.cache) != args.cache_sha256:
        raise ValueError("W20 cache SHA-256 mismatch")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    payload = load_private_mmap_cache(args.cache)
    train_indices = balanced_indices(payload, "train", 2 if args.smoke else 500)
    if args.max_samples:
        train_indices = train_indices[: args.max_samples]
    dataset = R2SCacheDataset(payload, train_indices)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )

    protocol = {
        "architecture": {"dedicated_question_queries": 4},
        "scope": "W20 label-free Q-Former/Router 2x2 Train-only factor",
    }
    bridge, model_audit = build_strong_baseline(model_args(args), protocol, device)
    controller = attach_entity_conditioned_controller(bridge)
    bridge.eval()
    factor_losses = {factor: [] for factor in FACTORS}
    prediction_shape = None
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            control_batch = zero_semantics_batch(batch)
            bridge.stage2_model.query_model.set_concept_conditioning(False)
            with controller.predicted_entity_concepts(
                torch.zeros_like(control_batch.stage2.concept_targets),
                torch.zeros_like(control_batch.stage2.concept_mask),
            ):
                control = bridge(control_batch)
            factor_losses["Q0-R0"].extend(
                control["per_sample_language_loss"].float().detach().cpu().tolist()
            )
            predicted = predicted_entity_targets(
                control["stage2_output"]["predictions"]["concept_logits"], vocabulary
            )
            prediction_shape = list(predicted[0].shape)
            # The control forward is already the exact Q0-R0 route; avoid a duplicate
            # long-sequence Qwen pass before evaluating the three interventions.
            for factor in FACTORS[1:]:
                result = run_factor(
                    bridge,
                    controller,
                    batch,
                    factor=factor,
                    predicted=predicted,
                )
                factor_losses[factor].extend(result["per_sample_language_loss"])

    if not factor_losses["Q0-R0"]:
        raise RuntimeError("W20 produced no Train-only samples")
    control_losses = np.asarray(factor_losses["Q0-R0"], dtype=np.float64)
    factors: dict[str, Any] = {}
    for factor in FACTORS:
        values = np.asarray(factor_losses[factor], dtype=np.float64)
        delta = values - control_losses
        factors[factor] = {
            "sample_count": int(len(values)),
            "mean_language_loss": float(values.mean()),
            "delta_vs_Q0-R0": float(delta.mean()),
            "win_fraction_vs_Q0-R0": float((delta < 0).mean()),
            "finite": bool(np.isfinite(values).all()),
        }
    report = {
        "format_version": 1,
        "scope": "AgriMoE UFT-R2-S W20 label-free Q-Former/Router factor",
        "status": "SMOKE_ONLY" if args.smoke else "TRAIN_ONLY_DIAGNOSTIC",
        "seed": args.seed,
        "cache": {"path": str(args.cache.resolve()), "sha256": args.cache_sha256},
        "records": len(train_indices),
        "factor_order": list(FACTORS),
        "predicted_entity_shape": prediction_shape,
        "factors": factors,
        "model": model_audit,
        "policy": {
            "train_only_records": len(train_indices),
            "calibration_forward_count": 0,
            "holdout_forward_count": 0,
            "formal_test_forward_count": 0,
            "source_concept_labels_used_as_model_input": False,
            "predicted_concepts_from_frozen_stage2_head": True,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output_dir / "result.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
