#!/usr/bin/env python3
"""Smoke the W21 control/candidate evaluation path on Train-only cached tokens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json
from scripts.evaluate_uft_r2s_w21_independent_confirmation import (
    build_models,
    model_forward,
    question_only_batch,
    shuffled_batch,
)
from scripts.train_evaluate_uft_r2s_factor import balanced_indices
from scripts.train_uft_r2s_strong_baseline_seed import StrongBaselineDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template-protocol", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--w21-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = json.loads(args.template_protocol.read_text())
    protocol["execution"]["model_seed"] = 20260891
    protocol["architecture"] = {"dedicated_question_queries": 4}
    protocol["runtime_inputs"]["w21_checkpoint"] = {
        "path": str(args.w21_checkpoint.resolve())
    }
    payload = load_private_mmap_cache(args.cache)
    indices = balanced_indices(payload, "train", 1)[:5]
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    loader = DataLoader(
        StrongBaselineDataset(payload, indices),
        batch_size=5,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    device = torch.device("cuda")
    control, candidate, _, model_audit = build_models(protocol, device)
    batch = next(iter(loader)).to(device)
    with torch.no_grad():
        control_output, control_generated = model_forward(
            control, batch, generate=True, max_new_tokens=8
        )
        candidate_output, candidate_generated = model_forward(
            candidate, batch, generate=True, max_new_tokens=8
        )
        question_output, _ = model_forward(
            candidate, question_only_batch(batch), generate=False, max_new_tokens=8
        )
        shuffled_output, _ = model_forward(
            candidate, shuffled_batch(batch), generate=False, max_new_tokens=8
        )
    tensors = (
        control_output["per_sample_language_loss"],
        candidate_output["per_sample_language_loss"],
        question_output["per_sample_language_loss"],
        shuffled_output["per_sample_language_loss"],
    )
    checks = {
        "sample_count": len(batch.answers) == 5,
        "all_losses_finite": all(bool(torch.isfinite(value).all()) for value in tensors),
        "control_generation_count": len(control_generated) == 5,
        "candidate_generation_count": len(candidate_generated) == 5,
        "parameter_gradients_created": not any(
            parameter.grad is not None
            for model in (control, candidate)
            for parameter in model.parameters()
        ),
    }
    report = {
        "format_version": 1,
        "scope": "W21 independent-confirmation model-path Train-only smoke",
        "status": "W21_CONFIRMATION_MODEL_SMOKE_PASSED" if all(checks.values()) else "W21_CONFIRMATION_MODEL_SMOKE_FAILED",
        "checks": checks,
        "model_audit": model_audit,
        "losses": {
            "control": float(tensors[0].mean().cpu()),
            "candidate": float(tensors[1].mean().cpu()),
            "question_only": float(tensors[2].mean().cpu()),
            "shuffled": float(tensors[3].mean().cpu()),
        },
        "policy": {
            "partition": "Train-only",
            "w21i_identity_forwards": 0,
            "answer_text_loaded_from_w21i": False,
            "calibration_forwards": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_updates": 0,
        },
    }
    atomic_write_json(args.output, report)
    print(json.dumps(report, indent=2), flush=True)
    if not all(checks.values()):
        raise RuntimeError("W21 confirmation model smoke failed")


if __name__ == "__main__":
    main()
