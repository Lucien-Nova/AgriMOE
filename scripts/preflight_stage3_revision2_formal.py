#!/usr/bin/env python3
"""Instantiate the formal Revision 2 M0-M4 models before locking long runs."""

from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language.revision3_transfer import load_revision3_checkpoint_state

try:
    from scripts.train_stage3_revision1_formal import optimizer_groups
    from scripts.train_stage3_revision2_formal import MODEL_IDS, build_formal_bridge
except ModuleNotFoundError:
    from train_stage3_revision1_formal import optimizer_groups
    from train_stage3_revision2_formal import MODEL_IDS, build_formal_bridge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage2-checkpoint-sha256", required=True)
    parser.add_argument("--model-configs", type=Path, nargs=5, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--language-learning-rate", type=float, default=2e-5)
    parser.add_argument("--moe-learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260827)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite Revision 2 preflight: {args.output}")
    documents = [json.loads(path.read_text()) for path in args.model_configs]
    if tuple(document.get("model_id") for document in documents) != MODEL_IDS:
        raise ValueError("Revision 2 preflight configs must be ordered M0-M4")

    checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.expected_stage2_checkpoint_sha256,
    )
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Revision 2 formal preflight requires CUDA")

    records = []
    for config_path in args.model_configs:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        document, bridge, transfer_audit = build_formal_bridge(
            args, config_path, vocabulary, checkpoint, device
        )
        _, optimizer_audit = optimizer_groups(bridge, args)
        trainable_count = sum(
            group["parameter_count"] for group in optimizer_audit.values()
        )
        records.append(
            {
                "model_id": document["model_id"],
                "candidate_id": document["candidate_id"],
                "mode": document["mode"],
                "config_sha256": sha256_file(config_path),
                "parent_transfer_exact": transfer_audit["exact_trainable_tensor_set"],
                "trainable_parameter_count": trainable_count,
                "optimizer_groups": optimizer_audit,
                "moe_layer_indices": (
                    list(bridge.moe_controller.layer_indices)
                    if bridge.moe_controller is not None
                    else []
                ),
            }
        )
        # Models are released between variants to reproduce the one-model-at-a-time formal run.
        del bridge
        gc.collect()
        torch.cuda.empty_cache()

    by_id = {record["model_id"]: record for record in records}
    checks = {
        "all_models_instantiated": set(by_id) == set(MODEL_IDS),
        "all_parent_transfers_exact": all(
            record["parent_transfer_exact"] for record in records
        ),
        "m0_remains_dense": by_id["M0"]["moe_layer_indices"] == [],
        "m1_m4_replace_last_third": all(
            len(by_id[model_id]["moe_layer_indices"]) == 12
            for model_id in MODEL_IDS[1:]
        ),
        "m1_m4_parameter_counts_match": len(
            {
                by_id[model_id]["trainable_parameter_count"]
                for model_id in MODEL_IDS[1:]
            }
        )
        == 1,
        "m4_is_frozen_c2": by_id["M4"]["candidate_id"] == "C2",
    }
    report = {
        "format_version": 1,
        "stage": "Stage 3 Revision 2 formal architecture preflight",
        "passed": all(checks.values()),
        "checks": checks,
        "records": records,
        "development_used": False,
        "sealed_test_consumed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise RuntimeError(f"Revision 2 formal preflight failed: {checks}")


if __name__ == "__main__":
    main()
