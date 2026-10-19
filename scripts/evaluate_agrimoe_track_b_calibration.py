#!/usr/bin/env python3
"""Evaluate one frozen AgriMoE Track B seed on Calibration only."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig

try:
    from scripts.run_agrimoe_track_b import (
        EFFECTIVE_BATCH,
        EPOCHS,
        TOTAL_UPDATES,
        _parameter_groups,
        build_model,
    )
except ModuleNotFoundError:
    from run_agrimoe_track_b import (  # type: ignore[no-redef]
        EFFECTIVE_BATCH,
        EPOCHS,
        TOTAL_UPDATES,
        _parameter_groups,
        build_model,
    )


ROOT = Path(__file__).resolve().parents[1]
STAGE1_SHA256 = "f2ffa5f75ece3be8ada5924fd028c4c952aea1f6c71a36e0edb232fd2194625f"
REGISTERED_SEEDS = (20260911, 20260912, 20260913)
DATASET_NAMES = {"cddm": "CDDM", "plantexpertvqa": "PlantExpertVQA"}


def _dataset_name(sample: Any) -> str:
    prefix = sample.stage2.sample_id.split("::", 1)[0]
    try:
        return DATASET_NAMES[prefix]
    except KeyError as error:
        raise ValueError(f"unknown cached Track B dataset prefix: {prefix}") from error


class TaskBatchSampler(Sampler[list[int]]):
    """Yield batches that never cross a dataset-task bucket boundary."""

    def __init__(self, samples: list[Any], batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        buckets: dict[tuple[str, int], list[int]] = defaultdict(list)
        for index, sample in enumerate(samples):
            buckets[(_dataset_name(sample), int(sample.stage2.semantics.task_id))].append(index)
        self._batches = [
            indices[start : start + batch_size]
            for key in sorted(buckets)
            for start in range(0, len(buckets[key]), batch_size)
            for indices in (buckets[key],)
        ]

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--train-summary", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--cache-audit", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--moe-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    return parser.parse_args()


def _validate_inputs(args: argparse.Namespace) -> dict[str, Any]:
    if args.seed not in REGISTERED_SEEDS:
        raise ValueError("Calibration requires one of the three registered formal seeds")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing repeated AgriMoE Calibration: {args.output_dir}")
    if sha256_file(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("checkpoint SHA-256 mismatch")
    audit = json.loads(args.cache_audit.read_text())
    actual_cache_sha256 = sha256_file(args.cache_path)
    if (
        audit.get("status") != "PASS"
        or audit.get("sealed_test_used") is not False
        or audit.get("cache_sha256") != actual_cache_sha256
    ):
        raise PermissionError("cache audit does not authorize Calibration-only evaluation")
    summary = json.loads(args.train_summary.read_text())
    if (
        summary.get("status") != "PASS"
        or summary.get("seed") != args.seed
        or summary.get("epochs") != EPOCHS
        or summary.get("total_optimizer_updates") != TOTAL_UPDATES
        or summary.get("effective_batch_size") != EFFECTIVE_BATCH
        or summary.get("sealed_test_used") is not False
        or Path(summary.get("checkpoint", "")).resolve() != args.checkpoint.resolve()
    ):
        raise ValueError("training summary does not authorize this frozen seed")
    return {
        "cache_sha256": actual_cache_sha256,
        "checkpoint_sha256": args.checkpoint_sha256,
        "train_summary": str(args.train_summary.resolve()),
    }


def _load_frozen_model(args: argparse.Namespace, vocabulary: ConceptVocabulary) -> torch.nn.Module:
    device = torch.device("cuda")
    model_args = argparse.Namespace(
        qwen_model=args.qwen_model,
        concept_vocabulary=args.concept_vocabulary,
        query_config=args.query_config,
        moe_config=args.moe_config,
    )
    model = build_model(model_args, vocabulary, device)
    _, _, checkpoint_names = _parameter_groups(model)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("trainable_model")
    if payload.get("next_epoch") != EPOCHS or not isinstance(state, dict):
        raise ValueError("checkpoint is not the completed four-epoch AgriMoE checkpoint")
    if set(state) != checkpoint_names:
        raise ValueError("checkpoint trainable tensor set does not match AgriMoE topology")
    current = model.state_dict()
    for name, tensor in state.items():
        if name not in current or current[name].shape != tensor.shape:
            raise ValueError(f"checkpoint tensor shape mismatch: {name}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"checkpoint contains a non-finite tensor: {name}")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys or set(state).intersection(incompatible.missing_keys):
        raise ValueError("frozen trainable tensors were not loaded exactly")
    return model


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.max_new_tokens <= 0:
        raise ValueError("batch size and max_new_tokens must be positive")
    provenance = _validate_inputs(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cache = load_private_mmap_cache(args.cache_path)
    if cache.get("provenance", {}).get("selection", {}).get("sealed_test_used") is not False:
        raise PermissionError("cached provenance indicates sealed Test use")
    samples = sorted(
        cache["calibration"],
        key=lambda sample: (
            _dataset_name(sample),
            sample.stage2.semantics.task_id,
            sample.stage2.sample_id,
        ),
    )
    if len(samples) != 2283:
        raise ValueError(f"Calibration count drifted: {len(samples)} != 2283")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    model = _load_frozen_model(args, vocabulary)
    collator = VisionLanguageCollator(vocabulary)
    loader = DataLoader(
        samples,
        batch_sampler=TaskBatchSampler(samples, args.batch_size),
        collate_fn=collator,
    )
    evaluation_groups = [
        (
            _dataset_name(sample),
            int(sample.stage2.semantics.task_id),
        )
        for sample in samples
    ]
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.0)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    trainer = VisionLanguageTrainer(
        model,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir),
            epochs=1,
            generation_samples=len(samples),
            max_new_tokens=args.max_new_tokens,
            amp=True,
            evaluate_each_epoch=False,
            evaluate_final=False,
        ),
        torch.device("cuda"),
        run_config={
            "stage": "AgriMoE Track B Calibration-only evaluation",
            "seed": args.seed,
            "checkpoint": {
                "path": str(args.checkpoint.resolve()),
                "sha256": args.checkpoint_sha256,
            },
            "cache": {
                "path": str(args.cache_path.resolve()),
                "sha256": provenance["cache_sha256"],
                "train_summary": provenance["train_summary"],
            },
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "training_performed": False,
            "calibration_used": True,
            "sealed_test_used": False,
        },
        evaluation_groups=evaluation_groups,
    )
    metrics = trainer.evaluate(loader)
    summary = {
        "status": "PASS",
        "seed": args.seed,
        "calibration_count": len(samples),
        "metrics": metrics,
        "checkpoint_sha256": args.checkpoint_sha256,
        "cache_sha256": provenance["cache_sha256"],
        "training_performed": False,
        "calibration_used": True,
        "sealed_test_used": False,
    }
    (args.output_dir / "calibration_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
