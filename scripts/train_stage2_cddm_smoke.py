#!/usr/bin/env python3
"""Run controlled CDDM Stage 2 Query-Former ablation smoke experiments."""

from __future__ import annotations

import argparse
import collections
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from agrimoe.data import (
    CDDM_TASKS,
    CDDMDataset,
    ConceptVocabulary,
    MultimodalCollator,
    Stage2Collator,
    Stage2Sample,
    classify_cddm_question,
)
from agrimoe.models.backbones import DOFABackboneAdapter
from agrimoe.models.encoders import WavelengthAwareBandTokenizer
from agrimoe.models.fusion import DOFAStage1VisualTokenizer
from agrimoe.models.language import HashedTextEncoder
from agrimoe.models.query_former import (
    DynamicQueryConfig,
    Stage2QueryModel,
    Stage2TrainingModel,
)
from agrimoe.trainers import Stage2Trainer, Stage2TrainerConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-configs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def select_balanced_unique_indices(dataset: CDDMDataset, count: int) -> list[int]:
    """Round-robin task families while selecting at most one question per image."""

    buckets: dict[str, list[int]] = collections.defaultdict(list)
    for index, record in enumerate(dataset.records):
        task = classify_cddm_question(record["question"])
        buckets[task].append(index)
    selected: list[int] = []
    used_images: set[str] = set()
    cursors = {task: 0 for task in buckets}
    while len(selected) < min(count, len(dataset)):
        added = False
        for task in CDDM_TASKS:
            bucket = buckets.get(task, [])
            cursor = cursors.get(task, 0)
            while cursor < len(bucket):
                candidate = bucket[cursor]
                cursor += 1
                image_relative = dataset.records[candidate]["image_relative"]
                if image_relative in used_images:
                    continue
                selected.append(candidate)
                used_images.add(image_relative)
                added = True
                break
            cursors[task] = cursor
            if len(selected) >= count:
                break
        if not added:
            break
    if not selected:
        raise ValueError("could not select any unique CDDM samples")
    return selected


def build_visual_tokenizer(args: argparse.Namespace, device: torch.device) -> nn.Module:
    """Recreate only transferable Stage 1 modules; reconstruction heads stay discarded."""

    visual_encoder = DOFABackboneAdapter(
        str(args.dofa_checkpoint),
        source_root=str(args.dofa_source_root),
        image_size=224,
        frozen=True,
    )
    band_tokenizer = WavelengthAwareBandTokenizer(output_dim=256)
    alignment_projector = nn.Sequential(
        nn.LayerNorm(visual_encoder.feature_dim),
        nn.Linear(visual_encoder.feature_dim, 256),
    )
    tokenizer = DOFAStage1VisualTokenizer(
        visual_encoder,
        band_tokenizer,
        alignment_projector,
        feature_dim=256,
        freeze=True,
    )
    tokenizer.load_stage1_checkpoint(args.stage1_checkpoint)
    return tokenizer.to(device).eval()


def tokenize_samples(
    dataset: CDDMDataset,
    indices: list[int],
    tokenizer: nn.Module,
    device: torch.device,
    text_dim: int,
) -> list[Stage2Sample]:
    """Tokenize each unique RGB image once and retain its reviewed CDDM semantics."""

    selected = [dataset[index] for index in indices]
    collator = MultimodalCollator(variable_bands="pad")
    text_encoder = HashedTextEncoder(text_dim)
    output: list[Stage2Sample] = []
    tokenizer.eval()
    with torch.no_grad():
        for start in range(0, len(selected), 8):
            source_batch = selected[start : start + 8]
            image_batch = collator([sample.image for sample in source_batch]).to(device)
            visual = tokenizer(image_batch)
            for index, sample in enumerate(source_batch):
                valid = visual.mask[index]
                output.append(
                    Stage2Sample(
                        sample_id=sample.sample_id,
                        visual_tokens=visual.tokens[index][valid].cpu(),
                        modality_ids=visual.modality_ids[index][valid].cpu(),
                        semantics=sample.semantics,
                        # Feature hashing is intentionally limited to interface smoke tests;
                        # full acceptance later replaces it with the configured language model.
                        text_embedding=text_encoder(sample.question),
                        pair_id=sample.image.pair_id,
                        token_type_ids=visual.token_type_ids[index][valid].cpu(),
                        token_wavelengths=visual.wavelengths[index][valid].cpu(),
                    )
                )
    return output


def load_query_config(path: Path) -> tuple[str, DynamicQueryConfig]:
    payload = json.loads(path.read_text())
    config = DynamicQueryConfig(
        base_queries=int(payload.get("base_queries", 16)),
        task_queries=int(payload.get("task_queries", 4)),
        concept_queries=int(payload.get("concept_queries", 8)),
        text_queries=int(payload.get("text_queries", 4)),
        use_task=bool(payload.get("use_task", True)),
        use_concept=bool(payload.get("use_concept", True)),
        use_text=bool(payload.get("use_text", True)),
    )
    return str(payload["query_mode"]), config


def run_experiment(
    args: argparse.Namespace,
    query_path: Path,
    token_samples: list[Stage2Sample],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    text_dim: int,
) -> dict[str, object]:
    query_mode, query_config = load_query_config(query_path)
    # Reset each ablation to the same initialization for a controlled comparison.
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    loader = DataLoader(
        token_samples,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=Stage2Collator(vocabulary),
    )
    query_model = Stage2QueryModel(
        visual_dim=256,
        hidden_dim=64,
        output_dim=128,
        num_tasks=len(CDDM_TASKS),
        concept_vocabulary_size=vocabulary.size,
        text_embedding_dim=text_dim,
        query_config=query_config,
        num_layers=2,
        num_heads=4,
    )
    model = Stage2TrainingModel(query_model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    output_dir = args.output_dir / query_mode
    trainer = Stage2Trainer(
        model,
        optimizer,
        Stage2TrainerConfig(
            output_dir=str(output_dir),
            epochs=args.epochs,
            amp=device.type == "cuda",
        ),
        device,
        run_config={
            **vars(args),
            "query_config": str(query_path),
            "query_mode": query_mode,
            "sample_count": len(token_samples),
        },
    )
    result = trainer.fit(loader)[-1]
    logging.info("CDDM query_mode=%s result=%s", query_mode, result)
    return {"query_mode": query_mode, **result}


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = CDDMDataset(args.annotation, args.image_root, args.split)
    selected_indices = select_balanced_unique_indices(dataset, args.max_samples)
    tokenizer = build_visual_tokenizer(args, device)
    text_dim = 64
    token_samples = tokenize_samples(
        dataset, selected_indices, tokenizer, device, text_dim
    )
    # Release the 588 MB DOFA backbone before running the lightweight Query-Former ablations.
    del tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    results = [
        run_experiment(args, path, token_samples, vocabulary, device, text_dim)
        for path in args.query_configs
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "ablation_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n")
    logging.info("CDDM Stage 2 smoke summary saved to %s", summary_path)


if __name__ == "__main__":
    main()
