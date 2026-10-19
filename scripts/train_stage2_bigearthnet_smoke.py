#!/usr/bin/env python3
"""Run a real BigEarthNet RGB/MSI-to-text Stage 2 interface smoke test."""

from __future__ import annotations

import argparse
import collections
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import (
    AgriculturalSemantics,
    BigEarthNetMSIPatchDataset,
    BigEarthNetTextDataset,
    ConceptVocabulary,
    MultimodalCollator,
    Stage2Collator,
    Stage2Sample,
    WHUHiPatchDataset,
)
from agrimoe.models.fusion import DOFAStage1VisualTokenizer
from agrimoe.models.language import HashedTextEncoder
from agrimoe.models.pretraining import DOFAUnifiedStage1Model
from agrimoe.models.query_former import (
    DynamicQueryConfig,
    Stage2QueryModel,
    Stage2TrainingModel,
)
from agrimoe.trainers import Stage2Trainer, Stage2TrainerConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--label-index", type=Path, required=True)
    parser.add_argument("--text-parquet", type=Path, required=True)
    parser.add_argument("--hsi-manifest", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_token_samples(
    annotations: BigEarthNetTextDataset,
    tokenizer: DOFAStage1VisualTokenizer,
    text_dim: int,
    max_samples: int,
    device: torch.device,
) -> tuple[list[Stage2Sample], dict[str, int]]:
    category_buckets: dict[str, list[int]] = collections.defaultdict(list)
    for index, (row, _) in enumerate(annotations.records):
        category_buckets[row["category"] or row["type"]].append(index)
    selected_indices = []
    used_patch_ids = set()
    # Round-robin categories while enforcing one annotation per image patch.
    while len(selected_indices) < min(max_samples, len(annotations)):
        added = False
        for category in sorted(category_buckets):
            bucket = category_buckets[category]
            while bucket:
                candidate = bucket.pop(0)
                row, _ = annotations.records[candidate]
                if row["patch_id"] in used_patch_ids:
                    continue
                selected_indices.append(candidate)
                used_patch_ids.add(row["patch_id"])
                added = True
                break
            if len(selected_indices) >= max_samples:
                break
        if not added:
            break
    selected = [annotations[index] for index in selected_indices]
    categories = sorted(
        {
            sample.category or sample.annotation_type
            for sample in selected
        }
    )
    task_ids = {category: index for index, category in enumerate(categories)}
    text_encoder = HashedTextEncoder(text_dim)
    collator = MultimodalCollator(variable_bands="pad")
    token_samples = []
    tokenizer.eval()
    with torch.no_grad():
        for start in range(0, len(selected), 4):
            annotation_batch = selected[start : start + 4]
            image_batch = collator([sample.image for sample in annotation_batch]).to(device)
            visual = tokenizer(image_batch)
            for index, sample in enumerate(annotation_batch):
                valid = visual.mask[index]
                category = sample.category or sample.annotation_type
                # Hashing validates the text interface only; final experiments use an LM encoder.
                text_embedding = text_encoder(sample.instruction)
                token_samples.append(
                    Stage2Sample(
                        sample_id=f"bentxt-{sample.annotation_id}",
                        visual_tokens=visual.tokens[index][valid].cpu(),
                        modality_ids=visual.modality_ids[index][valid].cpu(),
                        semantics=AgriculturalSemantics(
                            task_id=task_ids[category],
                            task_description=(
                                f"BigEarthNet.txt {sample.annotation_type}: {category}"
                            ),
                        ),
                        text_embedding=text_embedding,
                        pair_id=f"bentxt-pair-{sample.annotation_id}",
                        # Preserve Stage 1 token provenance so Query-Former can distinguish
                        # spatial tokens (0) from wavelength-addressable band tokens (1).
                        token_type_ids=visual.token_type_ids[index][valid].cpu(),
                        # Spatial positions carry NaN; finite values are physical wavelengths
                        # in micrometers and align one-to-one with explicit band tokens.
                        token_wavelengths=visual.wavelengths[index][valid].cpu(),
                    )
                )
    return token_samples, task_ids


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    images = BigEarthNetMSIPatchDataset(
        args.image_manifest,
        "all",
        include_derived_rgb=True,
        label_index_path=args.label_index,
    )
    annotations = BigEarthNetTextDataset(
        images,
        args.text_parquet,
        splits=("train",),
        annotation_types=("binary", "mcq", "captioning"),
    )
    hsi_dataset = WHUHiPatchDataset(args.hsi_manifest, "train")
    stage1 = DOFAUnifiedStage1Model(
        msi_channels=len(images.bands),
        hsi_channels=hsi_dataset.raster.header.bands,
        checkpoint_path=str(args.dofa_checkpoint),
        source_root=str(args.dofa_source_root),
    )
    tokenizer = DOFAStage1VisualTokenizer(
        stage1.visual_encoder,
        stage1.band_tokenizer,
        stage1.alignment_projector,
        feature_dim=256,
        freeze=True,
    )
    tokenizer.load_stage1_checkpoint(args.stage1_checkpoint)
    tokenizer = tokenizer.to(device)

    text_dim = 64
    token_samples, task_ids = build_token_samples(
        annotations,
        tokenizer,
        text_dim,
        args.max_samples,
        device,
    )
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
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
        num_tasks=len(task_ids),
        concept_vocabulary_size=vocabulary.size,
        text_embedding_dim=text_dim,
        query_config=DynamicQueryConfig(
            base_queries=16,
            task_queries=4,
            concept_queries=0,
            text_queries=4,
            use_task=True,
            use_concept=False,
            use_text=True,
        ),
        num_layers=2,
        num_heads=4,
    )
    model = Stage2TrainingModel(query_model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    trainer = Stage2Trainer(
        model,
        optimizer,
        Stage2TrainerConfig(
            output_dir=str(args.output_dir),
            epochs=args.epochs,
            amp=True,
        ),
        device,
        run_config={**vars(args), "task_ids": task_ids},
    )
    history = trainer.fit(loader)
    logging.info(
        "BigEarthNet.txt Stage 2 smoke complete: samples=%d tasks=%s result=%s",
        len(token_samples),
        task_ids,
        history[-1],
    )


if __name__ == "__main__":
    main()
