#!/usr/bin/env python3
"""Run Stage 2 Query-Former development smoke tests before real VQA data arrives."""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    Stage2Collator,
    Stage2Sample,
)
from agrimoe.models.query_former import (
    DynamicQueryConfig,
    Stage2QueryModel,
    Stage2TrainingModel,
)
from agrimoe.trainers import Stage2Trainer, Stage2TrainerConfig


class SyntheticStage2Dataset(Dataset):
    """Generate task-correlated visual/text features for trainer interface validation."""

    def __init__(
        self,
        size: int,
        visual_dim: int,
        text_dim: int,
        seed: int,
    ) -> None:
        generator = torch.Generator().manual_seed(seed)
        task_visual = torch.randn(4, visual_dim, generator=generator)
        task_text = torch.randn(4, text_dim, generator=generator)
        crops = ("wheat", "rice", "maize", "soybean")
        self.samples = []
        for index in range(size):
            task_id = index % 4
            token_count = 10 + index % 5
            # Every visual token shares a task prototype plus independent observation noise.
            visual_tokens = task_visual[task_id][None].expand(token_count, -1).clone()
            visual_tokens += torch.randn(token_count, visual_dim, generator=generator) * 0.15
            text_embedding = task_text[task_id].clone()
            text_embedding += torch.randn(text_dim, generator=generator) * 0.1
            self.samples.append(
                Stage2Sample(
                    sample_id=f"synthetic-stage2-{index}",
                    visual_tokens=visual_tokens,
                    modality_ids=torch.arange(token_count).remainder(3).long(),
                    semantics=AgriculturalSemantics(
                        task_id=task_id,
                        task_description=f"synthetic task {task_id}",
                        crop=(crops[task_id],),
                        organ=("leaf",),
                    ),
                    text_embedding=text_embedding,
                    pair_id=f"synthetic-stage2-pair-{index}",
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Stage2Sample:
        return self.samples[index]


def query_config(mode: str) -> DynamicQueryConfig:
    flags = {
        "fixed": (False, False, False),
        "task": (True, False, False),
        "concept": (False, True, False),
        "text": (False, False, True),
        "task-concept": (True, True, False),
        "full": (True, True, True),
    }
    use_task, use_concept, use_text = flags[mode]
    return DynamicQueryConfig(
        base_queries=16,
        task_queries=4,
        concept_queries=8,
        text_queries=4,
        use_task=use_task,
        use_concept=use_concept,
        use_text=use_text,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--query-mode",
        choices=("fixed", "task", "concept", "text", "task-concept", "full"),
        default="fixed",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    visual_dim = 48
    text_dim = 32
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    dataset = SyntheticStage2Dataset(args.samples, visual_dim, text_dim, args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=Stage2Collator(vocabulary),
    )
    query_model = Stage2QueryModel(
        visual_dim=visual_dim,
        hidden_dim=64,
        output_dim=128,
        num_tasks=4,
        concept_vocabulary_size=vocabulary.size,
        text_embedding_dim=text_dim,
        query_config=query_config(args.query_mode),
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
            accumulation_steps=args.accumulation_steps,
            amp=not args.no_amp,
        ),
        device,
        run_config=vars(args),
    )
    history = trainer.fit(loader)
    logging.info("Stage 2 %s smoke complete: %s", args.query_mode, history[-1])


if __name__ == "__main__":
    main()
