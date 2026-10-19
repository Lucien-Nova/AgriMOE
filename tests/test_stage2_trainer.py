from pathlib import Path

import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, Stage2Collator
from agrimoe.models.query_former import (
    DynamicQueryConfig,
    Stage2QueryModel,
    Stage2TrainingModel,
)
from agrimoe.trainers import Stage2Trainer, Stage2TrainerConfig
from scripts.train_stage2 import SyntheticStage2Dataset


def test_stage2_trainer_saves_history_checkpoint_and_attention(tmp_path: Path) -> None:
    vocabulary = ConceptVocabulary.load("configs/concepts/agriculture_v1.json")
    dataset = SyntheticStage2Dataset(8, visual_dim=16, text_dim=12, seed=3)
    loader = DataLoader(
        dataset,
        batch_size=4,
        collate_fn=Stage2Collator(vocabulary),
    )
    query_model = Stage2QueryModel(
        visual_dim=16,
        hidden_dim=16,
        output_dim=24,
        num_tasks=4,
        concept_vocabulary_size=vocabulary.size,
        text_embedding_dim=12,
        query_config=DynamicQueryConfig(
            base_queries=4,
            task_queries=2,
            concept_queries=2,
            text_queries=1,
        ),
        num_layers=1,
        num_heads=4,
    )
    model = Stage2TrainingModel(query_model)
    forward_output = model(next(iter(loader)))
    assert forward_output["predictions"]["query_tokens"].shape == (4, 9, 16)
    trainer = Stage2Trainer(
        model,
        torch.optim.AdamW(model.parameters(), lr=1e-3),
        Stage2TrainerConfig(output_dir=str(tmp_path), epochs=2, amp=False),
        torch.device("cpu"),
    )
    history = trainer.fit(loader)

    assert len(history) == 2
    assert torch.isfinite(torch.tensor(history[-1]["losses"]["total"]))
    assert (tmp_path / "checkpoint_last.pt").is_file()
    assert (tmp_path / "history.jsonl").is_file()
    assert (tmp_path / "attention_epoch_001.pt").is_file()

    evaluation = trainer.evaluate(loader, split="synthetic")
    assert evaluation["task_sample_count"] == len(dataset)
    assert 0.0 <= evaluation["task_accuracy"] <= 1.0
    assert 0.0 <= evaluation["concept_micro_f1"] <= 1.0
    assert "retrieval_first_to_second_r@1" in evaluation
    assert "query_task_separation" in evaluation
    assert (tmp_path / "evaluation_synthetic.json").is_file()
