from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from agrimoe.data import MultimodalBatch, MultimodalCollator, UnifiedAgriSample
from agrimoe.trainers import Stage1Trainer, Stage1TrainerConfig


class ToyStage1Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, batch: MultimodalBatch) -> dict[str, object]:
        rgb = batch.modalities["rgb"]
        reconstruction = (self.scale - rgb.mean()).square()
        return {
            "losses": {"reconstruction": reconstruction, "total": reconstruction},
            "modality_counts": batch.modality_mask.sum(dim=0),
            "valid_pair_count": sum(pair_id is not None for pair_id in batch.pair_ids),
        }


def make_loader() -> DataLoader:
    samples = [
        UnifiedAgriSample(
            sample_id=f"sample-{index}",
            rgb=torch.full((3, 4, 4), float(index + 1)),
            pair_id=f"pair-{index}" if index % 2 == 0 else None,
        )
        for index in range(5)
    ]
    return DataLoader(
        samples,
        batch_size=2,
        shuffle=False,
        collate_fn=MultimodalCollator(),
    )


def test_stage1_trainer_accumulates_logs_and_saves_checkpoint(tmp_path: Path) -> None:
    model = ToyStage1Model()
    trainer = Stage1Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        Stage1TrainerConfig(
            output_dir=str(tmp_path),
            epochs=1,
            accumulation_steps=2,
            amp=False,
            log_every=10,
        ),
        torch.device("cpu"),
        run_config={"test": True},
    )
    history = trainer.fit(make_loader())

    assert trainer.global_step == 2
    assert len(history) == 1
    assert set(history[0]["losses"]) == {"reconstruction", "total"}
    assert history[0]["modality_ratios"] == {"rgb": 1.0, "msi": 0.0, "hsi": 0.0}
    assert history[0]["valid_pair_count"] == 3
    assert (tmp_path / "checkpoint_last.pt").is_file()
    assert (tmp_path / "run_config.json").is_file()
    assert (tmp_path / "history.jsonl").is_file()


def test_stage1_trainer_resumes_optimizer_epoch_and_global_step(tmp_path: Path) -> None:
    first_model = ToyStage1Model()
    first = Stage1Trainer(
        first_model,
        torch.optim.AdamW(first_model.parameters(), lr=0.01),
        Stage1TrainerConfig(output_dir=str(tmp_path), epochs=1, amp=False),
        torch.device("cpu"),
    )
    first.fit(make_loader())

    resumed_model = ToyStage1Model()
    resumed = Stage1Trainer(
        resumed_model,
        torch.optim.AdamW(resumed_model.parameters(), lr=0.01),
        Stage1TrainerConfig(output_dir=str(tmp_path), epochs=2, amp=False),
        torch.device("cpu"),
    )
    history = resumed.fit(make_loader(), resume=tmp_path / "checkpoint_last.pt")

    assert len(history) == 1
    assert history[0]["epoch"] == 1
    assert resumed.global_step == 6


def test_stage1_trainer_saves_best_validation_checkpoint(tmp_path: Path) -> None:
    model = ToyStage1Model()
    trainer = Stage1Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        Stage1TrainerConfig(output_dir=str(tmp_path), epochs=1, amp=False),
        torch.device("cpu"),
    )

    history = trainer.fit(make_loader(), validation_loader=make_loader())

    assert "validation" in history[0]
    assert history[0]["validation"]["global_step"] == trainer.global_step
    assert (tmp_path / "checkpoint_best.pt").is_file()
