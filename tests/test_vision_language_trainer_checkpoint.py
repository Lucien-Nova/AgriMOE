import torch
from torch import nn

from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig


class TinyTrainableModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.router = nn.Linear(3, 2)
        self.frozen_base = nn.Linear(3, 3)
        for parameter in self.frozen_base.parameters():
            parameter.requires_grad_(False)


class EvaluationBatch:
    def __init__(self, answers: tuple[str, ...]) -> None:
        self.answers = answers

    def to(self, _device: torch.device) -> "EvaluationBatch":
        return self


class TinyEvaluationModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))
        self.calls = 0

    def forward(self, _batch: EvaluationBatch) -> dict[str, torch.Tensor]:
        losses = (torch.tensor(2.0), torch.tensor(4.0))
        loss = losses[self.calls]
        self.calls += 1
        return {"loss": loss}

    def generate(self, batch: EvaluationBatch, **_kwargs: object) -> list[str]:
        return list(batch.answers)


def test_checkpoint_keeps_parameters_frozen_during_final_phase(tmp_path) -> None:
    model = TinyTrainableModel()
    trainer = VisionLanguageTrainer(
        model,
        torch.optim.AdamW(model.router.parameters()),
        VisionLanguageTrainerConfig(output_dir=str(tmp_path), epochs=1, amp=False),
        torch.device("cpu"),
    )
    for parameter in model.router.parameters():
        parameter.requires_grad_(False)

    trainer.save_trainable_checkpoint(next_epoch=1)
    payload = torch.load(
        tmp_path / "checkpoint_trainable.pt", map_location="cpu", weights_only=False
    )

    assert set(payload["trainable_model"]) == {"router.weight", "router.bias"}
    assert payload["next_epoch"] == 1
    assert (tmp_path / "checkpoint_epoch_001.pt").is_file()


def test_formal_evaluation_reports_dataset_task_macro_metrics(tmp_path) -> None:
    model = TinyEvaluationModel()
    trainer = VisionLanguageTrainer(
        model,
        torch.optim.AdamW(model.parameters()),
        VisionLanguageTrainerConfig(
            output_dir=str(tmp_path),
            epochs=1,
            amp=False,
            generation_samples=3,
        ),
        torch.device("cpu"),
        evaluation_groups=(("DatasetA", 0), ("DatasetA", 0), ("DatasetB", 1)),
    )
    loader = [EvaluationBatch(("healthy", "diseased")), EvaluationBatch(("rice",))]

    metrics = trainer.evaluate(loader)

    assert metrics["macro_dataset_task_token_f1"] == 1.0
    assert metrics["macro_dataset_task_loss"] == 3.0
    assert metrics["dataset_task_metrics"]["DatasetA::task_0"]["loss"] == 2.0
    assert metrics["dataset_task_metrics"]["DatasetB::task_1"]["loss"] == 4.0
