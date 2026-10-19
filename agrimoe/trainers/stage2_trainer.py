"""AMP-aware Stage 2 trainer with checkpoint and attention diagnostic export."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from agrimoe.evaluation import evaluate_stage2


@dataclass
class Stage2TrainerConfig:
    output_dir: str
    epochs: int = 5
    accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    amp: bool = True
    amp_dtype: str = "float16"
    log_every: int = 1

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.accumulation_steps <= 0:
            raise ValueError("epochs and accumulation_steps must be positive")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if self.amp_dtype not in {"float16", "bfloat16"}:
            raise ValueError("amp_dtype must be float16 or bfloat16")


class Stage2Trainer:
    """Train Stage 2 semantic modules while exporting compact diagnostics each epoch."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: Stage2TrainerConfig,
        device: torch.device,
        run_config: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.global_step = 0
        self.start_epoch = 0
        amp_dtype = torch.float16 if config.amp_dtype == "float16" else torch.bfloat16
        self.amp_dtype = amp_dtype
        amp_enabled = config.amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        (self.output_dir / "run_config.json").write_text(
            json.dumps(
                {"trainer": asdict(config), "run": run_config or {}},
                indent=2,
                default=str,
            )
        )

    def fit(self, loader: Any, resume: str | Path | None = None) -> list[dict[str, Any]]:
        if resume is not None:
            self.load_checkpoint(resume)
        history = []
        for epoch in range(self.start_epoch, self.config.epochs):
            metrics = self._train_epoch(loader, epoch)
            history.append(metrics)
            with (self.output_dir / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(metrics) + "\n")
            self.save_checkpoint(self.output_dir / "checkpoint_last.pt", epoch + 1)
        return history

    def _train_epoch(self, loader: Any, epoch: int) -> dict[str, Any]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss_sums: dict[str, float] = {}
        metric_sums: dict[str, float] = {}
        last_diagnostics = None
        batch_count = 0
        for batch_index, batch in enumerate(loader):
            batch = batch.to(self.device)
            amp_enabled = self.config.amp and self.device.type == "cuda"
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=amp_enabled,
            ):
                output = self.model(batch)
                losses = output["losses"]
                scaled_loss = losses["total"] / self.config.accumulation_steps
            self.scaler.scale(scaled_loss).backward()
            should_step = (batch_index + 1) % self.config.accumulation_steps == 0 or (
                batch_index + 1 == len(loader)
            )
            if should_step:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

            for name, value in losses.items():
                loss_sums[name] = loss_sums.get(name, 0.0) + float(value.detach().item())
            for name, value in output["metrics"].items():
                metric_sums[name] = metric_sums.get(name, 0.0) + float(value.item())
            last_diagnostics = output["diagnostics"]
            batch_count += 1
            if (batch_index + 1) % self.config.log_every == 0:
                logging.info(
                    "epoch=%d batch=%d/%d total_loss=%.6f",
                    epoch,
                    batch_index + 1,
                    len(loader),
                    losses["total"].item(),
                )

        if last_diagnostics is not None:
            # Snapshot tensors stay on CPU so attention inspection never depends on GPU state.
            snapshot = {
                key: value.cpu() if isinstance(value, torch.Tensor) else value
                for key, value in last_diagnostics.items()
            }
            torch.save(snapshot, self.output_dir / f"attention_epoch_{epoch:03d}.pt")
        return {
            "epoch": epoch,
            "global_step": self.global_step,
            "losses": {name: value / batch_count for name, value in loss_sums.items()},
            "metrics": {name: value / batch_count for name, value in metric_sums.items()},
        }

    def save_checkpoint(self, path: str | Path, next_epoch: int) -> None:
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(),
                "next_epoch": next_epoch,
                "global_step": self.global_step,
                "trainer_config": asdict(self.config),
            },
            path,
        )

    def evaluate(self, loader: Any, split: str = "val") -> dict[str, Any]:
        """Run exact split-level C2.4 metrics and persist a reproducible JSON artifact."""

        if not split.strip():
            raise ValueError("evaluation split name must be non-empty")
        metrics = evaluate_stage2(self.model, loader, self.device)
        (self.output_dir / f"evaluation_{split}.json").write_text(
            json.dumps(metrics, indent=2) + "\n"
        )
        return metrics

    def load_checkpoint(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scaler.load_state_dict(checkpoint.get("scaler", {}))
        self.start_epoch = int(checkpoint["next_epoch"])
        self.global_step = int(checkpoint["global_step"])
