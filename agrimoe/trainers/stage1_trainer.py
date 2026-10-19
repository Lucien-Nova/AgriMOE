"""Stage 1 trainer with native AMP, DDP, accumulation, and resume support."""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as distributed
from torch import nn

from agrimoe.data import MODALITY_ORDER, MultimodalBatch


@dataclass(frozen=True)
class Stage1TrainerConfig:
    output_dir: str
    epochs: int = 1
    accumulation_steps: int = 1
    max_grad_norm: float | None = 1.0
    amp: bool = True
    amp_dtype: str = "float16"
    log_every: int = 10
    checkpoint_every: int = 1
    validation_seed: int = 20260727

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.accumulation_steps <= 0:
            raise ValueError("epochs and accumulation_steps must be positive")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive or None")
        if self.amp_dtype not in {"float16", "bfloat16"}:
            raise ValueError("amp_dtype must be float16 or bfloat16")
        if self.log_every <= 0 or self.checkpoint_every <= 0:
            raise ValueError("logging and checkpoint intervals must be positive")


class Stage1Trainer:
    """Train models returning losses and Stage 1 batch statistics."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: Stage1TrainerConfig,
        device: torch.device,
        *,
        scheduler: Any = None,
        logger: logging.Logger | None = None,
        run_config: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device
        self.logger = logger or logging.getLogger("agrimoe.stage1")
        self.rank = distributed.get_rank() if distributed.is_initialized() else 0
        self.world_size = distributed.get_world_size() if distributed.is_initialized() else 1
        self.is_main_process = self.rank == 0
        self.output_dir = Path(config.output_dir)
        self.global_step = 0
        self.start_epoch = 0
        self.best_validation_loss = float("inf")
        amp_enabled = config.amp and device.type == "cuda"
        self.amp_dtype = torch.float16 if config.amp_dtype == "float16" else torch.bfloat16
        self.scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        if self.is_main_process:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._write_run_metadata(run_config or {})

    def fit(
        self,
        loader: Any,
        *,
        validation_loader: Any | None = None,
        resume: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        if resume is not None:
            self.load_checkpoint(resume)
        history = []
        for epoch in range(self.start_epoch, self.config.epochs):
            sampler = getattr(loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            metrics = self.train_epoch(loader, epoch)
            if validation_loader is not None:
                validation_metrics = self.evaluate_epoch(validation_loader, epoch)
                metrics["validation"] = validation_metrics
            history.append(metrics)
            if self.is_main_process:
                with (self.output_dir / "history.jsonl").open("a") as handle:
                    handle.write(json.dumps(metrics, sort_keys=True) + "\n")
                if validation_loader is not None:
                    validation_loss = float(metrics["validation"]["losses"]["total"])
                    if validation_loss < self.best_validation_loss:
                        self.best_validation_loss = validation_loss
                        self.save_checkpoint(self.output_dir / "checkpoint_best.pt", epoch + 1)
                if (epoch + 1) % self.config.checkpoint_every == 0:
                    self.save_checkpoint(self.output_dir / "checkpoint_last.pt", epoch + 1)
        return history

    def train_epoch(self, loader: Any, epoch: int) -> dict[str, Any]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss_sums: dict[str, float] = {}
        modality_counts = torch.zeros(len(MODALITY_ORDER), device=self.device)
        sample_count = torch.zeros((), device=self.device)
        valid_pair_count = torch.zeros((), device=self.device)
        batch_count = len(loader)
        if batch_count == 0:
            raise ValueError("Stage 1 loader is empty")

        for batch_index, batch in enumerate(loader):
            if not isinstance(batch, MultimodalBatch):
                raise TypeError("Stage1Trainer expects MultimodalBatch instances")
            batch = batch.to(self.device, non_blocking=self.device.type == "cuda")
            group_start = (
                batch_index // self.config.accumulation_steps
            ) * self.config.accumulation_steps
            group_size = min(self.config.accumulation_steps, batch_count - group_start)
            update_now = (batch_index + 1) % self.config.accumulation_steps == 0 or (
                batch_index + 1 == batch_count
            )
            sync_context = nullcontext()
            if hasattr(self.model, "no_sync") and not update_now:
                sync_context = self.model.no_sync()
            with sync_context:
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.scaler.is_enabled(),
                ):
                    output = self.model(batch)
                    losses = self._validate_output(output)
                    scaled_loss = losses["total"] / group_size
                self.scaler.scale(scaled_loss).backward()

            for name, loss in losses.items():
                loss_sums[name] = loss_sums.get(name, 0.0) + float(loss.detach().float().item())
            modality_counts += output["modality_counts"].to(self.device, dtype=torch.float32)
            sample_count += len(batch.sample_ids)
            valid_pair_count += float(output["valid_pair_count"])

            if update_now:
                if self.config.max_grad_norm is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.max_grad_norm
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None:
                    self.scheduler.step()
                self.global_step += 1
            if self.is_main_process and (batch_index + 1) % self.config.log_every == 0:
                self.logger.info(
                    "epoch=%d batch=%d/%d total_loss=%.6f",
                    epoch,
                    batch_index + 1,
                    batch_count,
                    float(losses["total"].detach().float().item()),
                )

        statistics = torch.cat((modality_counts, sample_count[None], valid_pair_count[None]))
        if distributed.is_initialized():
            distributed.all_reduce(statistics, op=distributed.ReduceOp.SUM)
        reduced_loss_sums = self._reduce_loss_sums(loss_sums)
        denominator = batch_count * self.world_size
        ratios = statistics[: len(MODALITY_ORDER)] / statistics[-2].clamp_min(1.0)
        return {
            "epoch": epoch,
            "global_step": self.global_step,
            "losses": {name: value / denominator for name, value in reduced_loss_sums.items()},
            "learning_rates": {
                str(group.get("name", f"group_{index}")): float(group["lr"])
                for index, group in enumerate(self.optimizer.param_groups)
            },
            "modality_ratios": {
                modality: float(ratios[index].item())
                for index, modality in enumerate(MODALITY_ORDER)
            },
            "valid_pair_count": int(statistics[-1].item()),
        }

    @torch.no_grad()
    def evaluate_epoch(self, loader: Any, epoch: int) -> dict[str, Any]:
        """Evaluate with a fixed mask RNG so epochs remain directly comparable."""

        self.model.eval()
        loss_sums: dict[str, float] = {}
        modality_counts = torch.zeros(len(MODALITY_ORDER), device=self.device)
        sample_count = torch.zeros((), device=self.device)
        valid_pair_count = torch.zeros((), device=self.device)
        batch_count = len(loader)
        if batch_count == 0:
            raise ValueError("Stage 1 validation loader is empty")

        cuda_devices = [self.device.index] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(self.config.validation_seed + self.rank)
            if self.device.type == "cuda":
                torch.cuda.manual_seed(self.config.validation_seed + self.rank)
            for batch in loader:
                if not isinstance(batch, MultimodalBatch):
                    raise TypeError("Stage1Trainer expects MultimodalBatch instances")
                batch = batch.to(self.device, non_blocking=self.device.type == "cuda")
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.scaler.is_enabled(),
                ):
                    output = self.model(batch)
                    losses = self._validate_output(output)
                for name, loss in losses.items():
                    loss_sums[name] = loss_sums.get(name, 0.0) + float(
                        loss.detach().float().item()
                    )
                modality_counts += output["modality_counts"].to(
                    self.device, dtype=torch.float32
                )
                sample_count += len(batch.sample_ids)
                valid_pair_count += float(output["valid_pair_count"])

        statistics = torch.cat((modality_counts, sample_count[None], valid_pair_count[None]))
        if distributed.is_initialized():
            distributed.all_reduce(statistics, op=distributed.ReduceOp.SUM)
        reduced_loss_sums = self._reduce_loss_sums(loss_sums)
        denominator = batch_count * self.world_size
        ratios = statistics[: len(MODALITY_ORDER)] / statistics[-2].clamp_min(1.0)
        return {
            "epoch": epoch,
            "global_step": self.global_step,
            "losses": {name: value / denominator for name, value in reduced_loss_sums.items()},
            "modality_ratios": {
                modality: float(ratios[index].item())
                for index, modality in enumerate(MODALITY_ORDER)
            },
            "valid_pair_count": int(statistics[-1].item()),
        }

    @staticmethod
    def _validate_output(output: Any) -> dict[str, torch.Tensor]:
        if not isinstance(output, dict) or "losses" not in output:
            raise TypeError("model output must be a dict containing losses")
        losses = output["losses"]
        if not isinstance(losses, dict) or "total" not in losses:
            raise TypeError("model losses must be a dict containing total")
        if any(not isinstance(loss, torch.Tensor) or loss.ndim != 0 for loss in losses.values()):
            raise TypeError("every loss must be a scalar tensor")
        if "modality_counts" not in output or "valid_pair_count" not in output:
            raise KeyError("model output must include modality_counts and valid_pair_count")
        if output["modality_counts"].shape != (len(MODALITY_ORDER),):
            raise ValueError("modality_counts must have shape [3]")
        return losses

    def _reduce_loss_sums(self, sums: dict[str, float]) -> dict[str, float]:
        names = sorted(sums)
        values = torch.tensor([sums[name] for name in names], device=self.device)
        if distributed.is_initialized():
            distributed.all_reduce(values, op=distributed.ReduceOp.SUM)
        return {name: float(values[index].item()) for index, name in enumerate(names)}

    def save_checkpoint(self, path: str | Path, next_epoch: int) -> None:
        if not self.is_main_process:
            return
        model = self.model.module if hasattr(self.model, "module") else self.model
        state = {
            "model": model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "next_epoch": next_epoch,
            "global_step": self.global_step,
            "best_validation_loss": self.best_validation_loss,
            "trainer_config": asdict(self.config),
        }
        torch.save(state, path)

    def load_checkpoint(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        model = self.model.module if hasattr(self.model, "module") else self.model
        model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scaler.load_state_dict(checkpoint.get("scaler", {}))
        if self.scheduler is not None and checkpoint.get("scheduler") is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.start_epoch = int(checkpoint["next_epoch"])
        self.global_step = int(checkpoint["global_step"])
        self.best_validation_loss = float(checkpoint.get("best_validation_loss", float("inf")))

    def _write_run_metadata(self, run_config: dict[str, Any]) -> None:
        metadata = {
            "trainer": asdict(self.config),
            "run": run_config,
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "world_size": self.world_size,
            },
            "git_commit": self._git_commit(),
        }
        (self.output_dir / "run_config.json").write_text(
            json.dumps(metadata, indent=2, default=str)
        )

    @staticmethod
    def _git_commit() -> str | None:
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
                cwd=os.getcwd(),
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
