"""Development-only trainer for frozen Track A encoders and the shared reconstruction decoder."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from agrimoe.data.track_a import (
    TrackAReconstructionBatch,
    deterministic_reconstruction_mask,
)
from agrimoe.models.pretraining import TrackACommonDecoderProbe


@dataclass(frozen=True)
class TrackACommonDecoderTrainerConfig:
    """All values that affect optimization or checkpoint selection."""

    output_dir: str
    epochs: int
    train_mask_seed: int
    development_mask_seed: int
    learning_rate: float = 3e-4
    weight_decay: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.95
    warmup_fraction: float = 0.05
    minimum_learning_rate: float = 1e-6
    max_grad_norm: float = 1.0
    spatial_mask_ratio: float = 0.5
    amp_dtype: str = "bfloat16"
    log_every: int = 100

    def __post_init__(self) -> None:
        if self.epochs <= 0 or min(self.learning_rate, self.max_grad_norm) <= 0:
            raise ValueError("epochs, learning rate, and gradient norm must be positive")
        if self.weight_decay < 0 or not 0 <= self.warmup_fraction < 1:
            raise ValueError("weight decay or warmup fraction is invalid")
        if not 0.0 < self.spatial_mask_ratio < 1.0:
            raise ValueError("spatial mask ratio must be in (0, 1)")
        if not 0 < self.minimum_learning_rate <= self.learning_rate:
            raise ValueError("minimum learning rate must be in (0, learning_rate]")
        if self.amp_dtype not in {"float16", "bfloat16"} or self.log_every <= 0:
            raise ValueError("AMP dtype or logging interval is invalid")


def build_common_decoder_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_fraction: float,
    minimum_learning_rate: float,
    base_learning_rate: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Use the preregistered warmup and cosine schedule over optimizer steps."""

    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    warmup_steps = round(total_steps * warmup_fraction)
    floor = minimum_learning_rate / base_learning_rate

    def multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1 / warmup_steps)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return floor + (1.0 - floor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


class TrackACommonDecoderTrainer:
    """Optimize only the shared decoder while keeping every external encoder in eval mode."""

    def __init__(
        self,
        model: TrackACommonDecoderProbe,
        config: TrackACommonDecoderTrainerConfig,
        device: torch.device,
        *,
        modality: str,
        total_train_batches: int,
        run_config: dict[str, Any],
        resume_checkpoint: str | Path | None = None,
    ) -> None:
        if modality not in model.encoder.supported_modalities:
            raise ValueError(f"{model.encoder.model_id} does not support {modality}")
        if total_train_batches <= 0:
            raise ValueError("training loader must contain at least one batch")
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.modality = modality
        self.output_dir = Path(config.output_dir).expanduser().resolve()
        requested_run_config = {"trainer": asdict(config), **run_config}
        if resume_checkpoint is None:
            if self.output_dir.exists():
                raise FileExistsError(f"training output already exists: {self.output_dir}")
            self.output_dir.mkdir(parents=True)
            (self.output_dir / "run_config.json").write_text(
                json.dumps(requested_run_config, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        else:
            if not self.output_dir.is_dir():
                raise FileNotFoundError(f"resume output directory is missing: {self.output_dir}")
            saved_run_config = json.loads((self.output_dir / "run_config.json").read_text())
            if saved_run_config != requested_run_config:
                raise RuntimeError("resume run configuration differs from the original run")
        self.optimizer = torch.optim.AdamW(
            self.model.trainable_parameters(),
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay,
        )
        self.scheduler = build_common_decoder_scheduler(
            self.optimizer,
            total_steps=total_train_batches * config.epochs,
            warmup_fraction=config.warmup_fraction,
            minimum_learning_rate=config.minimum_learning_rate,
            base_learning_rate=config.learning_rate,
        )
        amp_enabled = device.type == "cuda" and config.amp_dtype == "float16"
        self.scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        self.amp_dtype = torch.float16 if config.amp_dtype == "float16" else torch.bfloat16
        self.global_step = 0
        self.best_development_mse = float("inf")
        self.best_epoch: int | None = None
        self.start_epoch = 0
        if resume_checkpoint is not None:
            self.load_checkpoint(Path(resume_checkpoint).expanduser().resolve())

    @staticmethod
    def _masked_error_sums(output: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        squared_error = (output["prediction"] - output["target"]).square()
        mask = output["mask"]
        error_sum = squared_error.masked_select(mask).float().sum()
        value_count = mask.sum().to(dtype=torch.float32)
        if value_count <= 0 or not torch.isfinite(error_sum):
            raise RuntimeError("common decoder produced an invalid masked error")
        return error_sum, value_count

    def _forward_batch(
        self,
        batch: TrackAReconstructionBatch,
        *,
        split: str,
        mask_seed: int,
    ) -> dict[str, torch.Tensor]:
        batch = batch.to(self.device, non_blocking=self.device.type == "cuda")
        mask = deterministic_reconstruction_mask(
            batch.sample_ids,
            split=split,
            mask_seed=mask_seed,
            grid_size=self.model.common_grid_size,
            patch_size=self.model.image_size // self.model.common_grid_size[0],
            mask_ratio=self.config.spatial_mask_ratio,
        ).to(self.device, non_blocking=self.device.type == "cuda")
        return self.model(
            batch.images,
            mask,
            modality=self.modality,
            wavelengths=batch.wavelengths,
        )

    def fit(self, train_loader: Any, development_loader: Any) -> list[dict[str, Any]]:
        if self.start_epoch >= self.config.epochs:
            raise RuntimeError("resume checkpoint has already completed all requested epochs")
        history = []
        for epoch in range(self.start_epoch, self.config.epochs):
            sampler = getattr(train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            train_metrics = self.train_epoch(train_loader, epoch)
            development_metrics = self.evaluate_epoch(development_loader, epoch)
            record = {
                "epoch": epoch,
                "global_step": self.global_step,
                "train": train_metrics,
                "development": development_metrics,
            }
            history.append(record)
            with (self.output_dir / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            development_mse = float(development_metrics["masked_mse"])
            if development_mse < self.best_development_mse:
                self.best_development_mse = development_mse
                self.best_epoch = epoch
                self.save_checkpoint(self.output_dir / "checkpoint_best.pt", epoch)
            self.save_checkpoint(self.output_dir / "checkpoint_last.pt", epoch)
        return history

    def train_epoch(self, loader: Any, epoch: int) -> dict[str, float | int]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_error = 0.0
        total_values = 0.0
        total_samples = 0
        for batch_index, batch in enumerate(loader):
            if not isinstance(batch, TrackAReconstructionBatch):
                raise TypeError("common decoder trainer expects TrackAReconstructionBatch")
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.device.type == "cuda",
            ):
                output = self._forward_batch(
                    batch,
                    split="train",
                    mask_seed=self.config.train_mask_seed,
                )
                error_sum, value_count = self._masked_error_sums(output)
                loss = error_sum / value_count
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.trainable_parameters(), self.config.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()
            self.global_step += 1
            total_error += float(error_sum.detach().item())
            total_values += float(value_count.detach().item())
            total_samples += len(batch.sample_ids)
            if (batch_index + 1) % self.config.log_every == 0:
                print(
                    f"epoch={epoch} batch={batch_index + 1}/{len(loader)} "
                    f"masked_mse={float(loss.detach()):.8f}",
                    flush=True,
                )
        return {
            "masked_mse": total_error / total_values,
            "sample_count": total_samples,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }

    @torch.inference_mode()
    def evaluate_epoch(self, loader: Any, epoch: int) -> dict[str, float | int]:
        del epoch
        self.model.eval()
        total_error = 0.0
        total_values = 0.0
        total_samples = 0
        for batch in loader:
            if not isinstance(batch, TrackAReconstructionBatch):
                raise TypeError("common decoder trainer expects TrackAReconstructionBatch")
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.device.type == "cuda",
            ):
                output = self._forward_batch(
                    batch,
                    split="development",
                    mask_seed=self.config.development_mask_seed,
                )
            error_sum, value_count = self._masked_error_sums(output)
            total_error += float(error_sum.item())
            total_values += float(value_count.item())
            total_samples += len(batch.sample_ids)
        if total_samples == 0:
            raise ValueError("Development loader is empty")
        return {
            "masked_mse": total_error / total_values,
            "sample_count": total_samples,
        }

    def save_checkpoint(self, path: Path, epoch: int) -> None:
        state = {
            "decoder": self.model.decoder.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": epoch,
            "next_epoch": epoch + 1,
            "global_step": self.global_step,
            "best_development_mse": self.best_development_mse,
            "best_epoch": self.best_epoch,
            "encoder_model_id": self.model.encoder.model_id,
            "modality": self.modality,
        }
        temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
        torch.save(state, temporary)
        os.replace(temporary, path)

    def load_checkpoint(self, path: Path) -> None:
        """Resume only from an epoch-boundary checkpoint produced by this exact run."""

        if not path.is_file() or path.parent != self.output_dir:
            raise FileNotFoundError("resume checkpoint must exist inside the registered output dir")
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state.get("encoder_model_id") != self.model.encoder.model_id:
            raise RuntimeError("resume checkpoint encoder differs from the current adapter")
        if state.get("modality") != self.modality:
            raise RuntimeError("resume checkpoint modality differs from the current run")
        self.model.decoder.load_state_dict(state["decoder"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.start_epoch = int(state["next_epoch"])
        self.global_step = int(state["global_step"])
        self.best_development_mse = float(state["best_development_mse"])
        best_epoch = state.get("best_epoch")
        self.best_epoch = None if best_epoch is None else int(best_epoch)
