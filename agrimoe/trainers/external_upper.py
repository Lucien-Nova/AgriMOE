"""Resumable continuation training for compute-bounded external-model upper bounds."""

from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data.track_b import TrackBSample, balanced_interleave
from agrimoe.trainers.track_b_llava import (
    LlavaTrackBCollator,
    _parameter_groups as llava_parameter_groups,
    _set_phase as set_llava_phase,
)
from agrimoe.trainers.track_b_runner import (
    QwenTrackBCollator,
    TrackBDataset,
    _qwen_unified_parameter_groups as qwen_parameter_groups,
    _set_qwen_unified_phase as set_qwen_phase,
    seed_everything,
)


def continuation_learning_rate(
    next_update: int,
    *,
    parent_updates: int,
    total_updates: int,
    initial_learning_rate: float,
) -> float:
    """Cosine-decay one frozen continuation phase from its parent learning rate."""

    if not 0 < parent_updates < next_update <= total_updates:
        raise ValueError("continuation update is outside the registered range")
    progress = (next_update - parent_updates) / (total_updates - parent_updates)
    return float(initial_learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def _move_batch(batch: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for name, value in batch.items():
        if torch.is_tensor(value):
            dtype = torch.bfloat16 if name == "images" else None
            result[name] = value.to("cuda", dtype=dtype, non_blocking=True)
        else:
            result[name] = value
    return result


def _write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(path)


def _save_checkpoint(
    model: Any,
    optimizer: torch.optim.Optimizer,
    *,
    checkpoint_dir: Path,
    state_path: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    if checkpoint_dir.exists():
        raise FileExistsError(f"refusing to overwrite upper-bound checkpoint: {checkpoint_dir}")
    temporary_dir = checkpoint_dir.with_name(checkpoint_dir.name + ".tmp")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    model.save_pretrained(temporary_dir, safe_serialization=True)
    torch.save(optimizer.state_dict(), temporary_dir / "optimizer_state.pt")
    torch.save(_capture_rng_state(), temporary_dir / "rng_state.pt")
    temporary_dir.replace(checkpoint_dir)
    saved = {**state, "last_checkpoint": str(checkpoint_dir)}
    _write_state(state_path, saved)
    return saved


def _bootstrap_state(
    *,
    output_dir: Path,
    parent_state_path: Path,
    parent_adapter: Path,
    parent_epochs: int,
    parent_updates: int,
    total_updates: int,
    sequence_audit: dict[str, dict[str, int | float]],
    recipe_id: str,
) -> dict[str, Any]:
    state_path = output_dir / "trainer_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text())
        if state.get("recipe_id") != recipe_id:
            raise ValueError("upper-bound recipe changed across resume")
        if int(state.get("total_updates", -1)) != total_updates:
            raise ValueError("upper-bound total update budget changed across resume")
        if state.get("sequence_audit") != sequence_audit:
            raise ValueError("upper-bound sequence audit changed across resume")
        return state
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to bootstrap non-empty output: {output_dir}")
    parent = json.loads(parent_state_path.read_text())
    if int(parent.get("current_epoch", -1)) != parent_epochs:
        raise ValueError("upper-bound parent epoch does not match the registered recipe")
    if int(parent.get("optimizer_updates", -1)) != parent_updates:
        raise ValueError("upper-bound parent update count does not match the recipe")
    if Path(parent.get("last_checkpoint", "")).resolve() != parent_adapter.resolve():
        raise ValueError("upper-bound parent adapter differs from parent trainer state")
    if parent.get("sequence_audit") != sequence_audit:
        raise ValueError("upper-bound parent sequence audit drifted")
    state = {
        "schema_version": 1,
        "recipe_id": recipe_id,
        "experiment_role": "compute_bounded_upper_bound",
        "seed": int(parent["seed"]),
        "history": list(parent.get("history", [])),
        "current_epoch": parent_epochs,
        "micro_step": 0,
        "epoch_loss_sum": 0.0,
        "epoch_loss_count": 0,
        "optimizer_updates": parent_updates,
        "total_updates": total_updates,
        "sequence_audit": sequence_audit,
        "parent_trainer_state": str(parent_state_path),
        "parent_adapter": str(parent_adapter),
        "last_checkpoint": str(parent_adapter),
        "sealed_test_forward_count": 0,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_state(state_path, state)
    return state


def _train_continuation(
    model: Any,
    samples_by_dataset: dict[str, list[TrackBSample]],
    *,
    collator: Any,
    output_dir: Path,
    parent_state_path: Path,
    parent_adapter: Path,
    recipe_id: str,
    seed: int,
    total_epochs: int,
    parent_epochs: int,
    batch_size: int,
    accumulation_steps: int,
    updates_per_epoch: int,
    checkpoint_interval_updates: int,
    learning_rate: float,
    weight_decay: float,
    max_grad_norm: float,
    sequence_audit: dict[str, dict[str, int | float]],
    group_builder: Callable[[Any], dict[str, list[torch.nn.Parameter]]],
    phase_setter: Callable[..., None],
) -> dict[str, Any]:
    """Continue an immutable four-epoch adapter through a four-epoch upper-bound phase."""

    if total_epochs <= parent_epochs:
        raise ValueError("upper-bound continuation needs at least one new epoch")
    parent_updates = parent_epochs * updates_per_epoch
    total_updates = total_epochs * updates_per_epoch
    seed_everything(seed)
    model = model.to("cuda", dtype=torch.bfloat16)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    groups = group_builder(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": groups["bridge"], "lr": learning_rate, "group_name": "bridge"},
            {"params": groups["lora"], "lr": learning_rate, "group_name": "lora"},
        ],
        weight_decay=weight_decay,
    )
    state = _bootstrap_state(
        output_dir=output_dir,
        parent_state_path=parent_state_path,
        parent_adapter=parent_adapter,
        parent_epochs=parent_epochs,
        parent_updates=parent_updates,
        total_updates=total_updates,
        sequence_audit=sequence_audit,
        recipe_id=recipe_id,
    )
    resume_adapter = Path(state["last_checkpoint"])
    optimizer_path = resume_adapter / "optimizer_state.pt"
    rng_path = resume_adapter / "rng_state.pt"
    if not optimizer_path.is_file() or not rng_path.is_file():
        raise FileNotFoundError("upper-bound resume checkpoint is incomplete")
    optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
    resume_rng = torch.load(rng_path, map_location="cpu", weights_only=False)
    history = list(state["history"])
    update = int(state["optimizer_updates"])
    start_epoch = int(state["current_epoch"])
    resume_micro_step = int(state.get("micro_step", 0))
    epoch_loss_sum = float(state.get("epoch_loss_sum", 0.0))
    epoch_loss_count = int(state.get("epoch_loss_count", 0))
    state_path = output_dir / "trainer_state.json"

    for epoch in range(start_epoch, total_epochs):
        phase_setter(model, groups, train_lora=True)
        model.train()
        samples = balanced_interleave(samples_by_dataset, seed=seed, epoch=epoch)
        loader = DataLoader(
            TrackBDataset(samples),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=2,
            pin_memory=True,
            generator=torch.Generator().manual_seed(seed + epoch * 10_003),
        )
        expected_updates = int(np.ceil(len(loader) / accumulation_steps))
        if expected_updates != updates_per_epoch:
            raise ValueError(
                f"upper-bound update budget drifted: {expected_updates} != {updates_per_epoch}"
            )
        optimizer.zero_grad(set_to_none=True)
        losses = []
        epoch_updates = update - epoch * updates_per_epoch
        if epoch != start_epoch:
            resume_micro_step = 0
            epoch_loss_sum = 0.0
            epoch_loss_count = 0
        rng_restored = False
        for micro_step, batch in enumerate(loader, start=1):
            if micro_step <= resume_micro_step:
                continue
            if not rng_restored:
                _restore_rng_state(resume_rng)
                rng_restored = True
            batch = _move_batch(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("upper-bound continuation produced non-finite loss")
            group_start = ((micro_step - 1) // accumulation_steps) * accumulation_steps
            group_size = min(accumulation_steps, len(loader) - group_start)
            (loss / group_size).backward()
            loss_value = float(loss.detach())
            losses.append(loss_value)
            epoch_loss_sum += loss_value
            epoch_loss_count += 1
            if micro_step % accumulation_steps != 0 and micro_step != len(loader):
                continue
            next_update = update + 1
            current_lr = continuation_learning_rate(
                next_update,
                parent_updates=parent_updates,
                total_updates=total_updates,
                initial_learning_rate=learning_rate,
            )
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError("upper-bound continuation produced non-finite gradients")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            update = next_update
            epoch_updates += 1
            if update % 10 == 0:
                print(
                    f"upper epoch={epoch + 1} update={update}/{total_updates} "
                    f"lr={current_lr:.8g} loss={np.mean(losses[-10 * accumulation_steps:]):.6f}",
                    flush=True,
                )
            if update % checkpoint_interval_updates == 0 and update < total_updates:
                state = _save_checkpoint(
                    model,
                    optimizer,
                    checkpoint_dir=output_dir / f"checkpoint_update_{update:04d}",
                    state_path=state_path,
                    state={
                        **state,
                        "history": history,
                        "current_epoch": epoch,
                        "micro_step": micro_step,
                        "epoch_loss_sum": epoch_loss_sum,
                        "epoch_loss_count": epoch_loss_count,
                        "optimizer_updates": update,
                    },
                )
        if epoch_updates != updates_per_epoch:
            raise RuntimeError("upper-bound epoch ended with the wrong update count")
        history.append(
            {
                "epoch": epoch + 1,
                "phase": "extended_bridge_lora_cosine",
                "sample_exposures": len(samples),
                "mean_loss": epoch_loss_sum / max(epoch_loss_count, 1),
                "optimizer_updates": update,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        state = _save_checkpoint(
            model,
            optimizer,
            checkpoint_dir=output_dir / f"checkpoint_epoch_{epoch + 1:02d}",
            state_path=state_path,
            state={
                **state,
                "history": history,
                "current_epoch": epoch + 1,
                "micro_step": 0,
                "epoch_loss_sum": 0.0,
                "epoch_loss_count": 0,
                "optimizer_updates": update,
            },
        )
        resume_rng = _capture_rng_state()
    if update != total_updates:
        raise RuntimeError("upper-bound continuation did not complete its budget")
    return state


def _smoke_continuation(
    model: Any,
    samples_by_dataset: dict[str, list[TrackBSample]],
    *,
    collator: Any,
    output_dir: Path,
    parent_adapter: Path,
    seed: int,
    batch_size: int,
    parent_updates: int,
    total_updates: int,
    learning_rate: float,
    weight_decay: float,
    max_grad_norm: float,
    group_builder: Callable[[Any], dict[str, list[torch.nn.Parameter]]],
    phase_setter: Callable[..., None],
) -> dict[str, Any]:
    """Exercise one continuation update without modifying any registered parent."""

    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite upper-bound smoke: {output_dir}")
    output_dir.mkdir(parents=True)
    seed_everything(seed)
    model = model.to("cuda", dtype=torch.bfloat16)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    groups = group_builder(model)
    phase_setter(model, groups, train_lora=True)
    optimizer = torch.optim.AdamW(
        [
            {"params": groups["bridge"], "lr": learning_rate},
            {"params": groups["lora"], "lr": learning_rate},
        ],
        weight_decay=weight_decay,
    )
    optimizer.load_state_dict(
        torch.load(parent_adapter / "optimizer_state.pt", map_location="cpu")
    )
    samples = balanced_interleave(samples_by_dataset, seed=seed, epoch=4)
    loader = DataLoader(
        TrackBDataset(samples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )
    batch = _move_batch(next(iter(loader)))
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**batch).loss
    if not torch.isfinite(loss):
        raise FloatingPointError("upper-bound smoke produced non-finite loss")
    loss.backward()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
    if not torch.isfinite(gradient_norm):
        raise FloatingPointError("upper-bound smoke produced non-finite gradients")
    next_lr = continuation_learning_rate(
        parent_updates + 1,
        parent_updates=parent_updates,
        total_updates=total_updates,
        initial_learning_rate=learning_rate,
    )
    for group in optimizer.param_groups:
        group["lr"] = next_lr
    optimizer.step()
    checkpoint = output_dir / "checkpoint_smoke"
    model.save_pretrained(checkpoint, safe_serialization=True)
    report = {
        "schema_version": 1,
        "scope": "external upper-bound continuation engineering smoke",
        "status": "PASS",
        "seed": seed,
        "sample_count": min(len(samples), batch_size),
        "loss": float(loss.detach()),
        "gradient_norm": float(gradient_norm),
        "learning_rate": next_lr,
        "trainable_parameters": int(sum(parameter.numel() for parameter in trainable)),
        "peak_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
        "parent_adapter": str(parent_adapter),
        "checkpoint": str(checkpoint),
        "sealed_test_forward_count": 0,
        "eligible_for_formal_result": False,
    }
    (output_dir / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def train_qwen_upper_continuation(
    model: Any,
    processor: Any,
    samples_by_dataset: dict[str, list[TrackBSample]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Continue Qwen with its native processor and frozen mode-aware prompts."""

    return _train_continuation(
        model,
        samples_by_dataset,
        collator=QwenTrackBCollator(
            processor,
            max_length=int(kwargs.pop("max_length")),
            max_answer_tokens=int(kwargs.pop("max_answer_tokens")),
        ),
        group_builder=qwen_parameter_groups,
        phase_setter=set_qwen_phase,
        **kwargs,
    )


def smoke_qwen_upper_continuation(
    model: Any,
    processor: Any,
    samples_by_dataset: dict[str, list[TrackBSample]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Smoke one Qwen U1 update with the frozen task-specific prompt builder."""

    return _smoke_continuation(
        model,
        samples_by_dataset,
        collator=QwenTrackBCollator(
            processor,
            max_length=int(kwargs.pop("max_length")),
            max_answer_tokens=int(kwargs.pop("max_answer_tokens")),
        ),
        group_builder=qwen_parameter_groups,
        phase_setter=set_qwen_phase,
        **kwargs,
    )


def train_llava_upper_continuation(
    components: Any,
    samples_by_dataset: dict[str, list[TrackBSample]],
    fitted_answers: dict[str, str],
    **kwargs: Any,
) -> dict[str, Any]:
    """Continue LLaVA with its native sequence builder and mode-aware prompts."""

    from agrimoe.trainers.track_b_llava import LlavaTrackBSequenceBuilder

    builder = LlavaTrackBSequenceBuilder(
        components,
        max_length=int(kwargs.pop("max_length")),
        max_answer_tokens=int(kwargs.pop("max_answer_tokens")),
    )
    return _train_continuation(
        components.model,
        samples_by_dataset,
        collator=LlavaTrackBCollator(builder, fitted_answers),
        group_builder=llava_parameter_groups,
        phase_setter=set_llava_phase,
        **kwargs,
    )


def smoke_llava_upper_continuation(
    components: Any,
    samples_by_dataset: dict[str, list[TrackBSample]],
    fitted_answers: dict[str, str],
    **kwargs: Any,
) -> dict[str, Any]:
    """Smoke one LLaVA U1 update with native visual tokens and shared prompts."""

    from agrimoe.trainers.track_b_llava import LlavaTrackBSequenceBuilder

    builder = LlavaTrackBSequenceBuilder(
        components,
        max_length=int(kwargs.pop("max_length")),
        max_answer_tokens=int(kwargs.pop("max_answer_tokens")),
    )
    return _smoke_continuation(
        components.model,
        samples_by_dataset,
        collator=LlavaTrackBCollator(builder, fitted_answers),
        group_builder=llava_parameter_groups,
        phase_setter=set_llava_phase,
        **kwargs,
    )


__all__ = [
    "continuation_learning_rate",
    "smoke_llava_upper_continuation",
    "smoke_qwen_upper_continuation",
    "train_llava_upper_continuation",
    "train_qwen_upper_continuation",
]
