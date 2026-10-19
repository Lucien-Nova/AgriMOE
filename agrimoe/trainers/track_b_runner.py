"""Qwen2.5-VL implementation of the frozen Track B adaptation contract."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from agrimoe.data.track_b import TrackBSample, balanced_interleave
from agrimoe.evaluation.formal_vlm import (
    bertscore_f1,
    build_formal_prompt,
    cider_d,
    corpus_bleu_4,
    corpus_meteor,
    score_prediction_rows,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class TrackBDataset(Dataset[TrackBSample]):
    def __init__(self, samples: list[TrackBSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> TrackBSample:
        return self.samples[index]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def qwen_messages(sample: TrackBSample, *, answer: str | None = None) -> list[dict[str, Any]]:
    """Use Qwen's native visual boundary tokens with the frozen semantic prompt."""

    formal = build_formal_prompt(sample.question, answer_mode=sample.answer_mode)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": formal.system},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(sample.image_path)},
                {"type": "text", "text": formal.user},
            ],
        },
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


class QwenTrackBCollator:
    """Build multimodal SFT batches and mask every token except the assistant answer."""

    def __init__(
        self,
        processor: Any,
        *,
        max_length: int = 1024,
        max_answer_tokens: int = 256,
    ) -> None:
        self.processor = processor
        self.max_length = max_length
        self.max_answer_tokens = max_answer_tokens
        self.processor.tokenizer.padding_side = "right"

    def truncate_answer(self, answer: str) -> str:
        """Bound only supervision text; never truncate visual boundary tokens."""

        token_ids = self.processor.tokenizer(
            answer, add_special_tokens=False
        )["input_ids"]
        if len(token_ids) <= self.max_answer_tokens:
            return answer
        return self.processor.tokenizer.decode(
            token_ids[: self.max_answer_tokens], skip_special_tokens=True
        ).strip()

    def __call__(self, samples: list[TrackBSample]) -> dict[str, torch.Tensor]:
        images = []
        for sample in samples:
            with Image.open(sample.image_path) as image:
                images.append(image.convert("RGB").copy())
        prompt_texts = [
            self.processor.apply_chat_template(
                qwen_messages(sample), tokenize=False, add_generation_prompt=True
            )
            for sample in samples
        ]
        full_texts = [
            self.processor.apply_chat_template(
                qwen_messages(sample, answer=self.truncate_answer(sample.answer)),
                tokenize=False,
                add_generation_prompt=False,
            )
            for sample in samples
        ]
        prompts = self.processor(
            text=prompt_texts,
            images=images,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        batch = self.processor(
            text=full_texts,
            images=images,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        if int(batch["attention_mask"].sum(dim=1).max()) > self.max_length:
            raise ValueError("Track B sequence exceeds the frozen post-answer cap")
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        for row, prompt_length in enumerate(prompts["attention_mask"].sum(dim=1).tolist()):
            labels[row, : int(prompt_length)] = -100
        if not (labels != -100).any():
            raise ValueError("Track B batch contains no trainable answer tokens")
        batch["labels"] = labels
        return dict(batch)


def load_qwen_model(
    model_path: Path,
    *,
    lora_rank: int,
    lora_alpha: int,
    adapter_path: Path | None = None,
    adapter_trainable: bool = False,
    min_pixels: int = 224 * 224,
    max_pixels: int = 448 * 448,
) -> tuple[Any, Any]:
    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.requires_grad_(False)
    if adapter_path is None:
        lora = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
    else:
        model = PeftModel.from_pretrained(
            model, adapter_path, is_trainable=adapter_trainable
        )
    return model, processor


def load_qwen_unified_track_b_model(
    model_path: Path,
    *,
    lora_rank: int,
    lora_alpha: int,
    adapter_path: Path | None = None,
    min_pixels: int = 224 * 224,
    max_pixels: int = 448 * 448,
) -> tuple[Any, Any]:
    """Load Qwen with a saved native merger and language-only q/v LoRA parameters."""

    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        use_fast=False,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.requires_grad_(False)
    if adapter_path is None:
        model = get_peft_model(
            model,
            LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"],
                modules_to_save=["merger"],
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    else:
        model = PeftModel.from_pretrained(
            model, adapter_path, is_trainable=True
        )
    return model, processor


def _qwen_unified_parameter_groups(model: Any) -> dict[str, list[torch.nn.Parameter]]:
    groups: dict[str, list[torch.nn.Parameter]] = {"bridge": [], "lora": []}
    for name, parameter in model.named_parameters():
        if ".modules_to_save." in name and ".merger." in name:
            groups["bridge"].append(parameter)
        elif ".lora_" in name:
            groups["lora"].append(parameter)
    if not groups["bridge"] or not groups["lora"]:
        raise RuntimeError("Qwen Track B did not expose both merger and language LoRA groups")
    return groups


def _set_qwen_unified_phase(
    model: Any,
    groups: dict[str, list[torch.nn.Parameter]],
    *,
    train_lora: bool,
) -> None:
    model.requires_grad_(False)
    for parameter in groups["bridge"]:
        parameter.requires_grad_(True)
    for parameter in groups["lora"]:
        parameter.requires_grad_(train_lora)


def audit_qwen_answer_tokens(
    processor: Any,
    samples_by_dataset: dict[str, list[TrackBSample]],
    *,
    maximum_answer_tokens: int,
) -> dict[str, dict[str, int | float]]:
    """Report native-tokenizer truncation and supervised answer-token exposure."""

    if maximum_answer_tokens <= 0:
        raise ValueError("maximum answer-token audit length must be positive")
    audit = {}
    for dataset, samples in sorted(samples_by_dataset.items()):
        lengths = [
            len(
                processor.tokenizer(
                    sample.answer, add_special_tokens=False
                )["input_ids"]
            )
            for sample in samples
        ]
        truncated = sum(length > maximum_answer_tokens for length in lengths)
        audit[dataset] = {
            "records": len(samples),
            "answers_over_cap": truncated,
            "fraction_over_cap": truncated / len(samples),
            "maximum_answer_tokens_observed": max(lengths),
            "original_answer_token_exposures_per_epoch": sum(lengths),
            "supervised_answer_token_exposures_per_epoch": sum(
                min(length, maximum_answer_tokens) for length in lengths
            ),
        }
    return audit


def qwen_unified_learning_rates(
    next_update: int,
    *,
    warmup_updates: int,
    first_epoch_updates: int,
    warmup_bridge_learning_rate: float,
    adaptation_learning_rate: float,
) -> tuple[float, float]:
    """Return bridge/LoRA rates for the next global optimizer update."""

    if min(next_update, warmup_updates, first_epoch_updates) <= 0:
        raise ValueError("Track B scheduler updates must be positive")
    if next_update <= warmup_updates:
        bridge = warmup_bridge_learning_rate * next_update / warmup_updates
        return bridge, 0.0
    if next_update <= first_epoch_updates:
        return warmup_bridge_learning_rate, 0.0
    return adaptation_learning_rate, adaptation_learning_rate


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


def _save_unified_qwen_checkpoint(
    model: Any,
    optimizer: torch.optim.Optimizer,
    *,
    checkpoint_dir: Path,
    state_path: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    if checkpoint_dir.exists():
        raise FileExistsError(f"refusing to overwrite Track B checkpoint: {checkpoint_dir}")
    temporary_dir = checkpoint_dir.with_name(checkpoint_dir.name + ".tmp")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    model.save_pretrained(temporary_dir, safe_serialization=True)
    torch.save(optimizer.state_dict(), temporary_dir / "optimizer_state.pt")
    torch.save(_capture_rng_state(), temporary_dir / "rng_state.pt")
    temporary_dir.replace(checkpoint_dir)
    state = {**state, "last_checkpoint": str(checkpoint_dir)}
    temporary = state_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(state_path)
    return state


def train_qwen_unified_track_b(
    model: Any,
    processor: Any,
    samples_by_dataset: dict[str, list[TrackBSample]],
    *,
    output_dir: Path,
    seed: int,
    epochs: int,
    batch_size: int,
    accumulation_steps: int,
    max_length: int,
    max_answer_tokens: int,
    updates_per_epoch: int,
    total_updates: int,
    warmup_updates: int,
    warmup_bridge_learning_rate: float,
    adaptation_learning_rate: float,
    weight_decay: float,
    max_grad_norm: float,
    checkpoint_interval_updates: int,
    sequence_audit: dict[str, dict[str, int | float]],
    resume_adapter: Path | None = None,
) -> dict[str, Any]:
    """Execute the frozen 1-epoch bridge plus 3-epoch bridge/LoRA Track B budget."""

    seed_everything(seed)
    model.to("cuda")
    model.config.use_cache = False
    groups = _qwen_unified_parameter_groups(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": groups["bridge"], "lr": 0.0, "group_name": "bridge"},
            {"params": groups["lora"], "lr": 0.0, "group_name": "lora"},
        ],
        weight_decay=weight_decay,
    )
    state_path = output_dir / "trainer_state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    if state and state.get("sequence_audit") != sequence_audit:
        raise ValueError("unified Track B sequence audit drifted across resume")
    history = list(state.get("history", []))
    update = int(state.get("optimizer_updates", 0))
    start_epoch = int(state.get("current_epoch", len(history)))
    resume_micro_step = int(state.get("micro_step", 0))
    epoch_loss_sum = float(state.get("epoch_loss_sum", 0.0))
    epoch_loss_count = int(state.get("epoch_loss_count", 0))
    if state and resume_adapter is None:
        raise ValueError("resuming unified Track B requires the last immutable adapter")
    if not state and resume_adapter is not None:
        raise ValueError("a resume adapter was supplied without unified trainer state")
    resume_rng = None
    if state:
        expected_adapter = Path(state["last_checkpoint"]).resolve()
        if resume_adapter.resolve() != expected_adapter:
            raise ValueError("unified Track B adapter does not match trainer state")
        optimizer_path = resume_adapter / "optimizer_state.pt"
        rng_path = resume_adapter / "rng_state.pt"
        if not optimizer_path.is_file() or not rng_path.is_file():
            raise FileNotFoundError("unified Track B resume state is incomplete")
        optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
        resume_rng = torch.load(rng_path, map_location="cpu", weights_only=False)
    if epochs != 4 or updates_per_epoch * epochs != total_updates:
        raise ValueError("unified Qwen runner requires the frozen 4-epoch update budget")
    if update < start_epoch * updates_per_epoch:
        raise ValueError("unified Track B resume update precedes its registered epoch")
    if checkpoint_interval_updates <= 0:
        raise ValueError("Track B checkpoint interval must be positive")
    if output_dir.exists() and not state and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite unified Track B output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    collator = QwenTrackBCollator(
        processor,
        max_length=max_length,
        max_answer_tokens=max_answer_tokens,
    )
    for epoch in range(start_epoch, epochs):
        train_lora = epoch > 0
        _set_qwen_unified_phase(model, groups, train_lora=train_lora)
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
                f"Track B update budget drifted: {expected_updates} != {updates_per_epoch}"
            )
        optimizer.zero_grad(set_to_none=True)
        losses = []
        epoch_updates = update - epoch * updates_per_epoch
        if epoch != start_epoch:
            resume_micro_step = 0
            epoch_loss_sum = 0.0
            epoch_loss_count = 0
        rng_restored = resume_rng is None
        for micro_step, batch in enumerate(loader, start=1):
            if micro_step <= resume_micro_step:
                continue
            if not rng_restored:
                _restore_rng_state(resume_rng)
                rng_restored = True
            batch = {
                name: value.to("cuda", non_blocking=True) for name, value in batch.items()
            }
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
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
            bridge_lr, lora_lr = qwen_unified_learning_rates(
                next_update,
                warmup_updates=warmup_updates,
                first_epoch_updates=updates_per_epoch,
                warmup_bridge_learning_rate=warmup_bridge_learning_rate,
                adaptation_learning_rate=adaptation_learning_rate,
            )
            optimizer.param_groups[0]["lr"] = bridge_lr
            optimizer.param_groups[1]["lr"] = lora_lr
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                max_grad_norm,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            update = next_update
            epoch_updates += 1
            if update % 10 == 0:
                print(
                    f"epoch={epoch + 1} update={update}/{total_updates} "
                    f"bridge_lr={bridge_lr:.8g} lora_lr={lora_lr:.8g} "
                    f"loss={np.mean(losses[-10 * accumulation_steps:]):.6f}",
                    flush=True,
                )
            if update % checkpoint_interval_updates == 0 and update < total_updates:
                checkpoint_dir = output_dir / f"checkpoint_update_{update:04d}"
                checkpoint_state = {
                    "schema_version": 1,
                    "seed": seed,
                    "history": history,
                    "current_epoch": epoch,
                    "micro_step": micro_step,
                    "epoch_loss_sum": epoch_loss_sum,
                    "epoch_loss_count": epoch_loss_count,
                    "optimizer_updates": update,
                    "total_updates": total_updates,
                    "sequence_audit": sequence_audit,
                    "sealed_test_forward_count": 0,
                }
                state = _save_unified_qwen_checkpoint(
                    model,
                    optimizer,
                    checkpoint_dir=checkpoint_dir,
                    state_path=state_path,
                    state=checkpoint_state,
                )
        if epoch_updates != updates_per_epoch:
            raise RuntimeError("unified Track B epoch ended with the wrong update count")
        history.append(
            {
                "epoch": epoch + 1,
                "phase": "bridge_warmup" if epoch == 0 else "bridge_lora_adaptation",
                "sample_exposures": len(samples),
                "mean_loss": epoch_loss_sum / max(epoch_loss_count, 1),
                "optimizer_updates": update,
                "bridge_learning_rate": float(optimizer.param_groups[0]["lr"]),
                "lora_learning_rate": float(optimizer.param_groups[1]["lr"]),
            }
        )
        state = {
            "schema_version": 1,
            "seed": seed,
            "history": history,
            "current_epoch": epoch + 1,
            "micro_step": 0,
            "epoch_loss_sum": 0.0,
            "epoch_loss_count": 0,
            "optimizer_updates": update,
            "total_updates": total_updates,
            "sequence_audit": sequence_audit,
            "sealed_test_forward_count": 0,
        }
        epoch_dir = output_dir / f"checkpoint_epoch_{epoch + 1:02d}"
        state = _save_unified_qwen_checkpoint(
            model,
            optimizer,
            checkpoint_dir=epoch_dir,
            state_path=state_path,
            state=state,
        )
        resume_adapter = epoch_dir
        resume_rng = None
    if update != total_updates:
        raise RuntimeError("unified Track B training did not complete its frozen budget")
    return state


def smoke_qwen_unified_track_b(
    model: Any,
    processor: Any,
    samples_by_dataset: dict[str, list[TrackBSample]],
    *,
    output_dir: Path,
    seed: int,
    batch_size: int,
    max_length: int,
    max_answer_tokens: int,
    weight_decay: float,
    max_grad_norm: float,
) -> dict[str, Any]:
    """Exercise bridge-only and bridge-plus-LoRA updates without claiming formal training."""

    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite Track B smoke output: {output_dir}")
    output_dir.mkdir(parents=True)
    seed_everything(seed)
    model.to("cuda")
    model.config.use_cache = False
    groups = _qwen_unified_parameter_groups(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": groups["bridge"], "lr": 2e-5},
            {"params": groups["lora"], "lr": 1e-5},
        ],
        weight_decay=weight_decay,
    )
    samples = balanced_interleave(samples_by_dataset, seed=seed, epoch=0)
    loader = DataLoader(
        TrackBDataset(samples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=QwenTrackBCollator(
            processor,
            max_length=max_length,
            max_answer_tokens=max_answer_tokens,
        ),
        num_workers=2,
        pin_memory=True,
    )
    iterator = iter(loader)
    phases = []
    torch.cuda.reset_peak_memory_stats()
    for phase, train_lora in (("bridge_warmup", False), ("bridge_lora", True)):
        _set_qwen_unified_phase(model, groups, train_lora=train_lora)
        model.train()
        batch = next(iterator)
        batch = {name: value.to("cuda", non_blocking=True) for name, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite Track B smoke loss in {phase}")
        loss.backward()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        gradient_parameters = sum(parameter.grad is not None for parameter in trainable)
        if gradient_parameters == 0:
            raise RuntimeError(f"Track B smoke produced no gradients in {phase}")
        gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"non-finite Track B smoke gradient in {phase}")
        optimizer.step()
        phases.append(
            {
                "phase": phase,
                "loss": float(loss.detach()),
                "trainable_parameters": int(sum(parameter.numel() for parameter in trainable)),
                "gradient_parameters": gradient_parameters,
                "gradient_norm": float(gradient_norm),
            }
        )
    checkpoint = output_dir / "checkpoint_smoke"
    model.save_pretrained(checkpoint, safe_serialization=True)
    report = {
        "schema_version": 1,
        "scope": "Qwen unified Track B engineering smoke only",
        "status": "TRAINING_PHASES_PASS",
        "seed": seed,
        "sample_count": min(len(samples), batch_size * 2),
        "phases": phases,
        "peak_memory_mib": torch.cuda.max_memory_allocated() / (1024**2),
        "checkpoint": str(checkpoint),
        "sealed_test_forward_count": 0,
        "eligible_for_formal_result": False,
    }
    (output_dir / "training_smoke_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def train_qwen_adapter(
    model: Any,
    processor: Any,
    samples: list[TrackBSample],
    *,
    output_dir: Path,
    seed: int,
    epochs: int,
    batch_size: int,
    accumulation_steps: int,
    learning_rate: float,
    max_length: int,
    max_answer_tokens: int,
    max_updates: int | None = None,
    resume_adapter: Path | None = None,
) -> dict[str, Any]:
    seed_everything(seed)
    model.to("cuda")
    model.train()
    model.config.use_cache = False
    loader = DataLoader(
        TrackBDataset(samples),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=QwenTrackBCollator(
            processor,
            max_length=max_length,
            max_answer_tokens=max_answer_tokens,
        ),
        num_workers=2,
        pin_memory=True,
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=0.01,
    )
    if output_dir.exists() and resume_adapter is None:
        raise FileExistsError(f"refusing to overwrite Track B output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "trainer_state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    optimizer_path = output_dir / "optimizer_state.pt"
    if resume_adapter is not None and optimizer_path.is_file():
        optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
    history = list(state.get("history", []))
    update = int(state.get("optimizer_updates", 0))
    start_epoch = len(history)
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, epochs):
        losses = []
        for micro_step, batch in enumerate(loader, start=1):
            batch = {name: value.to("cuda", non_blocking=True) for name, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            (loss / accumulation_steps).backward()
            losses.append(float(loss.detach()))
            if micro_step % accumulation_steps == 0 or micro_step == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    1.0,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update += 1
                if update % 10 == 0:
                    print(
                        f"epoch={epoch + 1} update={update} loss={np.mean(losses[-10:]):.6f}",
                        flush=True,
                    )
                if max_updates is not None and update >= max_updates:
                    break
        epoch_dir = output_dir / f"checkpoint_epoch_{epoch + 1:02d}"
        model.save_pretrained(epoch_dir, safe_serialization=True)
        torch.save(optimizer.state_dict(), optimizer_path)
        history.append({"epoch": epoch + 1, "mean_loss": float(np.mean(losses)), "updates": update})
        (output_dir / "trainer_state.json").write_text(
            json.dumps(
                {
                    "history": history,
                    "optimizer_updates": update,
                    "last_checkpoint": str(epoch_dir),
                },
                indent=2,
            )
            + "\n"
        )
        if max_updates is not None and update >= max_updates:
            break
    return {"history": history, "optimizer_updates": update}


@torch.inference_mode()
def evaluate_qwen_adapter(
    model: Any,
    processor: Any,
    samples: list[TrackBSample],
    *,
    output: Path,
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    model.to("cuda").eval()
    model.config.use_cache = True
    rows = []
    for index, sample in enumerate(samples, start=1):
        image = Image.open(sample.image_path).convert("RGB")
        text = processor.apply_chat_template(
            qwen_messages(sample), tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[text], images=[image], return_tensors="pt")
        inputs = {name: value.to("cuda") for name, value in inputs.items()}
        generated = model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            num_beams=1,
            max_new_tokens=max_new_tokens,
        )
        prediction = processor.batch_decode(
            generated[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0].strip()
        rows.append(
            {
                "sample_id": sample.question_id,
                "question_id": sample.question_id,
                "dataset": "CDDM",
                "task_category": sample.task,
                "question": sample.question,
                "reference": sample.answer,
                "image_path": str(sample.image_path),
                "prediction": prediction,
                "answer_mode": "generation",
            }
        )
        if index % 25 == 0:
            print(f"calibration={index}/{len(samples)}", flush=True)
    metrics = score_prediction_rows(rows)
    predictions = [row["prediction"] for row in rows]
    references = [row["reference"] for row in rows]
    bert_scores = bertscore_f1(
        predictions,
        references,
        model_path=str(
            PROJECT_ROOT
            / "../models/baselines/runtime_dependencies/google-bert--bert-base-uncased"
        ),
        device="cuda",
        batch_size=32,
    )
    metrics["generation"] = {
        "bleu_4": corpus_bleu_4(predictions, references),
        "meteor": corpus_meteor(
            predictions,
            references,
            nltk_data_root=str(
                PROJECT_ROOT / "../models/baselines/runtime_dependencies/nltk_data"
            ),
        ),
        "cider_d": cider_d(predictions, references)["score"],
        "bertscore_f1": float(np.mean(bert_scores)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"metrics": metrics, "predictions": rows}, indent=2, ensure_ascii=False)
        + "\n"
    )
    return metrics
