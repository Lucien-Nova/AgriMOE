"""LLaVA-1.5 implementation of the frozen Track B adaptation contract."""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from agrimoe.data.track_b import TrackBSample, balanced_interleave
from agrimoe.evaluation.formal_vlm import build_formal_prompt
from agrimoe.models.formal_vlm.llava import (
    Llava15NativeComponents,
    build_llava_v1_prompt,
    load_llava15_native_components,
)
from agrimoe.trainers.track_b_runner import TrackBDataset, seed_everything


def llava_expanded_length(
    input_ids: torch.Tensor,
    *,
    image_token_index: int,
    vision_token_count: int,
) -> int:
    """Count the sequence after each native image placeholder expands to CLIP patches."""

    placeholders = int((input_ids == image_token_index).sum())
    if placeholders != 1:
        raise ValueError(f"Track B LLaVA sample requires one image token, got {placeholders}")
    return int(input_ids.numel()) - placeholders + placeholders * vision_token_count


def track_b_learning_rates(
    next_update: int,
    *,
    warmup_updates: int,
    first_epoch_updates: int,
    warmup_bridge_learning_rate: float,
    adaptation_learning_rate: float,
) -> tuple[float, float]:
    """Return the frozen piecewise bridge and LoRA rates for one update."""

    if min(next_update, warmup_updates, first_epoch_updates) <= 0:
        raise ValueError("Track B scheduler updates must be positive")
    if next_update <= warmup_updates:
        return (
            warmup_bridge_learning_rate * next_update / warmup_updates,
            0.0,
        )
    if next_update <= first_epoch_updates:
        return warmup_bridge_learning_rate, 0.0
    return adaptation_learning_rate, adaptation_learning_rate


def _sample_key(sample: TrackBSample) -> str:
    return f"{sample.dataset}:{sample.question_id}"


class LlavaTrackBSequenceBuilder:
    """Build prefix-safe native LLaVA sequences under the frozen expanded-token cap."""

    def __init__(
        self,
        components: Llava15NativeComponents,
        *,
        max_length: int,
        max_answer_tokens: int,
    ) -> None:
        if min(max_length, max_answer_tokens) <= 0:
            raise ValueError("LLaVA Track B sequence limits must be positive")
        self.tokenizer = components.tokenizer
        self.image_processor = components.image_processor
        self.conversation_template = components.conversation_template
        self.process_images = components.process_images
        self.tokenizer_image_token = components.tokenizer_image_token
        self.image_token_index = components.image_token_index
        self.model_config = components.model.config
        self.max_length = max_length
        self.max_answer_tokens = max_answer_tokens
        vision_tower = components.model.get_vision_tower()
        self.vision_token_count = int(vision_tower.num_patches)

    def _tokenize(self, text: str) -> torch.Tensor:
        return self.tokenizer_image_token(
            text,
            self.tokenizer,
            self.image_token_index,
            return_tensors="pt",
        )

    def _texts(self, sample: TrackBSample, answer: str | None) -> tuple[str, str]:
        formal = build_formal_prompt(sample.question, answer_mode=sample.answer_mode)
        prompt = build_llava_v1_prompt(
            formal,
            conversation_template=self.conversation_template,
            use_image_start_end=bool(
                getattr(self.model_config, "mm_use_im_start_end", False)
            ),
        )
        full = build_llava_v1_prompt(
            formal,
            conversation_template=self.conversation_template,
            use_image_start_end=bool(
                getattr(self.model_config, "mm_use_im_start_end", False)
            ),
            answer=answer,
        )
        return prompt, full

    def fit_answer(self, sample: TrackBSample) -> tuple[str, dict[str, int]]:
        """Truncate answer tokens only, preserving prompt and native image boundaries."""

        answer_ids = self.tokenizer(
            sample.answer, add_special_tokens=False
        )["input_ids"]
        initial_cap = min(len(answer_ids), self.max_answer_tokens)
        best_answer = self.tokenizer.decode(
            answer_ids[:initial_cap], skip_special_tokens=True
        ).strip()
        _, initial_full = self._texts(sample, best_answer)
        initial_expanded = llava_expanded_length(
            self._tokenize(initial_full),
            image_token_index=self.image_token_index,
            vision_token_count=self.vision_token_count,
        )
        best_length = initial_cap
        low, high = 1, initial_cap - 1
        if initial_expanded > self.max_length:
            best_answer = ""
            best_length = 0
        while initial_expanded > self.max_length and low <= high:
            middle = (low + high) // 2
            candidate = self.tokenizer.decode(
                answer_ids[:middle], skip_special_tokens=True
            ).strip()
            _, full = self._texts(sample, candidate)
            expanded = llava_expanded_length(
                self._tokenize(full),
                image_token_index=self.image_token_index,
                vision_token_count=self.vision_token_count,
            )
            if candidate and expanded <= self.max_length:
                best_answer = candidate
                best_length = middle
                low = middle + 1
            else:
                high = middle - 1
        if not best_answer:
            raise ValueError(f"LLaVA prompt leaves no answer supervision: {_sample_key(sample)}")
        prompt, full = self._texts(sample, best_answer)
        prompt_ids = self._tokenize(prompt)
        full_ids = self._tokenize(full)
        if not torch.equal(prompt_ids, full_ids[: prompt_ids.numel()]):
            raise ValueError(f"LLaVA answer is not a strict prompt suffix: {_sample_key(sample)}")
        expanded = llava_expanded_length(
            full_ids,
            image_token_index=self.image_token_index,
            vision_token_count=self.vision_token_count,
        )
        selected_answer_tokens = len(
            self.tokenizer(best_answer, add_special_tokens=False)["input_ids"]
        )
        return best_answer, {
            "original_answer_tokens": len(answer_ids),
            "selected_answer_prefix_tokens": best_length,
            "selected_answer_tokens": selected_answer_tokens,
            "supervised_suffix_tokens": int(full_ids.numel() - prompt_ids.numel()),
            "text_tokens_with_answer": int(full_ids.numel()),
            "expanded_tokens_with_answer": expanded,
        }

    def tensors(self, sample: TrackBSample, answer: str) -> tuple[torch.Tensor, torch.Tensor]:
        prompt, full = self._texts(sample, answer)
        prompt_ids = self._tokenize(prompt)
        input_ids = self._tokenize(full)
        if not torch.equal(prompt_ids, input_ids[: prompt_ids.numel()]):
            raise ValueError(f"LLaVA collator prefix drift: {_sample_key(sample)}")
        if llava_expanded_length(
            input_ids,
            image_token_index=self.image_token_index,
            vision_token_count=self.vision_token_count,
        ) > self.max_length:
            raise ValueError(f"LLaVA expanded sequence exceeds cap: {_sample_key(sample)}")
        labels = input_ids.clone()
        labels[: prompt_ids.numel()] = -100
        if not (labels != -100).any():
            raise ValueError(f"LLaVA sample has no answer labels: {_sample_key(sample)}")
        return input_ids, labels


def audit_llava_sequences(
    builder: LlavaTrackBSequenceBuilder,
    samples_by_dataset: dict[str, list[TrackBSample]],
) -> tuple[dict[str, dict[str, int | float]], dict[str, str]]:
    """Audit native answer exposure and cache deterministic fitted answers."""

    audit: dict[str, dict[str, int | float]] = {}
    fitted_answers = {}
    for dataset, samples in sorted(samples_by_dataset.items()):
        rows = []
        for sample in samples:
            answer, row = builder.fit_answer(sample)
            fitted_answers[_sample_key(sample)] = answer
            rows.append(row)
        answer_cap = builder.max_answer_tokens
        audit[dataset] = {
            "records": len(samples),
            "answers_over_answer_cap": sum(
                row["original_answer_tokens"] > answer_cap for row in rows
            ),
            "answers_reduced_by_total_cap": sum(
                row["selected_answer_tokens"]
                < min(row["original_answer_tokens"], answer_cap)
                for row in rows
            ),
            "maximum_original_answer_tokens": max(
                row["original_answer_tokens"] for row in rows
            ),
            "original_answer_token_exposures_per_epoch": sum(
                row["original_answer_tokens"] for row in rows
            ),
            "supervised_answer_token_exposures_per_epoch": sum(
                row["supervised_suffix_tokens"] for row in rows
            ),
            "selected_answer_text_token_exposures_per_epoch": sum(
                row["selected_answer_tokens"] for row in rows
            ),
            "maximum_expanded_tokens": max(
                row["expanded_tokens_with_answer"] for row in rows
            ),
        }
    return audit, fitted_answers


class LlavaTrackBCollator:
    """Create padded native LLaVA SFT batches with answer-only supervision."""

    def __init__(
        self,
        builder: LlavaTrackBSequenceBuilder,
        fitted_answers: dict[str, str],
    ) -> None:
        self.builder = builder
        self.fitted_answers = fitted_answers
        self.builder.tokenizer.padding_side = "right"

    def __call__(self, samples: list[TrackBSample]) -> dict[str, Any]:
        input_ids = []
        labels = []
        images = []
        image_sizes = []
        for sample in samples:
            answer = self.fitted_answers[_sample_key(sample)]
            sample_ids, sample_labels = self.builder.tensors(sample, answer)
            input_ids.append(sample_ids)
            labels.append(sample_labels)
            with Image.open(sample.image_path) as source_image:
                image = source_image.convert("RGB").copy()
            images.append(image)
            image_sizes.append(image.size)
        tokenizer = self.builder.tokenizer
        padded_ids = pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=int(tokenizer.pad_token_id),
        )
        padded_labels = pad_sequence(
            labels, batch_first=True, padding_value=-100
        )
        attention_mask = padded_ids.ne(int(tokenizer.pad_token_id)).long()
        image_tensor = self.builder.process_images(
            images,
            self.builder.image_processor,
            self.builder.model_config,
        )
        return {
            "input_ids": padded_ids,
            "attention_mask": attention_mask,
            "labels": padded_labels,
            "images": image_tensor,
            "image_sizes": image_sizes,
        }


def load_llava_unified_track_b_model(
    model_path: Path,
    *,
    source_root: Path,
    vision_tower_path: Path,
    lora_rank: int,
    lora_alpha: int,
    adapter_path: Path | None = None,
) -> Llava15NativeComponents:
    """Load LLaVA with a saved projector and language-only q/v LoRA parameters."""

    components = load_llava15_native_components(
        model_path,
        source_root=source_root,
        vision_tower_path=vision_tower_path,
    )
    model = components.model
    model.requires_grad_(False)
    if adapter_path is None:
        model = get_peft_model(
            model,
            LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"],
                exclude_modules=r".*vision_tower.*",
                modules_to_save=["mm_projector"],
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    else:
        model = PeftModel.from_pretrained(
            model,
            adapter_path,
            is_trainable=True,
            local_files_only=True,
        )
    model.config.tokenizer_model_max_length = 1024
    return replace(components, model=model)


def _parameter_groups(model: Any) -> dict[str, list[torch.nn.Parameter]]:
    groups: dict[str, list[torch.nn.Parameter]] = {"bridge": [], "lora": []}
    for name, parameter in model.named_parameters():
        if ".modules_to_save." in name and ".mm_projector." in name:
            groups["bridge"].append(parameter)
        elif ".lora_" in name:
            if ".vision_tower." in name:
                raise RuntimeError("LLaVA language LoRA leaked into the frozen vision tower")
            groups["lora"].append(parameter)
    if not groups["bridge"] or not groups["lora"]:
        raise RuntimeError("LLaVA Track B did not expose projector and language LoRA groups")
    return groups


def _set_phase(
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


def _save_checkpoint(
    model: Any,
    optimizer: torch.optim.Optimizer,
    *,
    checkpoint_dir: Path,
    state_path: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    if checkpoint_dir.exists():
        raise FileExistsError(f"refusing to overwrite LLaVA checkpoint: {checkpoint_dir}")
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


def _to_device(batch: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for name, value in batch.items():
        if torch.is_tensor(value):
            dtype = torch.bfloat16 if name == "images" else None
            result[name] = value.to("cuda", dtype=dtype, non_blocking=True)
        else:
            result[name] = value
    return result


def train_llava_unified_track_b(
    components: Llava15NativeComponents,
    samples_by_dataset: dict[str, list[TrackBSample]],
    fitted_answers: dict[str, str],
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
    """Execute the frozen one-epoch projector plus three-epoch LoRA budget."""

    seed_everything(seed)
    model = components.model.to("cuda", dtype=torch.bfloat16)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    groups = _parameter_groups(model)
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
        raise ValueError("LLaVA sequence audit drifted across resume")
    history = list(state.get("history", []))
    update = int(state.get("optimizer_updates", 0))
    start_epoch = int(state.get("current_epoch", len(history)))
    resume_micro_step = int(state.get("micro_step", 0))
    epoch_loss_sum = float(state.get("epoch_loss_sum", 0.0))
    epoch_loss_count = int(state.get("epoch_loss_count", 0))
    if state and resume_adapter is None:
        raise ValueError("resuming LLaVA Track B requires the registered adapter")
    if not state and resume_adapter is not None:
        raise ValueError("a LLaVA resume adapter was supplied without trainer state")
    resume_rng = None
    if state:
        expected_adapter = Path(state["last_checkpoint"]).resolve()
        if resume_adapter is None or resume_adapter.resolve() != expected_adapter:
            raise ValueError("LLaVA adapter does not match trainer state")
        optimizer_path = resume_adapter / "optimizer_state.pt"
        rng_path = resume_adapter / "rng_state.pt"
        if not optimizer_path.is_file() or not rng_path.is_file():
            raise FileNotFoundError("LLaVA resume state is incomplete")
        optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
        resume_rng = torch.load(rng_path, map_location="cpu", weights_only=False)
    if epochs != 4 or updates_per_epoch * epochs != total_updates:
        raise ValueError("LLaVA runner requires the frozen four-epoch update budget")
    if update < start_epoch * updates_per_epoch:
        raise ValueError("LLaVA resume update precedes its registered epoch")
    if checkpoint_interval_updates <= 0:
        raise ValueError("LLaVA checkpoint interval must be positive")
    if output_dir.exists() and not state and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite LLaVA output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    builder = LlavaTrackBSequenceBuilder(
        components, max_length=max_length, max_answer_tokens=max_answer_tokens
    )
    collator = LlavaTrackBCollator(builder, fitted_answers)
    for epoch in range(start_epoch, epochs):
        _set_phase(model, groups, train_lora=epoch > 0)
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
                f"LLaVA update budget drifted: {expected_updates} != {updates_per_epoch}"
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
            batch = _to_device(batch)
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
            bridge_lr, lora_lr = track_b_learning_rates(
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
                state = _save_checkpoint(
                    model,
                    optimizer,
                    checkpoint_dir=output_dir / f"checkpoint_update_{update:04d}",
                    state_path=state_path,
                    state=checkpoint_state,
                )
        if epoch_updates != updates_per_epoch:
            raise RuntimeError("LLaVA epoch ended with the wrong update count")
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
        state = _save_checkpoint(
            model,
            optimizer,
            checkpoint_dir=output_dir / f"checkpoint_epoch_{epoch + 1:02d}",
            state_path=state_path,
            state={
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
            },
        )
        resume_adapter = Path(state["last_checkpoint"])
        resume_rng = None
    if update != total_updates:
        raise RuntimeError("LLaVA training did not complete its frozen budget")
    return state


def smoke_llava_unified_track_b(
    components: Llava15NativeComponents,
    samples_by_dataset: dict[str, list[TrackBSample]],
    fitted_answers: dict[str, str],
    *,
    output_dir: Path,
    seed: int,
    batch_size: int,
    max_length: int,
    max_answer_tokens: int,
    weight_decay: float,
    max_grad_norm: float,
) -> dict[str, Any]:
    """Exercise projector-only and projector-plus-LoRA updates for engineering smoke."""

    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite LLaVA smoke output: {output_dir}")
    output_dir.mkdir(parents=True)
    seed_everything(seed)
    model = components.model.to("cuda", dtype=torch.bfloat16)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    groups = _parameter_groups(model)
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
        collate_fn=LlavaTrackBCollator(
            LlavaTrackBSequenceBuilder(
                components,
                max_length=max_length,
                max_answer_tokens=max_answer_tokens,
            ),
            fitted_answers,
        ),
        num_workers=2,
        pin_memory=True,
    )
    iterator = iter(loader)
    phases = []
    torch.cuda.reset_peak_memory_stats()
    for phase, train_lora in (("bridge_warmup", False), ("bridge_lora", True)):
        _set_phase(model, groups, train_lora=train_lora)
        model.train()
        batch = _to_device(next(iterator))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite LLaVA smoke loss in {phase}")
        loss.backward()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        gradient_parameters = sum(parameter.grad is not None for parameter in trainable)
        if gradient_parameters == 0:
            raise RuntimeError(f"LLaVA smoke produced no gradients in {phase}")
        gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"non-finite LLaVA smoke gradient in {phase}")
        optimizer.step()
        phases.append(
            {
                "phase": phase,
                "loss": float(loss.detach()),
                "trainable_parameters": int(
                    sum(parameter.numel() for parameter in trainable)
                ),
                "gradient_parameters": gradient_parameters,
                "gradient_norm": float(gradient_norm),
            }
        )
    checkpoint = output_dir / "checkpoint_smoke"
    model.save_pretrained(checkpoint, safe_serialization=True)
    report = {
        "schema_version": 1,
        "scope": "LLaVA unified Track B engineering smoke only",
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


__all__ = [
    "LlavaTrackBCollator",
    "LlavaTrackBSequenceBuilder",
    "audit_llava_sequences",
    "llava_expanded_length",
    "load_llava_unified_track_b_model",
    "smoke_llava_unified_track_b",
    "track_b_learning_rates",
    "train_llava_unified_track_b",
]
