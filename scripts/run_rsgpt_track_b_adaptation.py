#!/usr/bin/env python3
"""Run the registered single-seed RSGPT Track B adaptation.

This runner deliberately keeps the RSGPT native model implementation intact.
It trains only the native Q-Former, ``llm_proj`` bridge, and a small manual
LoRA overlay on Vicuna ``q_proj``/``v_proj`` modules.  EVA ViT-G and the Vicuna
backbone remain frozen throughout.  Checkpoints contain adapter parameters and
optimizer/RNG state, not another copy of the 13B language model.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from rsgpt.common.config import Config
from rsgpt.common.registry import registry
from rsgpt.datasets.builders import *  # noqa: F403
from rsgpt.models import *  # noqa: F403
from rsgpt.processors import *  # noqa: F403
from rsgpt.runners import *  # noqa: F403
from rsgpt.tasks import *  # noqa: F403


ROOT = Path(__file__).resolve().parents[1]
FORMAT_MAX_NEW_TOKENS = {
    "short": 32,
    "generation": 96,
    "choice": 4,
    "multi_choice": 16,
    "numeric": 16,
    "numeric_range": 16,
    "bbox": 32,
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (ROOT / candidate).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "train", "calibration"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def capture_rng() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


class LoRALinear(nn.Module):
    """A frozen linear layer with a trainable low-rank residual."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: int,
        dropout: float,
        parameter_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        self.lora_a = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device, dtype=parameter_dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device, dtype=parameter_dtype)
        )
        nn.init.normal_(self.lora_a, mean=0.0, std=0.02)
        self.scale = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        base_output = self.base(hidden_states)
        residual = self.dropout(hidden_states).to(self.lora_a.dtype)
        residual = residual @ self.lora_a.t()
        residual = residual @ self.lora_b.t()
        return base_output + residual.to(base_output.dtype) * self.scale


def replace_child(parent: nn.Module, name: str, module: nn.Module) -> None:
    if name.isdigit():
        parent[int(name)] = module  # type: ignore[index]
    else:
        setattr(parent, name, module)


def install_lora(
    model: nn.Module,
    *,
    rank: int,
    alpha: int,
    dropout: float,
    parameter_dtype: torch.dtype,
) -> list[str]:
    """Wrap every native Vicuna q_proj/v_proj linear exactly once."""

    replaced: list[str] = []
    candidates = list(model.llm_model.named_modules())
    for full_name, module in candidates:
        if not full_name or full_name.rsplit(".", 1)[-1] not in {"q_proj", "v_proj"}:
            continue
        if not isinstance(module, nn.Linear):
            continue
        parent_name, child_name = full_name.rsplit(".", 1)
        parent = model.llm_model.get_submodule(parent_name)
        replace_child(
            parent,
            child_name,
            LoRALinear(module, rank, alpha, dropout, parameter_dtype),
        )
        replaced.append(f"llm_model.{full_name}")
    if not replaced:
        raise RuntimeError("RSGPT Vicuna did not expose native q_proj/v_proj linears")
    return replaced


def trainable_groups(model: nn.Module, *, train_lora: bool) -> dict[str, list[nn.Parameter]]:
    """Freeze everything before enabling the registered phase-specific groups."""

    model.requires_grad_(False)
    bridge: list[nn.Parameter] = []
    lora: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if name == "query_tokens" or name.startswith("Qformer.") or name.startswith("llm_proj."):
            parameter.requires_grad = True
            bridge.append(parameter)
        elif ".lora_a" in name or ".lora_b" in name:
            parameter.requires_grad = train_lora
            # Keep the parameters in the optimizer from epoch 0 onward; the
            # phase policy controls gradients, not optimizer membership.
            lora.append(parameter)
    if not bridge:
        raise RuntimeError("RSGPT Track B bridge group is empty")
    if not lora:
        raise RuntimeError("RSGPT Track B LoRA group is empty after phase switch")
    return {"bridge": bridge, "lora": lora}


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    allowed = ("query_tokens", "Qformer.", "llm_proj.")
    state = {}
    for name, parameter in model.named_parameters():
        if name.startswith(allowed) or ".lora_a" in name or ".lora_b" in name:
            state[name] = parameter.detach().cpu().clone()
    if not state:
        raise RuntimeError("RSGPT Track B adapter state is empty")
    return state


def load_adapter_state(model: nn.Module, path: Path) -> None:
    state_path = path / "adapter_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    unexpected = [name for name in unexpected if name not in {"Qformer.bert.embeddings.position_ids"}]
    if unexpected:
        raise ValueError(f"unexpected RSGPT adapter keys: {unexpected[:5]}")
    expected = set(adapter_state(model))
    missing_adapter = sorted(expected - set(state))
    if missing_adapter:
        raise ValueError(f"RSGPT adapter is incomplete: {missing_adapter[:5]}")
    del missing


def load_model(config: dict[str, Any], *, adapter_path: Optional[Path] = None) -> tuple[nn.Module, Any]:
    yaml_path = resolve(config["model"]["native_config"])
    native_config = Config(SimpleNamespace(cfg_path=str(yaml_path), options=None))
    model_class = registry.get_model_class(native_config.model_cfg.arch)
    model = model_class.from_config(native_config.model_cfg).to("cuda")
    lora_dtype_name = str(config["training"].get("lora_parameter_dtype", "base"))
    if lora_dtype_name == "float32":
        lora_parameter_dtype = torch.float32
    elif lora_dtype_name == "base":
        lora_parameter_dtype = next(model.llm_model.parameters()).dtype
    else:
        raise ValueError(f"unsupported RSGPT LoRA parameter dtype: {lora_dtype_name}")
    replaced = install_lora(
        model,
        rank=int(config["training"]["lora_rank"]),
        alpha=int(config["training"]["lora_alpha"]),
        dropout=float(config["training"]["lora_dropout"]),
        parameter_dtype=lora_parameter_dtype,
    )
    if adapter_path is not None:
        load_adapter_state(model, adapter_path)
    processor_config = native_config.datasets_cfg.cc_sbu_align.vis_processor.train
    processor = registry.get_processor_class(processor_config.name).from_config(processor_config)
    model._agrimoe_lora_modules = replaced
    return model, processor


def load_rows(entry: dict[str, Any], *, limit: Optional[int] = None) -> list[dict[str, Any]]:
    path = resolve(str(entry["path"]))
    if file_sha256(path) != entry["sha256"]:
        raise ValueError(f"RSGPT Track B data artifact drifted: {path}")
    payload = json.loads(path.read_text())
    if payload.get("sealed_test_forward_count") != 0:
        raise PermissionError("RSGPT Track B data artifact is not Test-sealed")
    rows = payload["records"]
    if limit is not None:
        if limit <= 0:
            raise ValueError("RSGPT row limit must be positive")
        rows = rows[:limit]
    for row in rows:
        if not Path(row["image_path"]).is_file():
            raise FileNotFoundError(row["image_path"])
    return rows


def interleave(rows: list[dict[str, Any]], *, seed: int, epoch: int) -> list[dict[str, Any]]:
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_dataset.setdefault(str(row["dataset"]), []).append(row)
    ordered: dict[str, list[dict[str, Any]]] = {}
    for position, dataset in enumerate(sorted(by_dataset)):
        values = list(by_dataset[dataset])
        random.Random(seed + epoch * 10_003 + position * 1_009).shuffle(values)
        ordered[dataset] = values
    result: list[dict[str, Any]] = []
    for position in range(max(map(len, ordered.values()))):
        for dataset in sorted(ordered):
            if position < len(ordered[dataset]):
                result.append(ordered[dataset][position])
    return result


def truncate_answer(model: nn.Module, answer: str, maximum: int) -> str:
    tokenizer = model.llm_tokenizer
    token_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if len(token_ids) <= maximum:
        return answer
    return tokenizer.decode(token_ids[:maximum], skip_special_tokens=True).strip()


def make_batch(model: nn.Module, processor: Any, rows: list[dict[str, Any]], max_answer_tokens: int) -> dict[str, Any]:
    images = []
    text_input = []
    text_output = []
    for row in rows:
        with Image.open(row["image_path"]) as image:
            images.append(processor(image.convert("RGB")).unsqueeze(0))
        text_input.append(str(row["text_input"]))
        text_output.append(truncate_answer(model, str(row["answer"]), max_answer_tokens))
    return {
        "image": torch.cat(images, dim=0).to("cuda", non_blocking=True),
        "text_input": text_input,
        "text_output": text_output,
    }


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    output_dir: Path,
    update: int,
    state: dict[str, Any],
) -> Path:
    checkpoint = output_dir / f"checkpoint_update_{update:04d}"
    if checkpoint.exists():
        raise FileExistsError(f"refusing to overwrite RSGPT checkpoint: {checkpoint}")
    temporary = checkpoint.with_name(checkpoint.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    torch.save(adapter_state(model), temporary / "adapter_state.pt")
    torch.save(optimizer.state_dict(), temporary / "optimizer_state.pt")
    torch.save(capture_rng(), temporary / "rng_state.pt")
    atomic_json(temporary / "checkpoint.json", {**state, "checkpoint": str(checkpoint.resolve())})
    temporary.replace(checkpoint)
    atomic_json(output_dir / "trainer_state.json", {**state, "last_checkpoint": str(checkpoint.resolve())})
    return checkpoint


def apply_phase(model: nn.Module, *, train_lora: bool) -> dict[str, list[nn.Parameter]]:
    groups = trainable_groups(model, train_lora=train_lora)
    model.train()
    model.visual_encoder.eval()
    # Keep LoRA dropout active while the frozen Vicuna weights receive no grads.
    model.llm_model.train()
    return groups


def learning_rates(config: dict[str, Any], update: int) -> tuple[float, float]:
    training = config["training"]
    first_epoch_updates = int(training["updates_per_epoch"])
    warmup_updates = int(training["warmup_updates"])
    if update <= warmup_updates:
        return float(training["warmup_bridge_learning_rate"]) * update / warmup_updates, 0.0
    if update <= first_epoch_updates:
        return float(training["warmup_bridge_learning_rate"]), 0.0
    rate = float(training["adaptation_learning_rate"])
    return rate, rate


def configure_compute_dtype(model: nn.Module, config: dict[str, Any]) -> str:
    """Use BF16 autocast for the registered repair while preserving legacy FP16."""

    compute_dtype = str(config["training"].get("compute_dtype", "float16"))
    if bool(config["training"].get("llm_gradient_checkpointing", False)):
        # Vicuna-13B otherwise retains every decoder activation and exceeds a
        # 48 GB A40 even at micro-batch one. Native checkpointing recomputes
        # those frozen decoder activations during backward without changing
        # the registered samples, token limits, optimizer, or update budget.
        model.llm_model.gradient_checkpointing_enable()
        model.llm_model.config.use_cache = False
    if compute_dtype == "float16":
        return compute_dtype
    if compute_dtype != "bfloat16":
        raise ValueError(f"unsupported RSGPT compute dtype: {compute_dtype}")

    # RSGPT calls ``self.maybe_autocast`` inside its native forward. Replacing
    # only this context keeps checkpoint/model identity fixed while preventing
    # FP16 activation overflow when LoRA becomes active after bridge warmup.
    def stable_autocast(dtype: Optional[torch.dtype] = None) -> Any:
        del dtype
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    model.maybe_autocast = stable_autocast
    return compute_dtype


def write_nonfinite_diagnostic(
    output_dir: Path,
    *,
    state: dict[str, Any],
    batch_rows: list[dict[str, Any]],
    batch: dict[str, Any],
    epoch: int,
    micro_step: int,
    next_update: int,
    compute_dtype: str,
    model: nn.Module,
) -> None:
    """Persist the exact failing Train identities without skipping any sample."""

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    nonfinite_parameters = sum(
        int((~torch.isfinite(parameter.detach())).sum().cpu()) for parameter in trainable
    )
    image = batch.get("image")
    image_finite = bool(torch.isfinite(image).all().item()) if torch.is_tensor(image) else None
    payload = {
        "schema_version": 1,
        "status": "NONFINITE_ABORT",
        "epoch": epoch + 1,
        "micro_step": micro_step,
        "next_optimizer_update": next_update,
        "phase": "bridge_warmup" if epoch == 0 else "bridge_lora_adaptation",
        "compute_dtype": compute_dtype,
        "resume_checkpoint": state.get("last_checkpoint"),
        "nonfinite_trainable_parameters": nonfinite_parameters,
        "image_tensor_finite": image_finite,
        "samples": [
            {
                "dataset": str(row["dataset"]),
                "sample_id": str(row["sample_id"]),
                "question_characters": len(str(row["text_input"])),
                "answer_characters": len(str(row["answer"])),
            }
            for row in batch_rows
        ],
        "sealed_test_forward_count": 0,
    }
    atomic_json(output_dir / "nonfinite_diagnostic.json", payload)


def train(config: dict[str, Any], output_dir: Path, *, resume: bool) -> dict[str, Any]:
    training = config["training"]
    seed = int(training["seed"])
    seed_everything(seed)
    state_path = output_dir / "trainer_state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    if state and not resume:
        raise FileExistsError("RSGPT Track B output exists; pass --resume")
    adapter_path = Path(state["last_checkpoint"]) if state else None
    model, processor = load_model(config, adapter_path=adapter_path)
    compute_dtype = configure_compute_dtype(model, config)
    if state:
        optimizer_path = adapter_path / "optimizer_state.pt"
        rng_path = adapter_path / "rng_state.pt"
        if not optimizer_path.is_file() or not rng_path.is_file():
            raise FileNotFoundError("RSGPT resume checkpoint lacks optimizer/RNG state")
    groups = apply_phase(model, train_lora=int(state.get("current_epoch", 0)) > 0)
    optimizer = torch.optim.AdamW(
        [
            {"params": groups["bridge"], "lr": 0.0, "group_name": "bridge"},
            {"params": groups["lora"], "lr": 0.0, "group_name": "lora"},
        ],
        weight_decay=float(training["weight_decay"]),
    )
    if state:
        optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu", weights_only=False))
        resume_rng = torch.load(rng_path, map_location="cpu", weights_only=False)
    else:
        resume_rng = None
    train_rows = load_rows(config["data"]["train"])
    expected_updates = int(training["updates_per_epoch"])
    total_updates = int(training["total_updates"])
    accumulation = int(training["gradient_accumulation_steps"])
    micro_batch = int(training["micro_batch_size"])
    if len(train_rows) != 23_999 or int(np.ceil(len(train_rows) / micro_batch / accumulation)) != expected_updates:
        raise ValueError("RSGPT Track B update budget drifted")
    if output_dir.exists() and not state and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite RSGPT output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    history = list(state.get("history", []))
    update = int(state.get("optimizer_updates", 0))
    start_epoch = int(state.get("current_epoch", 0))
    resume_micro_step = int(state.get("micro_step", 0))
    epoch_loss_sum = float(state.get("epoch_loss_sum", 0.0))
    epoch_loss_count = int(state.get("epoch_loss_count", 0))
    rng_restored = resume_rng is None
    for epoch in range(start_epoch, int(training["epochs"])):
        train_lora = epoch > 0
        groups = apply_phase(model, train_lora=train_lora)
        epoch_rows = interleave(train_rows, seed=seed, epoch=epoch)
        if epoch != start_epoch:
            resume_micro_step = 0
            epoch_loss_sum = 0.0
            epoch_loss_count = 0
            resume_rng = None
            rng_restored = True
        optimizer.zero_grad(set_to_none=True)
        epoch_updates = 0
        total_micro_steps = int(np.ceil(len(epoch_rows) / micro_batch))
        for micro_step in range(1, total_micro_steps + 1):
            if micro_step <= resume_micro_step:
                continue
            if not rng_restored:
                restore_rng(resume_rng)
                rng_restored = True
            batch_rows = epoch_rows[(micro_step - 1) * micro_batch : micro_step * micro_batch]
            batch = make_batch(model, processor, batch_rows, int(training["max_answer_tokens"]))
            loss = model(batch)["loss"]
            if not torch.isfinite(loss):
                write_nonfinite_diagnostic(
                    output_dir,
                    state=state,
                    batch_rows=batch_rows,
                    batch=batch,
                    epoch=epoch,
                    micro_step=micro_step,
                    next_update=update + 1,
                    compute_dtype=compute_dtype,
                    model=model,
                )
                raise FloatingPointError(f"non-finite RSGPT loss at update {update + 1}")
            group_start = ((micro_step - 1) // accumulation) * accumulation
            group_size = min(accumulation, total_micro_steps - group_start)
            (loss / group_size).backward()
            epoch_loss_sum += float(loss.detach())
            epoch_loss_count += 1
            del batch
            if micro_step % accumulation != 0 and micro_step != total_micro_steps:
                continue
            update += 1
            bridge_lr, lora_lr = learning_rates(config, update)
            optimizer.param_groups[0]["lr"] = bridge_lr
            optimizer.param_groups[1]["lr"] = lora_lr
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, float(training["max_grad_norm"]))
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError(f"non-finite RSGPT gradient at update {update}")
            optimizer.step()
            nonfinite_parameters = sum(
                int((~torch.isfinite(parameter.detach())).sum().cpu())
                for parameter in trainable
            )
            if nonfinite_parameters:
                atomic_json(
                    output_dir / "nonfinite_optimizer_diagnostic.json",
                    {
                        "schema_version": 1,
                        "status": "NONFINITE_OPTIMIZER_ABORT",
                        "epoch": epoch + 1,
                        "optimizer_update": update,
                        "nonfinite_trainable_parameters": nonfinite_parameters,
                        "compute_dtype": compute_dtype,
                        "lora_parameter_dtype": str(training.get("lora_parameter_dtype", "base")),
                        "resume_checkpoint": state.get("last_checkpoint"),
                        "sealed_test_forward_count": 0,
                    },
                )
                raise FloatingPointError(f"non-finite RSGPT parameter after optimizer update {update}")
            optimizer.zero_grad(set_to_none=True)
            epoch_updates += 1
            if update % 10 == 0:
                print(
                    f"epoch={epoch + 1} update={update}/{total_updates} "
                    f"bridge_lr={bridge_lr:.8g} lora_lr={lora_lr:.8g} "
                    f"loss={epoch_loss_sum / max(epoch_loss_count, 1):.6f}",
                    flush=True,
                )
            base_state = {
                "schema_version": 1,
                "seed": seed,
                "current_epoch": epoch,
                "micro_step": micro_step,
                "optimizer_updates": update,
                "total_updates": total_updates,
                "epoch_loss_sum": epoch_loss_sum,
                "epoch_loss_count": epoch_loss_count,
                "history": history,
                "phase": "bridge_warmup" if epoch == 0 else "bridge_lora_adaptation",
                "sealed_test_forward_count": 0,
            }
            if update % int(training["checkpoint_interval_updates"]) == 0 and update < total_updates:
                save_checkpoint(model, optimizer, output_dir=output_dir, update=update, state=base_state)
        if epoch_updates != expected_updates:
            raise RuntimeError(f"RSGPT epoch update count drifted: {epoch_updates} != {expected_updates}")
        history.append(
            {
                "epoch": epoch + 1,
                "phase": "bridge_warmup" if epoch == 0 else "bridge_lora_adaptation",
                "sample_exposures": len(epoch_rows),
                "mean_loss": epoch_loss_sum / max(epoch_loss_count, 1),
                "optimizer_updates": update,
            }
        )
        epoch_state = {
            "schema_version": 1,
            "seed": seed,
            "current_epoch": epoch + 1,
            "micro_step": 0,
            "optimizer_updates": update,
            "total_updates": total_updates,
            "epoch_loss_sum": 0.0,
            "epoch_loss_count": 0,
            "history": history,
            "phase": "bridge_warmup" if epoch == 0 else "bridge_lora_adaptation",
            "sealed_test_forward_count": 0,
        }
        save_checkpoint(model, optimizer, output_dir=output_dir, update=update, state=epoch_state)
        resume_micro_step = 0
        epoch_loss_sum = 0.0
        epoch_loss_count = 0
    if update != total_updates:
        raise RuntimeError(f"RSGPT Track B training incomplete: {update} != {total_updates}")
    report = {"status": "TRAINING_COMPLETE", "history": history, "optimizer_updates": update, "sealed_test_forward_count": 0}
    atomic_json(output_dir / "training_report.json", report)
    return report


def smoke(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        # A failed smoke may leave an empty directory before any auditable
        # artifact is written. Reuse only that empty directory and continue to
        # reject every non-empty output to avoid overwriting evidence.
        if any(output_dir.iterdir()):
            raise FileExistsError(f"refusing to overwrite RSGPT smoke output: {output_dir}")
    else:
        output_dir.mkdir(parents=True)
    rows = load_rows(config["data"]["train"], limit=2)
    seed_everything(int(config["training"]["seed"]))
    model, processor = load_model(config)
    compute_dtype = configure_compute_dtype(model, config)
    optimizer = None
    phases = []
    for phase_index, (phase, train_lora) in enumerate(
        (("bridge_warmup", False), ("bridge_lora_adaptation", True))
    ):
        groups = apply_phase(model, train_lora=train_lora)
        optimizer = torch.optim.AdamW(
            [
                {"params": groups["bridge"], "lr": 2e-5},
                {"params": groups["lora"], "lr": 1e-5},
            ],
            weight_decay=float(config["training"]["weight_decay"]),
        )
        optimizer.zero_grad(set_to_none=True)
        # Match the registered formal micro-batch of one. The previous smoke
        # accidentally batched both phase samples together and exceeded A40
        # memory even though the formal update path itself uses one sample.
        phase_rows = rows[phase_index : phase_index + 1]
        loss = model(
            make_batch(model, processor, phase_rows, int(config["training"]["max_answer_tokens"]))
        )["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite smoke loss in {phase}")
        loss.backward()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        gradient_parameters = sum(parameter.grad is not None for parameter in trainable)
        if gradient_parameters != len(trainable):
            raise RuntimeError(f"RSGPT smoke missing gradients in {phase}")
        gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"non-finite smoke gradient in {phase}")
        optimizer.step()
        nonfinite_parameters = sum(
            int((~torch.isfinite(parameter.detach())).sum().cpu())
            for parameter in trainable
        )
        if nonfinite_parameters:
            raise FloatingPointError(
                f"RSGPT smoke produced {nonfinite_parameters} non-finite parameters in {phase}"
            )
        phases.append(
            {
                "phase": phase,
                "loss": float(loss.detach()),
                "trainable_parameters": int(sum(parameter.numel() for parameter in trainable)),
                "gradient_parameters": int(gradient_parameters),
                "gradient_norm": float(gradient_norm),
                "nonfinite_parameters_after_step": nonfinite_parameters,
            }
        )
    checkpoint = output_dir / "checkpoint_smoke"
    checkpoint.mkdir()
    torch.save(adapter_state(model), checkpoint / "adapter_state.pt")
    # The phase-local parameter collections and loss graph retain references
    # to the first 13B model. Release all of them before the reload audit so
    # only one Vicuna copy can reside on the GPU at a time.
    del groups, trainable, loss, gradient_norm, phase_rows
    del optimizer, model, processor
    gc.collect()
    torch.cuda.empty_cache()
    reload_model, _ = load_model(config, adapter_path=checkpoint)
    reload_keys = len(adapter_state(reload_model))
    del reload_model
    gc.collect()
    torch.cuda.empty_cache()
    report = {
        "schema_version": 1,
        "status": "PASS",
        "scope": "RSGPT Track B train/reload engineering smoke",
        "phases": phases,
        "adapter_keys_reloaded": reload_keys,
        "checkpoint": str(checkpoint.resolve()),
        "sealed_test_forward_count": 0,
        "eligible_for_formal_result": False,
        "compute_dtype": compute_dtype,
    }
    atomic_json(output_dir / "smoke_report.json", report)
    return report


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def calibration(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    training = config["training"]
    adapter_path = output_dir.parent / "rsgpt_adaptation_seed20260891_v1" / "checkpoint_update_0752"
    if not adapter_path.is_dir():
        raise FileNotFoundError("Calibration requires the completed four-epoch RSGPT adapter")
    rows = load_rows(config["data"]["calibration"])
    rows.sort(key=lambda row: (str(row["dataset"]), str(row["sample_id"])))
    prediction_path = output_dir / "predictions.jsonl"
    existing = [json.loads(line) for line in prediction_path.read_text().splitlines() if line] if prediction_path.is_file() else []
    if len(existing) > len(rows):
        raise ValueError("RSGPT Calibration prediction file is longer than the frozen partition")
    for index, row in enumerate(existing):
        expected_id = f"{row['dataset']}:{row['sample_id']}"
        if row.get("sample_id") != expected_id or expected_id != f"{rows[index]['dataset']}:{rows[index]['sample_id']}":
            raise ValueError("RSGPT Calibration resume identity drift")
    model, processor = load_model(config, adapter_path=adapter_path)
    compute_dtype = configure_compute_dtype(model, config)
    for index in range(len(existing), len(rows)):
        row = rows[index]
        with Image.open(row["image_path"]) as image:
            image_tensor = processor(image.convert("RGB")).unsqueeze(0).to("cuda")
        max_new_tokens = FORMAT_MAX_NEW_TOKENS[str(row["answer_mode"])]
        with torch.inference_mode():
            generated = model.generate(
                {"image": image_tensor, "prompt": row["text_input"]},
                use_nucleus_sampling=False,
                num_beams=1,
                max_length=max_new_tokens,
                min_length=1,
                num_captions=1,
            )
        prediction = generated[0].strip() if generated else ""
        append_jsonl(
            prediction_path,
            {
                "sample_id": f"{row['dataset']}:{row['sample_id']}",
                "dataset": row["dataset"],
                "model_id": config["model"]["model_id"],
                "prediction": prediction,
            },
        )
        if (index + 1) % 25 == 0 or index + 1 == len(rows):
            print(f"rsgpt_track_b_calibration={index + 1}/{len(rows)}", flush=True)
    report = {
        "status": "CALIBRATION_PREDICTIONS_COMPLETE",
        "sample_count": len(rows),
        "predictions": str(prediction_path.resolve()),
        "checkpoint": str(adapter_path.resolve()),
        "sealed_test_forward_count": 0,
        "eligible_for_formal_result": False,
        "compute_dtype": compute_dtype,
    }
    atomic_json(output_dir / "calibration_report.json", report)
    return report


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    if file_sha256(config_path) != args.config_sha256:
        raise ValueError("RSGPT Track B config SHA-256 mismatch")
    config = json.loads(config_path.read_text())
    if config.get("state") != "REGISTERED_CALIBRATION_ONLY" or config.get("sealed_test_allowed") is not False:
        raise PermissionError("RSGPT Track B runner refuses a Test-authorizing config")
    checkpoint = resolve(config["model"]["checkpoint"])
    if file_sha256(checkpoint) != config["model"]["checkpoint_sha256"]:
        raise ValueError("registered RSGPT reproduction checkpoint drifted")
    for entry in config["data"].values():
        data_path = resolve(entry["path"])
        if file_sha256(data_path) != entry["sha256"]:
            raise ValueError(f"registered RSGPT Track B data drifted: {data_path}")
    if args.mode == "smoke":
        result = smoke(config, args.output_dir.resolve())
    elif args.mode == "train":
        result = train(config, args.output_dir.resolve(), resume=args.resume)
    else:
        result = calibration(config, args.output_dir.resolve())
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
