#!/usr/bin/env python3
"""Run resumable CDDM+PlantExpertVQA adaptation for native domain VLMs.

The two supported models keep their native forward path:
AgriChat uses Transformers/LLaVA-OneVision, while SkyEyeGPT uses the
MiniGPT-v2 ``samples`` interface.  The data, optimizer budget, checkpoint
cadence, and Test seal are shared without pretending that their architectures
are interchangeable.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from agrimoe.data.track_b import TrackBSample, balanced_interleave, load_track_b_manifest
from agrimoe.evaluation.formal_runner import from_track_b_sample
from agrimoe.evaluation.formal_vlm import build_formal_prompt

ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (ROOT / candidate).resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024, ), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def load_config(path: Path, expected_sha: str) -> dict[str, Any]:
    path = path.resolve()
    if sha256(path) != expected_sha:
        raise ValueError(f"adaptation config SHA-256 mismatch: {path}")
    config = json.loads(path.read_text())
    if config.get("sealed_test_allowed") is not False:
        raise PermissionError("native adaptation refuses a Test-authorizing config")
    if config.get("experiment_role") != "track_c_target_adaptation_upper_bound":
        raise ValueError("native domain adaptation must be registered as Track C")
    implementation = config["implementation"]["runner"]
    runner_path = resolve(implementation["path"])
    if sha256(runner_path) != implementation["sha256"]:
        raise ValueError("native adaptation runner drifted")
    model = config["model"]
    if model["model_id"] == "agrichat_7b":
        adapter = resolve(model["official_adapter_path"])
        if sha256(adapter / "adapter_model.safetensors") != model["official_adapter_sha256"]:
            raise ValueError("AgriChat official adapter drifted")
    elif model["model_id"] == "skyeyegpt":
        native_config = resolve(model["native_config"])
        if sha256(native_config) != model["native_config_sha256"]:
            raise ValueError("SkyEyeGPT native config drifted")
        checkpoint = resolve(model["official_checkpoint"])
        if sha256(checkpoint) != model["official_checkpoint_sha256"]:
            raise ValueError("SkyEyeGPT official checkpoint drifted")
    else:
        raise ValueError(f"unsupported native adaptation model: {model['model_id']}")
    return config


def load_data(config: dict[str, Any], *, split: str) -> dict[str, list[TrackBSample]]:
    contract_path = resolve(config["data_contract"]["path"])
    if sha256(contract_path) != config["data_contract"]["sha256"]:
        raise ValueError("Track B data contract drifted")
    contract = json.loads(contract_path.read_text())
    if contract.get("state") != "FROZEN_TEST_SEALED":
        raise PermissionError("native adaptation requires the frozen data contract")
    entries = contract["training"]["manifests"] if split == "train" else contract["calibration"]["manifests"]
    groups: dict[str, list[TrackBSample]] = {}
    for entry in entries:
        manifest = resolve(entry["path"])
        if sha256(manifest) != entry["sha256"]:
            raise ValueError(f"manifest drifted: {manifest}")
        rows = load_track_b_manifest(manifest, dataset=entry["dataset"])
        if len(rows) != int(entry["records"]):
            raise ValueError(f"manifest record count drifted: {manifest}")
        groups[entry["dataset"]] = rows
    return groups


def formal_text(sample: TrackBSample) -> str:
    """Use the frozen answer-mode instruction without exposing the reference."""

    converted = from_track_b_sample(sample, split="train")
    return build_formal_prompt(
        converted.question,
        answer_mode=converted.answer_mode,
        options=converted.options,
        valid_letters=converted.valid_letters,
    ).user


class AgriChatBatchBuilder:
    """Build multimodal causal-LM batches with answer-only labels for OneVision."""

    def __init__(self, processor: Any, *, max_length: int, max_answer_tokens: int) -> None:
        self.processor = processor
        self.max_length = max_length
        self.max_answer_tokens = max_answer_tokens

    @staticmethod
    def _messages(question: str, answer: str | None) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "Use visual evidence and answer concisely."},
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": question}],
            },
        ]
        if answer is not None:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        return messages

    def _render(self, question: str, answer: str | None) -> str:
        return self.processor.apply_chat_template(
            self._messages(question, answer),
            tokenize=False,
            add_generation_prompt=answer is None,
        )

    def __call__(self, samples: list[TrackBSample]) -> dict[str, Any]:
        images = []
        prompts = []
        full_texts = []
        prompt_lengths = []
        for sample in samples:
            with Image.open(sample.image_path) as source:
                images.append(source.convert("RGB").copy())
            question = formal_text(sample)
            prompts.append(self._render(question, None))
            full_texts.append(self._render(question, sample.answer[: self.max_answer_tokens]))

        # The prompt pass is only used to locate the answer boundary.  It never
        # receives the reference answer and is not written to any evaluation file.
        prompt_inputs = self.processor(
            text=prompts,
            images=images,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        inputs = self.processor(
            text=full_texts,
            images=images,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        if int(inputs["input_ids"].shape[1]) > self.max_length:
            raise ValueError(
                "AgriChat native sequence exceeds the registered cap after visual expansion: "
                f"{int(inputs['input_ids'].shape[1])} > {self.max_length}"
            )
        labels = inputs["input_ids"].clone()
        for index, prompt_length in enumerate(prompt_inputs["attention_mask"].sum(dim=1).tolist()):
            labels[index, : int(prompt_length)] = -100
        labels[inputs["attention_mask"] == 0] = -100
        if not (labels != -100).any(dim=1).all():
            raise ValueError("AgriChat batch contains a sample with no supervised answer tokens")
        inputs["labels"] = labels
        return dict(inputs)


class SkyEyeBatchBuilder:
    """Build MiniGPT-v2's native ``samples`` dictionary for supervised training."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def __call__(self, samples: list[TrackBSample]) -> dict[str, Any]:
        images = []
        instructions = []
        answers = []
        for sample in samples:
            with Image.open(sample.image_path) as source:
                images.append(self.processor(source.convert("RGB").copy()))
            # MiniGPT-v2 inserts the image embeddings at this native placeholder.
            instructions.append("<ImageHere>" + formal_text(sample))
            answers.append(sample.answer[:256])
        return {
            "image": torch.stack(images),
            "instruction_input": instructions,
            "answer": answers,
        }


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    result = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            dtype = torch.bfloat16 if value.is_floating_point() else value.dtype
            result[key] = value.to(device=device, dtype=dtype, non_blocking=True)
        else:
            result[key] = value
    return result


def load_agrichat(config: dict[str, Any], adapter_path: Path | None) -> tuple[Any, Any, list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

    base_path = resolve(config["model"]["base_model_path"])
    official_path = resolve(config["model"]["official_adapter_path"])
    processor = AutoProcessor.from_pretrained(base_path, local_files_only=True, trust_remote_code=True, use_fast=False)
    base = LlavaOnevisionForConditionalGeneration.from_pretrained(
        base_path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    # Merge the published domain adapter first, then attach a fresh Track C
    # adapter so its updates are auditable and cannot overwrite the source adapter.
    official = PeftModel.from_pretrained(base, official_path, is_trainable=False, local_files_only=True)
    merged = official.merge_and_unload()
    # PEFT may leave bookkeeping on the merged Transformers model.  Remove it
    # before installing the fresh adapter so the source adapter cannot become a
    # hidden second trainable branch.
    if hasattr(merged, "peft_config"):
        delattr(merged, "peft_config")
    if adapter_path is None:
        model = get_peft_model(
            merged,
            LoraConfig(
                r=int(config["training"]["lora_rank"]),
                lora_alpha=int(config["training"]["lora_alpha"]),
                lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"],
                exclude_modules=r".*vision_tower.*",
                modules_to_save=["multi_modal_projector"],
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    else:
        model = PeftModel.from_pretrained(
            merged, adapter_path, is_trainable=True, local_files_only=True
        )
    model.requires_grad_(False)
    bridge = []
    lora = []
    for name, parameter in model.named_parameters():
        if ".modules_to_save." in name and "multi_modal_projector" in name:
            bridge.append(parameter)
        elif ".lora_" in name:
            if "vision_tower" in name:
                raise RuntimeError("AgriChat adaptation LoRA leaked into vision tower")
            lora.append(parameter)
    if not bridge or not lora:
        raise RuntimeError("AgriChat adaptation did not expose projector and LoRA groups")
    return model, processor, bridge, lora


def load_skyeye(config: dict[str, Any], adapter_path: Path | None) -> tuple[Any, Any, list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    # Keep the MiniGPT-v2 import isolated from the GFM environment's optional
    # DeepSpeed discovery, matching the already audited native inference worker.
    os.environ.setdefault("AGRIMOE_INFERENCE_ONLY", "1")
    if "deepspeed" not in sys.modules:
        stub = __import__("types").ModuleType("deepspeed")
        stub.__spec__ = importlib.machinery.ModuleSpec("deepspeed", loader=None)
        stub.DeepSpeedEngine = type("DeepSpeedEngine", (), {})
        sys.modules["deepspeed"] = stub
    source_root = resolve(config["model"]["source_root"])
    sys.path.insert(0, str(source_root))
    from minigpt4.common.config import Config
    from minigpt4.common.registry import registry
    # These imports register model, dataset-builder, and processor classes.
    import minigpt4.datasets.builders  # noqa: F401
    import minigpt4.models  # noqa: F401
    import minigpt4.processors  # noqa: F401
    from types import SimpleNamespace
    from peft import LoraConfig, get_peft_model

    config_path = resolve(config["model"]["native_config"])
    native_config = Config(SimpleNamespace(cfg_path=str(config_path), options=None))
    model_config = native_config.model_cfg
    model_config.device_8bit = 0
    model_class = registry.get_model_class(model_config.arch)
    model = model_class.from_config(model_config)
    processor_config = native_config.datasets_cfg.cc_sbu_align.vis_processor.train
    processor = registry.get_processor_class(processor_config.name).from_config(processor_config)
    model.requires_grad_(False)
    # The native checkpoint already contains the official SkyEye LoRA.  Merge
    # it before installing the fresh Track C adapter.
    if hasattr(model.llama_model, "merge_and_unload"):
        model.llama_model = model.llama_model.merge_and_unload()
    # The adaptation checkpoint is a custom state-dict container, so create a
    # fresh adapter here and reload that container below rather than asking PEFT
    # to interpret it as a Hugging Face adapter directory.
    model.llama_model = get_peft_model(
        model.llama_model,
        LoraConfig(
            r=int(config["training"]["lora_rank"]),
            lora_alpha=int(config["training"]["lora_alpha"]),
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    # MiniGPT-v2's legacy helper assumes the older PEFT nesting
    # ``base_model.model.model.embed_tokens``.  PEFT 0.16 exposes the same
    # embedding layer one level higher, so resolve both layouts explicitly.
    def embed_tokens(token_ids: torch.Tensor) -> torch.Tensor:
        # The legacy tokenizer path can inherit the model autocast dtype;
        # embedding indices must remain integer tensors in all cases.
        token_ids = token_ids.long()
        pending = [model.llama_model]
        visited: set[int] = set()
        while pending:
            candidate = pending.pop()
            if candidate is None or id(candidate) in visited:
                continue
            visited.add(id(candidate))
            if hasattr(candidate, "embed_tokens"):
                return candidate.embed_tokens(token_ids)
            for attribute in ("base_model", "model"):
                child = getattr(candidate, attribute, None)
                if child is not None:
                    pending.append(child)
        raise AttributeError("SkyEyeGPT PEFT model has no accessible embed_tokens layer")

    model.embed_tokens = embed_tokens
    model = model.to("cuda", dtype=torch.bfloat16)
    bridge = [parameter for name, parameter in model.named_parameters() if name == "llama_proj.weight" or name == "llama_proj.bias"]
    lora = [parameter for name, parameter in model.named_parameters() if ".lora_" in name]
    if not bridge or not lora:
        raise RuntimeError("SkyEyeGPT adaptation did not expose projector and LoRA groups")
    return model, processor, bridge, lora


def save_model(model: Any, model_id: str, checkpoint: Path) -> None:
    temporary = checkpoint.with_name(checkpoint.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    if model_id == "agrichat_7b":
        model.save_pretrained(temporary, safe_serialization=True)
    else:
        trainable = {
            name: parameter.detach().cpu()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad or ".lora_" in name or name.startswith("llama_proj.")
        }
        torch.save({"schema_version": 1, "model_id": model_id, "state_dict": trainable}, temporary / "adaptation.pt")
    temporary.replace(checkpoint)


def load_skyeye_adapter(model: Any, checkpoint: Path) -> None:
    payload = torch.load(checkpoint / "adaptation.pt", map_location="cpu", weights_only=False)
    current = model.state_dict()
    missing = set(payload["state_dict"]) - set(current)
    if missing:
        raise RuntimeError(f"SkyEye adaptation checkpoint keys are incompatible: {sorted(missing)[:3]}")
    model.load_state_dict(payload["state_dict"], strict=False)


def save_checkpoint(model: Any, optimizer: torch.optim.Optimizer, checkpoint: Path, state_path: Path, state: dict[str, Any], model_id: str) -> dict[str, Any]:
    if checkpoint.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint: {checkpoint}")
    save_model(model, model_id, checkpoint)
    torch.save(optimizer.state_dict(), checkpoint / "optimizer_state.pt")
    torch.save(capture_rng(), checkpoint / "rng_state.pt")
    saved = {**state, "last_checkpoint": str(checkpoint)}
    write_json(state_path, saved)
    return saved


def train(config: dict[str, Any], output_dir: Path, *, smoke: bool = False) -> dict[str, Any]:
    model_id = config["model"]["model_id"]
    seed = int(config["seed"])
    groups = load_data(config, split="train")
    if smoke:
        groups = {name: rows[:2] for name, rows in groups.items()}
    epochs = 1 if smoke else int(config["training"]["epochs"])
    batch_size = int(config["training"]["batch_size"])
    accumulation = 1 if smoke else int(config["training"]["gradient_accumulation_steps"])
    updates_per_epoch = int(np.ceil(sum(map(len, groups.values())) / batch_size / accumulation))
    total_updates = epochs * updates_per_epoch
    state_path = output_dir / "trainer_state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else None
    adapter_path = Path(state["last_checkpoint"]) if state else None
    if adapter_path is not None:
        adapter_path = adapter_path.resolve()
    if model_id == "agrichat_7b":
        model, processor, bridge, lora = load_agrichat(config, adapter_path)
        builder = AgriChatBatchBuilder(processor, max_length=int(config["training"]["max_length"]), max_answer_tokens=256)
    elif model_id == "skyeyegpt":
        model, processor, bridge, lora = load_skyeye(config, None)
        if adapter_path is not None:
            load_skyeye_adapter(model, adapter_path)
        builder = SkyEyeBatchBuilder(processor)
    else:
        raise ValueError(f"unsupported native adaptation model: {model_id}")
    device = torch.device("cuda")
    model = model.to(device)
    model.requires_grad_(False)
    for parameter in bridge + lora:
        parameter.requires_grad_(True)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif hasattr(model, "llama_model"):
        model.llama_model.gradient_checkpointing_enable()
        model.llama_model.enable_input_require_grads()
    parameters = [{"params": bridge, "lr": 0.0}, {"params": lora, "lr": 0.0}]
    optimizer = torch.optim.AdamW(parameters, lr=0.0, weight_decay=0.01)
    if state:
        optimizer.load_state_dict(torch.load(adapter_path / "optimizer_state.pt", map_location="cpu"))
        restore_rng(torch.load(adapter_path / "rng_state.pt", map_location="cpu", weights_only=False))
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"refusing non-empty output: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "schema_version": 1,
            "model_id": model_id,
            "seed": seed,
            "current_epoch": 0,
            "micro_step": 0,
            "optimizer_updates": 0,
            "total_updates": total_updates,
            "sealed_test_forward_count": 0,
            "history": [],
        }
    update = int(state["optimizer_updates"])
    start_epoch = int(state["current_epoch"])
    resume_micro = int(state.get("micro_step", 0))
    for epoch in range(start_epoch, epochs):
        model.train()
        for parameter in bridge:
            parameter.requires_grad_(True)
        for parameter in lora:
            parameter.requires_grad_(epoch > 0)
        ordered = balanced_interleave(groups, seed=seed, epoch=epoch)
        loader = DataLoader(ordered, batch_size=batch_size, shuffle=False, collate_fn=builder, num_workers=0)
        losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        for micro_step, batch in enumerate(loader, start=1):
            if epoch == start_epoch and micro_step <= resume_micro:
                continue
            batch = move_batch(batch, device) if model_id == "agrichat_7b" else move_batch(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(**batch) if model_id == "agrichat_7b" else model(batch)
                loss = output.loss if hasattr(output, "loss") else output["loss"]
            (loss / accumulation).backward()
            losses.append(float(loss.detach()))
            if micro_step % accumulation != 0 and micro_step != len(loader):
                continue
            next_update = update + 1
            bridge_lr = 2e-5 * min(next_update, 38) / 38 if next_update <= 38 else (2e-5 if next_update <= updates_per_epoch else 1e-5)
            lora_lr = 0.0 if epoch == 0 else bridge_lr
            optimizer.param_groups[0]["lr"] = bridge_lr
            optimizer.param_groups[1]["lr"] = lora_lr
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            update = next_update
            if update % 10 == 0:
                print(f"model={model_id} epoch={epoch + 1} update={update}/{total_updates} loss={np.mean(losses[-10:]):.6f}", flush=True)
            if not smoke and update % 25 == 0 and update < total_updates:
                state = save_checkpoint(
                    model, optimizer, output_dir / f"checkpoint_update_{update:04d}", state_path,
                    {**state, "current_epoch": epoch, "micro_step": micro_step, "optimizer_updates": update, "total_updates": total_updates}, model_id,
                )
        state = save_checkpoint(
            model, optimizer, output_dir / f"checkpoint_epoch_{epoch + 1:02d}", state_path,
            {**state, "current_epoch": epoch + 1, "micro_step": 0, "optimizer_updates": update, "total_updates": total_updates,
             "history": state.get("history", []) + [{"epoch": epoch + 1, "mean_loss": float(np.mean(losses)) if losses else 0.0}]}, model_id,
        )
        resume_micro = 0
    state["complete"] = update == total_updates
    write_json(state_path, state)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "train"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config, args.config_sha256)
    result = train(config, resolve(args.output_dir), smoke=args.mode == "smoke")
    print(json.dumps({"status": "PASS", "model_id": config["model"]["model_id"], "complete": result.get("complete", False), "sealed_test_forward_count": 0}, indent=2))


if __name__ == "__main__":
    main()
