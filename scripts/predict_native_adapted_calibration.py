#!/usr/bin/env python3
"""Run reference-free Calibration for adapted AgriChat or SkyEye checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from run_native_vlm_adaptation import (
    load_agrichat,
    load_skyeye,
    load_skyeye_adapter,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", choices=("agrichat_7b", "skyeyegpt"), required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--job-sha256", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def adapter_file(model_id: str, checkpoint: Path) -> Path:
    name = "adapter_model.safetensors" if model_id == "agrichat_7b" else "adaptation.pt"
    path = checkpoint / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_resume(
    path: Path,
    records: list[dict[str, Any]],
    *,
    model_id: str,
    adapter_sha256: str,
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if len(rows) > len(records):
        raise ValueError("adapted native resume contains too many rows")
    for index, row in enumerate(rows):
        if row.get("sample_id") != records[index]["sample_id"]:
            raise ValueError(f"adapted native resume identity drift at row {index}")
        if row.get("model_id") != model_id:
            raise ValueError(f"adapted native resume model drift at row {index}")
        if row.get("adapter_sha256") != adapter_sha256:
            raise ValueError(f"adapted native resume checkpoint drift at row {index}")
    return rows


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def agrichat_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    prompt = record["prompt"]
    content = [{"type": "image"} for _ in record["image_paths"]]
    content.append({"type": "text", "text": prompt["user"]})
    return [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": content},
    ]


def predict_agrichat(model: Any, processor: Any, record: dict[str, Any]) -> str:
    images = []
    for image_path in record["image_paths"]:
        with Image.open(image_path) as source:
            images.append(source.convert("RGB").copy())
    rendered = processor.apply_chat_template(
        agrichat_messages(record), tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[rendered], images=images, return_tensors="pt")
    inputs = {name: value.to("cuda") for name, value in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            num_beams=1,
            repetition_penalty=1.0,
            max_new_tokens=int(record["prompt"]["max_new_tokens"]),
            use_cache=True,
        )
    continuation = generated[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(continuation, skip_special_tokens=True)[0].strip()


def build_skyeye_chat(model: Any, processor: Any) -> tuple[Any, Any]:
    from minigpt4.conversation.conversation import Chat, CONV_VISION_minigptv2

    return Chat(model, processor, device="cuda:0"), CONV_VISION_minigptv2


def predict_skyeye(chat: Any, conversation_template: Any, record: dict[str, Any]) -> str:
    if len(record["image_paths"]) != 1:
        raise ValueError("SkyEyeGPT adapted Calibration requires one registered image")
    with Image.open(record["image_paths"][0]) as source:
        image = source.convert("RGB").copy()
    prompt = record["prompt"]
    conversation = conversation_template.copy()
    conversation.system = prompt["system"]
    image_embeddings: list[Any] = []
    chat.upload_img(image, conversation, image_embeddings)
    chat.encode_img(image_embeddings)
    chat.ask(prompt["user"], conversation)
    generation = chat.answer_prepare(
        conversation,
        image_embeddings,
        max_new_tokens=int(prompt["max_new_tokens"]),
        num_beams=1,
        min_length=1,
        repetition_penalty=1.0,
        length_penalty=1.0,
        temperature=1.0,
        max_length=2000,
    )
    generation["do_sample"] = False
    generation.pop("temperature", None)
    generation.pop("top_p", None)
    output_tokens = chat.model_generate(**generation)[0]
    decoded = chat.model.llama_tokenizer.decode(output_tokens, skip_special_tokens=True)
    return decoded.split("###")[0].split("Assistant:")[-1].strip()


def main() -> None:
    args = parse_args()
    for path, expected in (
        (args.job, args.job_sha256),
        (args.config, args.config_sha256),
        (adapter_file(args.model_id, args.adapter_checkpoint), args.adapter_sha256),
    ):
        if file_sha256(path.resolve()) != expected:
            raise ValueError(f"adapted native registered artifact drifted: {path}")
    config = json.loads(args.config.read_text())
    if config["model"]["model_id"] != args.model_id:
        raise ValueError("adapted native model identity differs from its training config")
    job = json.loads(args.job.read_text())
    if job.get("split") != "calibration" or job.get("sealed_test_forward_count") != 0:
        raise PermissionError("adapted native worker accepts only sealed Calibration")
    records = job["records"]
    if args.limit is not None and args.limit <= 0:
        raise ValueError("adapted native Calibration limit must be positive")
    target_records = records if args.limit is None else records[: args.limit]
    if not target_records:
        raise ValueError("adapted native Calibration selected no records")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if args.model_id == "agrichat_7b":
        model, processor, _, _ = load_agrichat(config, args.adapter_checkpoint.resolve())
        model = model.to("cuda").eval()
        model.config.use_cache = True
        predictor = lambda record: predict_agrichat(model, processor, record)
    else:
        model, processor, _, _ = load_skyeye(config, None)
        load_skyeye_adapter(model, args.adapter_checkpoint.resolve())
        model = model.to("cuda").eval()
        chat, conversation_template = build_skyeye_chat(model, processor)
        predictor = lambda record: predict_skyeye(chat, conversation_template, record)

    rows = read_resume(
        args.output,
        target_records,
        model_id=args.model_id,
        adapter_sha256=args.adapter_sha256,
    )
    for index in range(len(rows), len(target_records)):
        record = target_records[index]
        prediction = predictor(record)
        append_row(
            args.output,
            {
                "sample_id": record["sample_id"],
                "model_id": args.model_id,
                "adapter_sha256": args.adapter_sha256,
                "prediction": prediction,
            },
        )
        if (index + 1) % 25 == 0 or index + 1 == len(target_records):
            print(
                f"{args.model_id}_adapted_calibration={index + 1}/{len(target_records)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
