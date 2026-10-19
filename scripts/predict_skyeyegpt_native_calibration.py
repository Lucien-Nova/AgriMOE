#!/usr/bin/env python3
"""Run SkyEyeGPT best-weight inference on a reference-free Calibration job."""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import json
import os
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image

# MiniGPT-4 inference still needs dataset builders to resolve the YAML defaults;
# task runners and their WandB dependency remain intentionally disabled.
os.environ.setdefault("AGRIMOE_INFERENCE_ONLY", "1")

# The isolated SkyEyeGPT environment inherits GFM system packages, so Accelerate
# discovers DeepSpeed even though this worker is inference-only. A minimal module
# prevents DeepSpeed from probing a missing CUDA toolkit during MiniGPT-4 import.
if "deepspeed" not in sys.modules:
    deepspeed_stub = types.ModuleType("deepspeed")
    deepspeed_stub.__spec__ = importlib.machinery.ModuleSpec("deepspeed", loader=None)
    deepspeed_stub.DeepSpeedEngine = type("DeepSpeedEngine", (), {})
    sys.modules["deepspeed"] = deepspeed_stub

from minigpt4.common.config import Config
from minigpt4.common.registry import registry
from minigpt4.conversation.conversation import Chat, CONV_VISION_minigptv2
from minigpt4.datasets.builders import *  # noqa: F403
from minigpt4.models import *  # noqa: F403
from minigpt4.processors import *  # noqa: F403


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--job-sha256", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def read_resume(path: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if len(rows) > len(records):
        raise ValueError("SkyEyeGPT resume contains too many rows")
    for index, row in enumerate(rows):
        if row.get("sample_id") != records[index]["sample_id"]:
            raise ValueError(f"SkyEyeGPT resume identity drift at row {index}")
        if row.get("model_id") != "skyeyegpt":
            raise ValueError(f"SkyEyeGPT resume model drift at row {index}")
    return rows


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def deterministic_answer(
    chat: Chat,
    *,
    image: Image.Image,
    system: str,
    user: str,
    max_new_tokens: int,
) -> str:
    """Translate the shared prompt into MiniGPT-v2 while disabling sampling."""

    conversation = CONV_VISION_minigptv2.copy()
    conversation.system = system
    image_embeddings: list[Any] = []
    chat.upload_img(image, conversation, image_embeddings)
    chat.encode_img(image_embeddings)
    chat.ask(user, conversation)
    generation = chat.answer_prepare(
        conversation,
        image_embeddings,
        max_new_tokens=max_new_tokens,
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
    prediction = chat.model.llama_tokenizer.decode(
        output_tokens, skip_special_tokens=True
    )
    return prediction.split("###")[0].split("Assistant:")[-1].strip()


def main() -> None:
    args = parse_args()
    for path, expected in (
        (args.job, args.job_sha256),
        (args.config, args.config_sha256),
        (args.checkpoint, args.checkpoint_sha256),
    ):
        if file_sha256(path.resolve()) != expected:
            raise ValueError(f"SkyEyeGPT registered artifact drifted: {path}")
    job = json.loads(args.job.read_text())
    if job.get("split") != "calibration" or job.get("sealed_test_forward_count") != 0:
        raise PermissionError("SkyEyeGPT worker accepts only sealed reference-free Calibration")
    records = job["records"]
    if args.limit is not None and args.limit <= 0:
        raise ValueError("SkyEyeGPT native limit must be positive")
    target_records = records if args.limit is None else records[: args.limit]
    if not target_records:
        raise ValueError("SkyEyeGPT native limit selected no records")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config = Config(SimpleNamespace(cfg_path=str(args.config), options=None))
    model_config = config.model_cfg
    model_config.device_8bit = 0
    model_class = registry.get_model_class(model_config.arch)
    model = model_class.from_config(model_config).to("cuda:0").eval()
    processor_config = config.datasets_cfg.cc_sbu_align.vis_processor.train
    processor = registry.get_processor_class(processor_config.name).from_config(
        processor_config
    )
    chat = Chat(model, processor, device="cuda:0")
    rows = read_resume(args.output, target_records)

    for index in range(len(rows), len(target_records)):
        record = target_records[index]
        if len(record["image_paths"]) != 1:
            raise ValueError("SkyEyeGPT native worker requires one registered image")
        with Image.open(record["image_paths"][0]) as source:
            image = source.convert("RGB").copy()
        prompt = record["prompt"]
        prediction = deterministic_answer(
            chat,
            image=image,
            system=prompt["system"],
            user=prompt["user"],
            max_new_tokens=int(prompt["max_new_tokens"]),
        )
        append_row(
            args.output,
            {
                "sample_id": record["sample_id"],
                "model_id": "skyeyegpt",
                "prediction": prediction,
            },
        )
        if (index + 1) % 25 == 0 or index + 1 == len(target_records):
            print(
                f"skyeyegpt_calibration={index + 1}/{len(target_records)}", flush=True
            )


if __name__ == "__main__":
    main()
