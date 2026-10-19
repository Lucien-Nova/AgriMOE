#!/usr/bin/env python3
"""Run AgriChat best-weight inference on a reference-free Calibration job."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--job-sha256", required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--adapter-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def existing_rows(path: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if len(rows) > len(records):
        raise ValueError("AgriChat resume contains too many rows")
    for index, row in enumerate(rows):
        if row.get("sample_id") != records[index]["sample_id"]:
            raise ValueError(f"AgriChat resume identity drift at row {index}")
        if row.get("model_id") != "agrichat_7b":
            raise ValueError(f"AgriChat resume model drift at row {index}")
    return rows


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    prompt = record["prompt"]
    content = [{"type": "image"} for _ in record["image_paths"]]
    content.append({"type": "text", "text": prompt["user"]})
    return [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": content},
    ]


def main() -> None:
    args = parse_args()
    if file_sha256(args.job.resolve()) != args.job_sha256:
        raise ValueError("AgriChat Calibration job SHA-256 mismatch")
    adapter_file = args.adapter / "adapter_model.safetensors"
    if file_sha256(adapter_file) != args.adapter_sha256:
        raise ValueError("AgriChat adapter SHA-256 mismatch")
    if not (args.base_model / "config.json").is_file():
        raise FileNotFoundError(args.base_model)
    job = json.loads(args.job.read_text())
    if job.get("split") != "calibration" or job.get("sealed_test_forward_count") != 0:
        raise PermissionError("AgriChat worker accepts only sealed reference-free Calibration")
    records = job["records"]
    if args.limit is not None and args.limit <= 0:
        raise ValueError("AgriChat native limit must be positive")
    target_records = records if args.limit is None else records[: args.limit]
    if not target_records:
        raise ValueError("AgriChat native limit selected no records")

    processor = AutoProcessor.from_pretrained(
        args.base_model,
        local_files_only=True,
        trust_remote_code=True,
        use_fast=False,
    )
    base = LlavaOnevisionForConditionalGeneration.from_pretrained(
        args.base_model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(
        base,
        args.adapter,
        is_trainable=False,
        local_files_only=True,
    ).to("cuda").eval()
    model.config.use_cache = True
    rows = existing_rows(args.output, target_records)

    for index in range(len(rows), len(target_records)):
        record = target_records[index]
        images = []
        for image_path in record["image_paths"]:
            with Image.open(image_path) as source:
                images.append(source.convert("RGB").copy())
        rendered = processor.apply_chat_template(
            messages(record), tokenize=False, add_generation_prompt=True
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
        prediction = processor.batch_decode(
            continuation, skip_special_tokens=True
        )[0].strip()
        append_row(
            args.output,
            {
                "sample_id": record["sample_id"],
                "model_id": "agrichat_7b",
                "prediction": prediction,
            },
        )
        if (index + 1) % 25 == 0 or index + 1 == len(target_records):
            print(
                f"agrichat_calibration={index + 1}/{len(target_records)}", flush=True
            )


if __name__ == "__main__":
    main()
