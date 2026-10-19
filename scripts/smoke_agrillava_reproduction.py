#!/usr/bin/env python3
"""Run one audited inference with the final Agri-LLaVA reproduction."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from agri_llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from agri_llava.conversation import conv_templates
from agri_llava.mm_utils import process_images, tokenizer_image_token
from agri_llava.model.builder import load_pretrained_model
from agri_llava.utils import disable_torch_init


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", type=Path, required=True)
    parser.add_argument(
        "--question",
        default="What color changes are visible on the fruit surface? Answer briefly.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_checksum_manifest(path: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        checksum, filename = raw_line.split(maxsplit=1)
        checksums[filename.strip()] = checksum
    return checksums


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite Smoke output: {args.output}")
    if args.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")

    expected_checksums = parse_checksum_manifest(args.checkpoint_sha256)
    required_files = [
        "config.json",
        "model.safetensors.index.json",
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    ]
    observed_checksums: dict[str, str] = {}
    for filename in required_files:
        model_file = args.model_path / filename
        observed = sha256_file(model_file)
        expected = expected_checksums.get(filename) or expected_checksums.get(
            f"stage2/{filename}"
        )
        if expected != observed:
            raise ValueError(f"checkpoint SHA-256 mismatch: {filename}")
        observed_checksums[filename] = observed

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    disable_torch_init()

    load_started = time.time()
    tokenizer, model, image_processor, context_length = load_pretrained_model(
        str(args.model_path),
        model_base=None,
        # The final output directory is named "stage2"; explicitly supplying a
        # LLaVA identity prevents the upstream loader from treating it as text-only.
        model_name="agrillava-reproduction",
        device_map="cuda:0",
        device="cuda",
        use_flash_attn=True,
    )
    model.eval()
    load_seconds = time.time() - load_started

    raw_image = Image.open(args.image).convert("RGB")
    image_tensor = process_images([raw_image], image_processor, model.config)[0]
    question = f"{DEFAULT_IMAGE_TOKEN}\n{args.question}"
    conversation = conv_templates["llava_v1"].copy()
    conversation.append_message(conversation.roles[0], question)
    conversation.append_message(conversation.roles[1], None)
    prompt = conversation.get_prompt()
    input_ids = tokenizer_image_token(
        prompt,
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to("cuda:0")
    image_tensor = image_tensor.unsqueeze(0).to(device="cuda:0", dtype=torch.float16)

    torch.cuda.reset_peak_memory_stats(0)
    inference_started = time.time()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[raw_image.size],
            do_sample=False,
            num_beams=1,
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
        )
    inference_seconds = time.time() - inference_started
    prediction = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    if not prediction:
        raise RuntimeError("Agri-LLaVA Smoke generated an empty prediction")

    report = {
        "schema_version": 1,
        "identity": "Agri-LLaVA reproduction (decontaminated)",
        "status": "PASS",
        "qualification_scope": (
            "final checkpoint load, CLIP visual forward, multimodal projector, "
            "and short Vicuna generation; training-image Smoke is not a quality result"
        ),
        "checkpoint": {
            "path": str(args.model_path.resolve()),
            "checksum_manifest": str(args.checkpoint_sha256.resolve()),
            "files": observed_checksums,
        },
        "sample": {
            "role": "training_identity_engineering_smoke",
            "image": str(args.image.resolve()),
            "image_sha256": sha256_file(args.image),
            "question": args.question,
            "prediction": prediction,
        },
        "runtime": {
            "seed": args.seed,
            "gpu": torch.cuda.get_device_name(0),
            "context_length": context_length,
            "max_new_tokens": args.max_new_tokens,
            "load_seconds": load_seconds,
            "inference_seconds": inference_seconds,
            "peak_memory_mib": torch.cuda.max_memory_allocated(0) / 1024**2,
        },
        "policy": {
            "sealed_test_used": False,
            "parameter_updates": 0,
            "quality_claim_authorized": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
