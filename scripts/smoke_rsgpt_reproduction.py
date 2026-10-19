#!/usr/bin/env python3
"""Run one audited image-generation forward with the reproduced RSGPT checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from rsgpt.common.config import Config
from rsgpt.common.registry import registry
from rsgpt.datasets.builders import *  # noqa: F403
from rsgpt.models import *  # noqa: F403
from rsgpt.processors import *  # noqa: F403
from rsgpt.runners import *  # noqa: F403
from rsgpt.tasks import *  # noqa: F403


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prompt",
        default="What is visible in this image? Answer briefly.",
    )
    parser.add_argument("--max-length", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite RSGPT Smoke output: {args.output}")
    observed_checkpoint_sha = sha256_file(args.checkpoint)
    if observed_checkpoint_sha != args.checkpoint_sha256:
        raise ValueError("RSGPT checkpoint SHA-256 mismatch")
    if args.max_length <= 0:
        raise ValueError("max_length must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config_args = SimpleNamespace(
        cfg_path=str(args.config),
        options=None,
    )
    config = Config(config_args)
    model_config = config.model_cfg
    model_config.device_8bit = 0
    model_class = registry.get_model_class(model_config.arch)
    started = time.time()
    model = model_class.from_config(model_config).to("cuda:0").eval()
    load_seconds = time.time() - started

    processor_config = config.datasets_cfg.cc_sbu_align.vis_processor.train
    processor = registry.get_processor_class(processor_config.name).from_config(
        processor_config
    )
    raw_image = Image.open(args.image).convert("RGB")
    image = processor(raw_image).unsqueeze(0).to("cuda:0")
    torch.cuda.reset_peak_memory_stats(0)
    inference_started = time.time()
    with torch.inference_mode():
        predictions = model.generate(
            {"image": image, "prompt": args.prompt},
            use_nucleus_sampling=False,
            num_beams=1,
            max_length=args.max_length,
            min_length=1,
            num_captions=1,
        )
    inference_seconds = time.time() - inference_started
    prediction = predictions[0].strip() if predictions else ""
    if not prediction:
        raise RuntimeError("RSGPT Smoke generated an empty prediction")

    report = {
        "schema_version": 1,
        "identity": "RSGPT reproduction",
        "status": "PASS",
        "qualification_scope": (
            "checkpoint load, image preprocessing, EVA visual forward, Q-Former bridge, "
            "and short Vicuna generation; not a quality result"
        ),
        "checkpoint": {
            "path": str(args.checkpoint.resolve()),
            "sha256": observed_checkpoint_sha,
        },
        "config": {
            "path": str(args.config.resolve()),
            "sha256": sha256_file(args.config),
        },
        "sample": {
            "image": str(args.image.resolve()),
            "image_sha256": sha256_file(args.image),
            "prompt": args.prompt,
            "prediction": prediction,
        },
        "runtime": {
            "seed": args.seed,
            "gpu": torch.cuda.get_device_name(0),
            "max_length": args.max_length,
            "load_seconds": load_seconds,
            "inference_seconds": inference_seconds,
            "peak_memory_mib": torch.cuda.max_memory_allocated(0) / 1024**2,
        },
        "policy": {
            "sealed_test_used": False,
            "parameter_updates": 0,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
