#!/usr/bin/env python3
"""Run the audited RSGPT reproduction on a reference-free Calibration job."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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

_FORMAT_INSTRUCTIONS = {
    "choice": "Answer with only one uppercase option letter.",
    "multi_choice": (
        "Answer with only all correct uppercase option letters, separated by commas."
    ),
    "numeric": "Answer with only the number and its unit when a unit is required.",
    "numeric_range": "Answer with only the percentage range in lower%-upper% format.",
    "short": "Answer with only the shortest correct phrase.",
    "bbox": "Answer with only [xmin, ymin, xmax, ymax] using normalized coordinates.",
    "generation": "Answer concisely in English and include only information asked for.",
}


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
    parser.add_argument(
        "--prompt-mode",
        choices=("shared", "official_direct"),
        default="shared",
        help="Use the shared semantic wrapper or RSGPT's official direct-question input.",
    )
    return parser.parse_args()


def read_resume(
    path: Path,
    records: list[dict[str, Any]],
    *,
    prompt_mode: str,
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if len(rows) > len(records):
        raise ValueError("RSGPT resume contains too many rows")
    for index, row in enumerate(rows):
        if row.get("sample_id") != records[index]["sample_id"]:
            raise ValueError(f"RSGPT resume identity drift at row {index}")
        if row.get("model_id") != "rsgpt_reproduction":
            raise ValueError(f"RSGPT resume model drift at row {index}")
        if row.get("prompt_mode", "shared") != prompt_mode:
            raise ValueError(f"RSGPT resume prompt mode drift at row {index}")
    return rows


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def native_prompt(record: dict[str, Any], *, prompt_mode: str) -> str:
    """Translate the frozen semantic prompt into one registered RSGPT input style."""

    prompt = record["prompt"]
    if prompt_mode == "shared":
        return f"{prompt['system']}\n{prompt['user']}"
    answer_mode = record["answer_mode"]
    expected_instruction = _FORMAT_INSTRUCTIONS.get(answer_mode)
    if expected_instruction is None:
        raise ValueError(f"RSGPT direct mode received unknown answer mode: {answer_mode}")
    parts = prompt["user"].rsplit("\n\n", 1)
    if len(parts) != 2 or parts[1].strip() != expected_instruction:
        raise ValueError(
            f"RSGPT direct mode cannot verify the frozen {answer_mode} instruction"
        )
    # Official RSGPT evaluation sends the question directly to model.generate;
    # options and image-layout text remain in parts[0] when a task requires them.
    return parts[0].strip()


def main() -> None:
    args = parse_args()
    for path, expected in (
        (args.job, args.job_sha256),
        (args.config, args.config_sha256),
        (args.checkpoint, args.checkpoint_sha256),
    ):
        if file_sha256(path.resolve()) != expected:
            raise ValueError(f"RSGPT registered artifact drifted: {path}")
    job = json.loads(args.job.read_text())
    if job.get("split") != "calibration" or job.get("sealed_test_forward_count") != 0:
        raise PermissionError("RSGPT worker accepts only sealed reference-free Calibration")
    records = job["records"]
    if args.limit is not None and args.limit <= 0:
        raise ValueError("RSGPT native limit must be positive")
    target_records = records if args.limit is None else records[: args.limit]
    if not target_records:
        raise ValueError("RSGPT native limit selected no records")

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
    rows = read_resume(args.output, target_records, prompt_mode=args.prompt_mode)

    for index in range(len(rows), len(target_records)):
        record = target_records[index]
        if len(record["image_paths"]) != 1:
            raise ValueError("RSGPT native worker requires one registered image")
        with Image.open(record["image_paths"][0]) as source:
            image = processor(source.convert("RGB")).unsqueeze(0).to("cuda:0")
        prompt = record["prompt"]
        model_prompt = native_prompt(record, prompt_mode=args.prompt_mode)
        with torch.inference_mode():
            predictions = model.generate(
                {"image": image, "prompt": model_prompt},
                use_nucleus_sampling=False,
                num_beams=1,
                max_length=int(prompt["max_new_tokens"]),
                min_length=1,
                num_captions=1,
            )
        prediction = predictions[0].strip() if predictions else ""
        append_row(
            args.output,
            {
                "sample_id": record["sample_id"],
                "model_id": "rsgpt_reproduction",
                "prompt_mode": args.prompt_mode,
                "prediction": prediction,
            },
        )
        if (index + 1) % 25 == 0 or index + 1 == len(target_records):
            print(f"rsgpt_calibration={index + 1}/{len(target_records)}", flush=True)


if __name__ == "__main__":
    main()
