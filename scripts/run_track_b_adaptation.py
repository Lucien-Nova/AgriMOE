#!/usr/bin/env python3
"""Train or evaluate one protocol-locked Track B model adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from agrimoe.data.track_b import load_cddm_manifest
from agrimoe.trainers.track_b_runner import (
    evaluate_qwen_adapter,
    load_qwen_model,
    train_qwen_adapter,
)

ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("train", "evaluate"), required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--calibration-limit", type=int)
    parser.add_argument("--max-updates", type=int)
    return parser.parse_args()


def checked_path(entry: dict[str, object]) -> Path:
    path = (ROOT / str(entry["path"])).resolve()
    if file_sha256(path) != entry["sha256"]:
        raise ValueError(f"frozen Track B identity drift: {path}")
    return path


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text())
    if config.get("status") not in {
        "TRACK_B_CDDM_PILOT",
        "TRACK_B_UNIFIED_ADAPTATION",
    }:
        raise ValueError("config does not authorize Track B execution")
    if config.get("sealed_test_allowed") is not False:
        raise ValueError("Track B runner refuses configs that authorize sealed Test")
    model_path = (ROOT / config["model"]["path"]).resolve()
    train_path = checked_path(config["data"]["train"])
    calibration_path = checked_path(config["data"]["calibration"])
    training = config["training"]
    effective_batch = int(training["per_device_batch_size"]) * int(
        training["gradient_accumulation_steps"]
    )
    if effective_batch != int(training["effective_batch_size"]):
        raise ValueError("Track B effective batch does not match the frozen config")
    if config["model"]["model_id"] != "qwen2_5_vl_3b_instruct":
        raise ValueError("this Track B adapter currently implements only Qwen2.5-VL")
    adapter_path = args.adapter
    if args.mode == "evaluate" and adapter_path is None:
        raise ValueError("--adapter is required in evaluate mode")
    model, processor = load_qwen_model(
        model_path,
        lora_rank=int(training["lora_rank"]),
        lora_alpha=int(training["lora_alpha"]),
        adapter_path=adapter_path,
        adapter_trainable=args.mode == "train" and adapter_path is not None,
        min_pixels=int(config["model"]["min_pixels"]),
        max_pixels=int(config["model"]["max_pixels"]),
    )
    if args.mode == "train":
        samples = load_cddm_manifest(train_path, limit=args.train_limit)
        result = train_qwen_adapter(
            model,
            processor,
            samples,
            output_dir=args.output_dir,
            seed=int(config["seed"]),
            epochs=int(training["epochs"]),
            batch_size=int(training["per_device_batch_size"]),
            accumulation_steps=int(training["gradient_accumulation_steps"]),
            learning_rate=float(training["learning_rate"]),
            max_length=int(training["max_length"]),
            max_answer_tokens=int(training["max_answer_tokens"]),
            max_updates=args.max_updates,
            resume_adapter=adapter_path,
        )
    else:
        samples = load_cddm_manifest(calibration_path, limit=args.calibration_limit)
        result = evaluate_qwen_adapter(
            model,
            processor,
            samples,
            output=args.output_dir / "calibration_predictions.json",
            max_new_tokens=int(config["generation"]["max_new_tokens"]),
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"{args.mode}_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
