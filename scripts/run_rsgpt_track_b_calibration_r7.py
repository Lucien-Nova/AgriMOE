#!/usr/bin/env python3
"""Run the registered RSGPT Track B R7 Calibration-only repair."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Optional

import torch
from PIL import Image

import run_rsgpt_track_b_adaptation as r6


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def configure_cached_generation(model: torch.nn.Module) -> None:
    """Restore the cache contract required by legacy RSGPT generation."""

    model.requires_grad_(False)
    model.eval()
    model.llm_model.gradient_checkpointing_disable()
    model.llm_model.config.use_cache = True

    if model.training or model.llm_model.training:
        raise RuntimeError("RSGPT Calibration requires all modules in evaluation mode")
    if not bool(model.llm_model.config.use_cache):
        raise RuntimeError("RSGPT Calibration requires Vicuna KV caching")


def load_registered_config(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    config_path = args.config.resolve()
    if r6.file_sha256(config_path) != args.config_sha256:
        raise ValueError("RSGPT R7 Calibration config SHA-256 mismatch")
    config = json.loads(config_path.read_text())
    if config.get("state") != "REGISTERED_CALIBRATION_ONLY":
        raise PermissionError("RSGPT R7 runner accepts only registered Calibration configs")
    if config.get("sealed_test_allowed") is not False:
        raise PermissionError("RSGPT R7 runner refuses a Test-authorizing config")

    runner_path = Path(__file__).resolve()
    if r6.file_sha256(runner_path) != config["implementation"]["runner_sha256"]:
        raise ValueError("RSGPT R7 Calibration runner drifted from its registration")

    parent_path = r6.resolve(config["parent_training"]["config_path"])
    if r6.file_sha256(parent_path) != config["parent_training"]["config_sha256"]:
        raise ValueError("RSGPT R6 parent training config drifted")
    parent = json.loads(parent_path.read_text())

    checkpoint = r6.resolve(config["checkpoint"]["path"])
    adapter_path = checkpoint / "adapter_state.pt"
    if r6.file_sha256(adapter_path) != config["checkpoint"]["adapter_state_sha256"]:
        raise ValueError("RSGPT frozen adapter drifted")
    training_report = r6.resolve(config["checkpoint"]["training_report"])
    if r6.file_sha256(training_report) != config["checkpoint"]["training_report_sha256"]:
        raise ValueError("RSGPT training completion report drifted")
    return config, parent


def load_existing_predictions(path: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    existing = [json.loads(line) for line in path.read_text().splitlines() if line]
    if len(existing) > len(rows):
        raise ValueError("RSGPT R7 prediction file is longer than the registered partition")
    for index, prediction in enumerate(existing):
        expected_id = f"{rows[index]['dataset']}:{rows[index]['sample_id']}"
        if prediction.get("sample_id") != expected_id:
            raise ValueError("RSGPT R7 Calibration resume identity drift")
    return existing


def run_calibration(
    config: dict[str, Any],
    parent: dict[str, Any],
    output_dir: Path,
    *,
    limit: Optional[int],
) -> dict[str, Any]:
    all_rows = r6.load_rows(parent["data"]["calibration"])
    all_rows.sort(key=lambda row: (str(row["dataset"]), str(row["sample_id"])))
    if limit is not None:
        if limit <= 0:
            raise ValueError("RSGPT R7 Calibration limit must be positive")
        rows = all_rows[:limit]
    else:
        rows = all_rows

    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "predictions.jsonl"
    existing = load_existing_predictions(prediction_path, rows)

    checkpoint = r6.resolve(config["checkpoint"]["path"])
    model, processor = r6.load_model(parent, adapter_path=checkpoint)
    compute_dtype = r6.configure_compute_dtype(model, parent)
    # Training enables gradient checkpointing to fit Vicuna-13B on one A40.
    # Calibration must reverse it so generation advances with a KV cache.
    configure_cached_generation(model)

    for index in range(len(existing), len(rows)):
        row = rows[index]
        with Image.open(row["image_path"]) as image:
            image_tensor = processor(image.convert("RGB")).unsqueeze(0).to("cuda")
        max_new_tokens = r6.FORMAT_MAX_NEW_TOKENS[str(row["answer_mode"])]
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
        r6.append_jsonl(
            prediction_path,
            {
                "sample_id": f"{row['dataset']}:{row['sample_id']}",
                "dataset": row["dataset"],
                "model_id": parent["model"]["model_id"],
                "prediction": prediction,
            },
        )
        if (index + 1) % 25 == 0 or index + 1 == len(rows):
            print(f"rsgpt_track_b_r7_calibration={index + 1}/{len(rows)}", flush=True)

    report = {
        "schema_version": 1,
        "status": "CALIBRATION_PREDICTIONS_COMPLETE" if limit is None else "CALIBRATION_SMOKE_COMPLETE",
        "scope": "RSGPT reproduction Track B R7 cached-generation Calibration repair",
        "sample_count": len(rows),
        "registered_sample_count": len(all_rows),
        "predictions": str(prediction_path.resolve()),
        "predictions_sha256": r6.file_sha256(prediction_path),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_adapter_sha256": config["checkpoint"]["adapter_state_sha256"],
        "compute_dtype": compute_dtype,
        "generation_cache_enabled": True,
        "gradient_checkpointing_enabled": False,
        "model_parameter_updates": 0,
        "sealed_test_forward_count": 0,
        "eligible_for_formal_result": False,
    }
    r6.atomic_json(output_dir / "calibration_report.json", report)
    return report


def main() -> None:
    args = parse_args()
    config, parent = load_registered_config(args)
    output_dir = args.output_dir.resolve()
    registered_output = r6.resolve(config["outputs"]["calibration"])
    registered_smoke = r6.resolve(config["outputs"]["smoke"])
    expected_output = registered_smoke if args.limit is not None else registered_output
    if output_dir != expected_output:
        raise ValueError(f"RSGPT R7 output is not registered: {output_dir}")
    result = run_calibration(config, parent, output_dir, limit=args.limit)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
