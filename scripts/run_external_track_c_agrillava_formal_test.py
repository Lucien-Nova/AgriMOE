#!/usr/bin/env python3
"""Run the pre-registered Agri-LLaVA three-seed retained Test."""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from scripts.external_compound_identity import for_scoring_rows


ROOT = Path(__file__).resolve().parents[1]
STATE = "EXTERNAL_TRACK_C_AGRILLAVA_TEST_AUTHORIZED"
MODEL_ID = "agrillava_reproduction_decontaminated"
SEEDS = (20260911, 20260912, 20260913)


def digest(path: str | Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def checked(entry: dict[str, Any]) -> Path:
    path = resolve(entry["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    if digest(path) != entry["sha256"]:
        raise ValueError(f"registered artifact changed: {path}")
    return path


def load_registration(path: Path, expected_sha256: str) -> dict[str, Any]:
    path = path.resolve()
    if digest(path) != expected_sha256:
        raise ValueError("Agri-LLaVA Test registration SHA-256 mismatch")
    config = json.loads(path.read_text())
    if config.get("state") != STATE:
        raise PermissionError("Agri-LLaVA formal Test is not authorized")
    if config.get("test_allowed") is not True or config.get("holdout_allowed") is not False:
        raise PermissionError("invalid Test/Holdout boundary")
    if config.get("model_id") != MODEL_ID:
        raise ValueError("registered Test model changed")
    if tuple(config.get("formal_seeds", ())) != SEEDS:
        raise ValueError("registered formal seeds changed")
    if int(config.get("sample_count", -1)) != sum(
        int(entry["records"]) for entry in config.get("manifests", ())
    ):
        raise ValueError("registered Test sample count is inconsistent")
    if set(map(int, config.get("outputs", {}))) != set(SEEDS):
        raise ValueError("registered Test outputs do not cover the three seeds")
    if set(map(int, config.get("gpu_lanes", {}))) != set(SEEDS):
        raise ValueError("registered GPU lanes do not cover the three seeds")
    for entry in config.get("implementation", ()):
        checked(entry)
    if checked(config["training_lock"]) != resolve(
        "configs/formal_comparisons/stage2/external_extended_formal_training_lock_v1.json"
    ):
        raise ValueError("Agri-LLaVA Test references another training lock")
    for entry in config.get("contracts", ()):
        checked(entry)
    return config


def job_for(config: dict[str, Any], seed: int) -> dict[str, Any]:
    if seed not in SEEDS:
        raise ValueError(f"unregistered Agri-LLaVA formal seed: {seed}")
    training = resolve(config["training_outputs"][str(seed)])
    output = resolve(config["outputs"][str(seed)])
    expected_training = resolve(
        f"outputs/formal_comparisons_v1/track_c_formal/agrillava_reproduction_decontaminated_formal_seed{seed}_v1"
    )
    expected_output = resolve(
        f"outputs/external_track_c_agrillava_formal_test_v1/seed_{seed}"
    )
    if training != expected_training or output != expected_output:
        raise ValueError("Agri-LLaVA formal job path changed")
    return {
        "seed": seed,
        "training": training,
        "output": output,
        "gpu": config["gpu_lanes"][str(seed)],
    }


def grid_view(sample: Any, directory: Path) -> tuple[Any, str | None]:
    from PIL import Image, ImageDraw, ImageOps

    if len(sample.image_paths) <= 1:
        return sample, None
    if len(sample.image_labels) != len(sample.image_paths):
        raise ValueError("multi-image labels missing")
    columns = math.ceil(math.sqrt(len(sample.image_paths)))
    rows = math.ceil(len(sample.image_paths) / columns)
    canvas = Image.new("RGB", (columns * 336, rows * 368), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (path, label) in enumerate(zip(sample.image_paths, sample.image_labels)):
        left, top = (index % columns) * 336, (index // columns) * 368
        with Image.open(path) as image:
            tile = ImageOps.contain(image.convert("RGB"), (336, 336))
        canvas.paste(tile, (left + (336 - tile.width) // 2, top + 32))
        draw.text((left + 8, top + 8), label, fill="black")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (hashlib.sha256(sample.sample_id.encode()).hexdigest() + ".png")
    canvas.save(path)
    return dataclasses.replace(sample, image_paths=(path,)), digest(path)


def validate_samples(samples: list[Any], expected_count: int) -> None:
    identities = {(sample.dataset, sample.split, sample.question_id) for sample in samples}
    if len(samples) != expected_count or len(identities) != len(samples):
        raise ValueError("Test count or question uniqueness changed")


def score_complete(rows: list[dict[str, Any]], scorer: Any) -> dict[str, Any]:
    """Score ordered copies using the source-unique compound question identity."""
    scoring_rows = for_scoring_rows(rows)
    metrics = {
        key: value for key, value in scorer(scoring_rows).items() if key != "per_sample"
    }
    metrics["by_dataset"] = {}
    for dataset_name in sorted({row["dataset"] for row in scoring_rows}):
        scored = scorer(
            [row for row in scoring_rows if row["dataset"] == dataset_name]
        )
        metrics["by_dataset"][dataset_name] = {
            key: value for key, value in scored.items() if key != "per_sample"
        }
    return metrics


def load_training(config: dict[str, Any], job: dict[str, Any]) -> tuple[dict[str, Any], dict]:
    from scripts import run_external_extended_formal_train as training

    lock_path = checked(config["training_lock"])
    lock, lock_sha = training.load_training_lock(
        lock_path, config["training_lock"]["sha256"]
    )
    recipe = training.validate_run_request(lock, MODEL_ID, job["seed"], job["training"])
    summary = training.validate_completion_summary(
        lock=lock,
        lock_sha=lock_sha,
        lock_path=lock_path,
        recipe=recipe,
        model_id=MODEL_ID,
        seed=job["seed"],
        output_dir=job["training"],
    )
    from scripts import run_external_vlm_unified as unified

    _, model_config = unified.checked_json(summary["base_config"])
    unified.verify_prompt_contract(model_config)
    unified.verify_implementation(model_config)
    if unified.verify_family_identity(model_config) is not None:
        raise ValueError("Agri-LLaVA unexpectedly resolved a parent Track B model")
    return summary, model_config


def run(config: dict[str, Any], config_sha256: str, job: dict[str, Any]) -> None:
    from agrimoe.data.formal import RetainedEvaluationDataset
    from agrimoe.evaluation.formal_runner import (
        _append_jsonl,
        _atomic_json,
        _prediction_row,
        _read_resume_rows,
        from_retained_sample,
        image_layout_text,
        inference_view,
    )
    from agrimoe.evaluation.formal_vlm import build_formal_prompt, score_prediction_rows
    from agrimoe.models.formal_vlm.domain_llava import DomainLlavaFormalAdapter
    from scripts import run_external_vlm_unified as unified

    lane = job["gpu"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != lane["gpu_uuid"]:
        raise PermissionError("the Agri-LLaVA seed is not on its registered GPU UUID")
    summary, model_config = load_training(config, job)
    output = job["output"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary_path = job["training"] / "formal_training_summary.json"
        identity = {
            "registration_sha256": config_sha256,
            "model_id": MODEL_ID,
            "seed": job["seed"],
            "training_summary_sha256": digest(summary_path),
            "gpu_uuid": lane["gpu_uuid"],
        }
        identity_path = output / "execution_identity.json"
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError("resume execution identity changed")
        elif (output / "predictions.jsonl").exists():
            raise ValueError("predictions exist without an execution identity")
        else:
            _atomic_json(identity_path, identity)

        raw_path = output / "predictions.jsonl"
        report_path = output / "formal_test_summary.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if report.get("identity") != identity or report.get(
                "predictions_sha256"
            ) != digest(raw_path):
                raise ValueError("completed Agri-LLaVA report identity changed")
            print(f"Already complete: agrillava_{job['seed']}", flush=True)
            return

        samples = []
        for entry in config["manifests"]:
            manifest = checked(entry)
            dataset = RetainedEvaluationDataset(
                manifest,
                expected_manifest_sha256=entry["sha256"],
                verify_image_hashes=True,
            )
            if len(dataset) != int(entry["records"]):
                raise ValueError(f"manifest count changed: {entry['name']}")
            samples.extend(from_retained_sample(sample) for sample in dataset)
            print(f"Verified {entry['name']}: {len(dataset)}", flush=True)
        validate_samples(samples, int(config["sample_count"]))
        rows = _read_resume_rows(raw_path, samples, MODEL_ID)

        model = model_config["model"]
        base_model_path = model.get("base_model_path")
        adapter = DomainLlavaFormalAdapter(
            model["loader_kind"],
            unified.resolve(model["path"]),
            source_root=unified.resolve(model["source_root"]),
            vision_tower_path=unified.resolve(model["vision_tower_path"]),
            base_model_path=(
                unified.resolve(base_model_path) if base_model_path else None
            ),
            model_id=MODEL_ID,
            adapter_path=Path(summary["checkpoint"]["path"]),
        )
        for position in range(len(rows), len(samples)):
            sample = samples[position]
            prompt = build_formal_prompt(
                sample.question,
                answer_mode=sample.answer_mode,
                options=sample.options,
                valid_letters=sample.valid_letters,
                image_layout=image_layout_text(sample),
            )
            view = inference_view(sample)
            view, grid_sha = grid_view(view, output / "grids")
            prediction = adapter.generate(view, prompt)
            row = _prediction_row(sample, prediction, model_id=MODEL_ID)
            row["grid_sha256"] = grid_sha
            _append_jsonl(raw_path, row)
            rows.append(row)
            if len(rows) % 25 == 0 or len(rows) == len(samples):
                _atomic_json(
                    output / "status.json",
                    {
                        "status": "RUNNING",
                        "identity": identity,
                        "completed_predictions": len(rows),
                        "total_predictions": len(samples),
                        "parameter_updates": 0,
                    },
                )
                print(
                    f"agrillava_{job['seed']} evaluated={len(rows)}/{len(samples)}",
                    flush=True,
                )

        metrics = score_complete(rows, score_prediction_rows)
        prediction_sha256 = digest(raw_path)
        _atomic_json(
            report_path,
            {
                "status": "EXTERNAL_TRACK_C_RETAINED_COMPLETED",
                "identity": identity,
                "model_id": MODEL_ID,
                "seed": job["seed"],
                "sample_count": len(rows),
                "metrics": metrics,
                "predictions_sha256": prediction_sha256,
                "policy_audit": {
                    "optimizer_steps": 0,
                    "parameter_updates": 0,
                    "test_based_selection": False,
                    "holdout_used": False,
                    "scoring_identity": ["dataset", "split", "question_id"],
                    "prediction_bytes_changed_for_scoring": False,
                },
            },
        )
        _atomic_json(
            output / "completion.json",
            {
                "status": "COMPLETED",
                "model_id": MODEL_ID,
                "seed": job["seed"],
                "sample_count": len(rows),
                "formal_summary_sha256": digest(report_path),
                "predictions_sha256": prediction_sha256,
                "parameter_updates": 0,
            },
        )
        print(f"COMPLETED agrillava_{job['seed']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = load_registration(args.config, args.sha256)
    job = job_for(config, args.seed)
    summary, _ = load_training(config, job)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "model_id": MODEL_ID,
                    "seed": args.seed,
                    "checkpoint": summary["checkpoint"]["path"],
                    "test_sample_count": config["sample_count"],
                },
                indent=2,
            ),
            flush=True,
        )
        return
    run(config, args.sha256, job)


if __name__ == "__main__":
    main()
