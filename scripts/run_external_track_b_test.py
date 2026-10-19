"""Execute only explicitly locked external Track B Retained Test jobs."""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(entry):
    path = ROOT / entry["path"]
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Artifact hash mismatch: {path}")
    return path


def load_lock(path, expected):
    if digest(path) != expected:
        raise ValueError("Execution lock hash mismatch")
    lock = json.loads(path.read_text())
    if lock.get("state") != "EXTERNAL_TRACK_B_TEST_AUTHORIZED":
        raise PermissionError("Test not authorized")
    if lock.get("test_allowed") is not True or lock.get("holdout_allowed") is not False:
        raise PermissionError("Invalid data boundary")
    for entry in lock["implementation"]:
        checked(entry)
    for entry in lock["contracts"]:
        checked(entry)
    return lock


def grid_view(sample, directory):
    from PIL import Image, ImageDraw, ImageOps

    if len(sample.image_paths) <= 1:
        return sample, None
    if len(sample.image_labels) != len(sample.image_paths):
        raise ValueError("Multi-image labels missing")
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


def validate_sample_identity(samples, expected_count):
    identities = {(sample.dataset, sample.split, sample.question_id) for sample in samples}
    if len(samples) != expected_count or len(identities) != len(samples):
        raise ValueError("Test count or question uniqueness mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    lock = load_lock(args.lock, args.sha256)
    job = lock["jobs"][args.job]
    summary = json.loads(checked(job["training_summary"]).read_text())
    for name, identity in summary["checkpoint"]["files"].items():
        checked({"path": str(Path(summary["checkpoint"]["path"]) / name), **identity})
    from scripts.run_track_b_external_formal_train import (
        load_training_lock,
        validate_completion_summary,
    )

    training_path = checked(lock["training_lock"])
    training, training_sha = load_training_lock(training_path, lock["training_lock"]["sha256"])
    validate_completion_summary(
        lock=training,
        lock_sha=training_sha,
        lock_path=training_path,
        recipe=training["recipes"][job["model_id"]],
        model_id=job["model_id"],
        seed=job["seed"],
        output_dir=Path(summary["trainer_state"]["path"]).parent,
    )
    config = json.loads(checked(summary["base_config"]).read_text())
    if job["model_id"] == "qwen2_5_vl_3b_instruct":
        from scripts import run_track_b_qwen_unified as base
    else:
        from scripts import run_track_b_llava_unified as base
    base.verify_implementation(config)
    base.verify_model_identity(config)
    if args.validate_only:
        print(f"PASS {args.job}", flush=True)
        return

    output = ROOT / job["output"]
    output.mkdir(parents=True, exist_ok=True)
    guard = (output / "execution.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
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

    identity = {
        "lock_sha256": args.sha256,
        "job": args.job,
        "training_summary_sha256": job["training_summary"]["sha256"],
    }
    identity_path = output / "execution_identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("Resume execution identity mismatch")
    elif (output / "predictions.jsonl").exists():
        raise ValueError("Predictions exist without execution identity")
    else:
        _atomic_json(identity_path, identity)
    report_path = output / "formal_test_summary.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["identity"] != identity or report["predictions_sha256"] != digest(
            output / "predictions.jsonl"
        ):
            raise ValueError("Completed report identity mismatch")
        print(f"Already complete: {args.job}", flush=True)
        return
    samples = []
    for entry in lock["manifests"]:
        dataset = RetainedEvaluationDataset(
            checked(entry),
            expected_manifest_sha256=entry["sha256"],
            verify_image_hashes=True,
        )
        if len(dataset) != entry["records"]:
            raise ValueError("Manifest count mismatch")
        samples.extend(from_retained_sample(sample) for sample in dataset)
        print(f"Verified {entry['name']}: {len(dataset)}", flush=True)
    validate_sample_identity(samples, lock["sample_count"])
    raw_path = output / "predictions.jsonl"
    rows = _read_resume_rows(raw_path, samples, job["model_id"])
    model = config["model"]
    checkpoint = Path(summary["checkpoint"]["path"])
    if job["model_id"] == "qwen2_5_vl_3b_instruct":
        from agrimoe.models.formal_vlm.qwen import Qwen25VLFormalAdapter

        adapter = Qwen25VLFormalAdapter(
            ROOT / model["path"],
            adapter_path=checkpoint,
            min_pixels=model["min_pixels"],
            max_pixels=model["max_pixels"],
        )
    else:
        from agrimoe.models.formal_vlm.llava import Llava15FormalAdapter

        adapter = Llava15FormalAdapter(
            ROOT / model["path"],
            source_root=ROOT / model["source_root"],
            vision_tower_path=ROOT / model["vision_tower_path"],
            adapter_path=checkpoint,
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
        grid_sha = None
        if not adapter.native_multi_image:
            view, grid_sha = grid_view(view, output / "grids")
        prediction = adapter.generate(view, prompt)
        row = _prediction_row(sample, prediction, model_id=job["model_id"])
        row["grid_sha256"] = grid_sha
        _append_jsonl(raw_path, row)
        rows.append(row)
        if len(rows) % 25 == 0:
            print(f"{args.job} evaluated={len(rows)}/{len(samples)}", flush=True)
    metrics = {
        key: value for key, value in score_prediction_rows(rows).items() if key != "per_sample"
    }
    metrics["by_dataset"] = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        scored = score_prediction_rows([row for row in rows if row["dataset"] == dataset])
        metrics["by_dataset"][dataset] = {
            key: value for key, value in scored.items() if key != "per_sample"
        }
    _atomic_json(
        report_path,
        {
            "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
            "identity": identity,
            "model_id": job["model_id"],
            "seed": job["seed"],
            "sample_count": len(rows),
            "metrics": metrics,
            "predictions_sha256": digest(raw_path),
            "policy_audit": {
                "optimizer_steps": 0,
                "parameter_updates": 0,
                "test_based_selection": False,
                "holdout_used": False,
            },
        },
    )
    print(f"COMPLETED {args.job}", flush=True)


if __name__ == "__main__":
    main()
