"""Finalize frozen LLaVA seed11 predictions with collision-free scoring identities."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

from scripts.external_compound_identity import for_scoring_rows
from scripts import run_external_track_b_test as original

ROOT = Path(__file__).resolve().parents[1]
SOURCE_LOCK = ROOT / "configs/formal_comparisons/stage2/track_abc_final_execution_lock_r2.json"
SOURCE_SHA = "a22c3d065299f8ccdfe31426c7503934afc22e8e7ae97e80d3cb591da31d33d8"
JOB = "llava_20260911"
MODEL_ID = "llava_v1_5_7b"
TOTAL = 188743
FIXED = {
    "status": "EXTERNAL_LLAVA_SEED11_COMPOUND_AGGREGATION_REGISTERED",
    "job": JOB,
    "sample_count": TOTAL,
    "test_allowed": True,
    "holdout_allowed": False,
    "new_prediction_requests": 0,
    "new_model_forwards": 0,
    "parameter_updates": 0,
    "prediction_bytes_changed": 0,
    "scoring_identity": ["dataset", "split", "question_id"],
    "scorer_change": "none; sample_id replaced only in temporary scoring copies",
    "automatic_gpu_launch": False,
    "test_based_selection": False,
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(entry: dict) -> Path:
    path = Path(entry["path"])
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file() or digest(path) != entry["sha256"]:
        raise ValueError(f"Artifact hash mismatch: {path}")
    return path


def require_fields(value: dict, expected: dict, label: str) -> None:
    for key, wanted in expected.items():
        if type(value.get(key)) is not type(wanted) or value.get(key) != wanted:
            raise ValueError(f"{label} changed: {key}")


def load_registration(path: Path, expected_sha: str) -> tuple[dict, dict]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("Aggregation requires CPU-only visibility")
    if digest(path) != expected_sha:
        raise ValueError("Aggregation registration hash mismatch")
    config = json.loads(path.read_text())
    require_fields(config, FIXED, "Fixed CPU aggregation scope")
    if (
        checked(config["source_lock"]).resolve() != SOURCE_LOCK
        or config["source_lock"]["sha256"] != SOURCE_SHA
    ):
        raise ValueError("Only the frozen r2 Test execution lock is permitted")
    source = original.load_lock(SOURCE_LOCK, SOURCE_SHA)
    job = source["jobs"][JOB]
    require_fields(job, {"model_id": MODEL_ID, "seed": 20260911}, "Frozen LLaVA job")
    output = ROOT / job["output"]
    predictions = checked(config["predictions"])
    if predictions.resolve() != (output / "predictions.jsonl").resolve():
        raise ValueError("Prediction path differs from the frozen job output")
    if predictions.stat().st_size != config["predictions_bytes"]:
        raise ValueError("Prediction byte count changed")
    identity_path = checked(config["execution_identity"])
    if identity_path.resolve() != (output / "execution_identity.json").resolve():
        raise ValueError("Execution identity path differs from the frozen job output")
    identity = {
        "lock_sha256": SOURCE_SHA,
        "job": JOB,
        "training_summary_sha256": job["training_summary"]["sha256"],
    }
    if json.loads(identity_path.read_text()) != identity:
        raise ValueError("Frozen inference execution identity changed")
    required = {
        ROOT / "scripts/finalize_external_llava_seed11_compound_cpu_v1.py",
        ROOT / "scripts/external_compound_identity.py",
        ROOT / "tests/test_external_llava_seed11_compound_finalize_v1.py",
    }
    actual = [checked(entry).resolve() for entry in config["implementation"]]
    if len(actual) != len(required) or set(actual) != required:
        raise ValueError("Exact aggregation implementation closure required")
    evidence = ROOT / config["evidence_output"]
    if evidence.resolve() != ROOT / "outputs/external_llava_seed11_compound_finalize_20260914_v1":
        raise ValueError("Evidence output path changed")
    return config, source


def verify_training(source: dict) -> None:
    from scripts import run_track_b_llava_unified as base
    from scripts.run_track_b_external_formal_train import (
        load_training_lock,
        validate_completion_summary,
    )

    job = source["jobs"][JOB]
    summary = json.loads(checked(job["training_summary"]).read_text())
    for name, identity in summary["checkpoint"]["files"].items():
        checked({"path": str(Path(summary["checkpoint"]["path"]) / name), **identity})
    training_path = checked(source["training_lock"])
    training, training_sha = load_training_lock(
        training_path, source["training_lock"]["sha256"]
    )
    validate_completion_summary(
        lock=training,
        lock_sha=training_sha,
        lock_path=training_path,
        recipe=training["recipes"][MODEL_ID],
        model_id=MODEL_ID,
        seed=job["seed"],
        output_dir=Path(summary["trainer_state"]["path"]).parent,
    )
    model_config = json.loads(checked(summary["base_config"]).read_text())
    base.verify_implementation(model_config)
    base.verify_model_identity(model_config)


def load_samples(source: dict) -> list:
    from agrimoe.data.formal import RetainedEvaluationDataset
    from agrimoe.evaluation.formal_runner import from_retained_sample

    samples = []
    for entry in source["manifests"]:
        dataset = RetainedEvaluationDataset(
            checked(entry),
            expected_manifest_sha256=entry["sha256"],
            verify_image_hashes=True,
        )
        if len(dataset) != entry["records"]:
            raise ValueError("Manifest count mismatch")
        samples.extend(from_retained_sample(sample) for sample in dataset)
        print(f"Verified {entry['name']}: {len(dataset)}", flush=True)
    original.validate_sample_identity(samples, TOTAL)
    return samples


def read_rows(path: Path, samples: list) -> list[dict]:
    rows = []
    with path.open() as stream:
        for position, line in enumerate(stream):
            if position >= len(samples) or not line.endswith("\n") or not line.strip():
                raise ValueError("Blank, partial, or extra prediction row")
            row = json.loads(line)
            sample = samples[position]
            expected = {
                "sample_id": sample.sample_id,
                "question_id": sample.question_id,
                "dataset": sample.dataset,
                "split": sample.split,
                "task_category": sample.task_category,
                "question": sample.question,
                "reference": sample.reference,
                "image_paths": [str(value) for value in sample.image_paths],
                "answer_mode": sample.answer_mode,
                "options": list(sample.options),
                "valid_letters": list(sample.valid_letters),
                "image_labels": list(sample.image_labels),
                "model_id": MODEL_ID,
            }
            require_fields(row, expected, f"Prediction row {position}")
            if type(row.get("prediction")) is not str:
                raise ValueError(f"Prediction row {position} has invalid prediction")
            rows.append(row)
    if len(rows) != TOTAL:
        raise ValueError("Only the complete frozen prediction cohort can be summarized")
    return rows


def identity_audit(rows: list[dict], scored: list[dict]) -> dict:
    if len(rows) != TOTAL or len(scored) != TOTAL:
        raise ValueError("Only the complete cohort can be audited")
    mapping = hashlib.sha256()
    seen = set()
    for position, (source, temporary) in enumerate(zip(rows, scored)):
        if source.keys() != temporary.keys() or any(
            source[key] != temporary[key] for key in source if key != "sample_id"
        ):
            raise ValueError("Temporary scoring copy changed a non-identity field")
        if temporary["sample_id"] in seen:
            raise ValueError("Duplicate compound scoring identity")
        seen.add(temporary["sample_id"])
        mapping.update(
            (
                json.dumps(
                    {
                        "position": position,
                        "source_sample_id": source["sample_id"],
                        "scoring_sample_id": temporary["sample_id"],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            ).encode()
        )
    return {
        "sample_count": len(rows),
        "compound_unique_count": len(seen),
        "source_sample_id_unique_count": len({row["sample_id"] for row in rows}),
        "identity_mapping_sha256": mapping.hexdigest(),
        "source_order_preserved": True,
        "only_scoring_copy_sample_id_changed": True,
        "scorer_numeric_and_task_grouping_unchanged": True,
    }


def score_complete(rows: list[dict], scorer) -> dict:
    metrics = {key: value for key, value in scorer(rows).items() if key != "per_sample"}
    metrics["by_dataset"] = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        result = scorer([row for row in rows if row["dataset"] == dataset])
        metrics["by_dataset"][dataset] = {
            key: value for key, value in result.items() if key != "per_sample"
        }
    return metrics


def atomic_new_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".compound_cpu.tmp")
    if path.exists() or temporary.exists():
        raise FileExistsError(f"Refusing to replace existing aggregation artifact: {path}")
    with temporary.open("x") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    config, source = load_registration(args.config, args.sha256)
    output = ROOT / source["jobs"][JOB]["output"]
    evidence = ROOT / config["evidence_output"]
    if evidence.exists() or (output / "formal_test_summary.json").exists():
        raise FileExistsError("Aggregation output already exists")
    from agrimoe.evaluation.formal_runner import _atomic_json
    from agrimoe.evaluation.formal_vlm import score_prediction_rows

    with (output / "execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_training(source)
        samples = load_samples(source)
        rows = read_rows(checked(config["predictions"]), samples)
        del samples
        scoring_rows = for_scoring_rows(rows)
        audit = identity_audit(rows, scoring_rows)
        print("Integrity verified; scoring without printing Test metrics", flush=True)
        metrics = score_complete(scoring_rows, score_prediction_rows)
        load_registration(args.config, args.sha256)
        identity = json.loads(checked(config["execution_identity"]).read_text())
        report = {
            "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
            "identity": identity,
            "model_id": MODEL_ID,
            "seed": 20260911,
            "sample_count": TOTAL,
            "metrics": metrics,
            "predictions_sha256": config["predictions"]["sha256"],
            "policy_audit": {
                "optimizer_steps": 0,
                "parameter_updates": 0,
                "test_based_selection": False,
                "holdout_used": False,
            },
            "aggregation_repair": {
                "config_sha256": args.sha256,
                "scoring_identity": FIXED["scoring_identity"],
                "new_prediction_requests": 0,
                "new_model_forwards": 0,
                "parameter_updates": 0,
                "prediction_bytes_changed": 0,
                **audit,
            },
        }
        evidence.mkdir(parents=True, exist_ok=False)
        _atomic_json(evidence / "identity_audit.json", audit)
        atomic_new_json(output / "formal_test_summary.json", report)
        _atomic_json(
            evidence / "completion.json",
            {
                "status": "COMPLETED",
                "config_sha256": args.sha256,
                "job": JOB,
                "sample_count": TOTAL,
                "formal_summary": {
                    "path": str(output / "formal_test_summary.json"),
                    "sha256": digest(output / "formal_test_summary.json"),
                },
                "identity_audit_sha256": digest(evidence / "identity_audit.json"),
                "predictions_sha256": config["predictions"]["sha256"],
                "new_model_forwards": 0,
                "new_prediction_requests": 0,
                "parameter_updates": 0,
                "test_based_selection": False,
            },
        )
    print(f"COMPLETED CPU aggregation: {JOB}; {TOTAL} unchanged predictions", flush=True)


if __name__ == "__main__":
    main()
