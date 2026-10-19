#!/usr/bin/env python3
"""Disjoint GPU2/GPU5 RSGPT Test continuation and CPU atomic merge."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

from scripts import resume_rsgpt_single_run_gpu2 as parent
from scripts import run_external_single_run_formal_test as runner

ROOT = Path(__file__).resolve().parents[1]
GPU2 = parent.GPU2_UUID
GPU5 = "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82"
MODEL_ID = parent.MODEL_ID
STATUS = "RSGPT_GPU25_DISJOINT_PARALLEL_REGISTERED"


def validate_config(config: dict, script: Path) -> None:
    fixed = {
        "status": STATUS,
        "test_allowed": True,
        "holdout_allowed": False,
        "model_id": MODEL_ID,
        "gpu2_uuid": GPU2,
        "gpu5_uuid": GPU5,
        "total_count": 188743,
        "frozen_prefix_count": 53061,
        "split_count": 120902,
    }
    if any(config.get(key) != value for key, value in fixed.items()):
        raise PermissionError("RSGPT GPU2/GPU5 split contract differs")
    if config.get("implementation") != {
        "path": "scripts/run_rsgpt_parallel_gpu25.py",
        "sha256": runner.digest(script),
    }:
        raise PermissionError("RSGPT GPU2/GPU5 implementation identity differs")
    left = config["split_count"] - config["frozen_prefix_count"]
    right = config["total_count"] - config["split_count"]
    if left != right or left <= 0:
        raise ValueError("RSGPT remaining ranges are not equal and positive")


def load_identity(config: dict):
    lock, lock_sha = parent.verify_lock(config)
    job = lock["jobs"][MODEL_ID]
    records = runner.load_test_job(lock)["records"]
    if len(records) != config["total_count"]:
        raise ValueError("Frozen Test job size changed")
    return lock, lock_sha, job, records


def validate_range_rows(
    rows: list[dict],
    records: list[dict],
    start: int,
    checkpoint_sha256: str,
) -> None:
    if start < 0 or start + len(rows) > len(records):
        raise ValueError("RSGPT range output exceeds frozen Test job")
    for offset, row in enumerate(rows):
        expected = records[start + offset]
        identity = tuple(str(row.get(key, "")) for key in ("dataset", "split", "question_id"))
        registered = tuple(str(expected[key]) for key in ("dataset", "split", "question_id"))
        if identity != registered:
            raise ValueError(f"RSGPT shard identity drift at offset {offset}")
        if row.get("model_id") != MODEL_ID:
            raise ValueError("RSGPT shard model identity drift")
        if row.get("checkpoint_sha256") != checkpoint_sha256:
            raise ValueError("RSGPT shard checkpoint identity drift")
        if "reference" in row or "answer" in row:
            raise PermissionError("RSGPT shard contains reference data")


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_gpu2(config: dict, lock: dict, lock_sha: str) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU2:
        raise PermissionError("RSGPT head shard is GPU2-only")
    output = runner.resolve(lock["jobs"][MODEL_ID]["output"])
    raw = output / "predictions.jsonl"
    records = runner.load_test_job(lock)["records"]
    rows = read_jsonl(raw)
    if len(rows) != config["frozen_prefix_count"]:
        raise ValueError(f"GPU2 start prefix differs: {len(rows)}")
    validate_range_rows(rows, records, 0, lock["jobs"][MODEL_ID]["checkpoint_artifact"]["sha256"])
    print(f"RSGPT_GPU2_HEAD {len(rows)}->{config['split_count']}", flush=True)
    runner.run_job(
        lock,
        lock_sha,
        MODEL_ID,
        stop_after=config["split_count"],
    )
    rows = read_jsonl(raw)
    if len(rows) != config["split_count"]:
        raise RuntimeError("GPU2 head shard did not reach exact split")
    validate_range_rows(rows, records, 0, lock["jobs"][MODEL_ID]["checkpoint_artifact"]["sha256"])
    runner.atomic_json(
        output / "parallel_gpu2_head_complete_20261006_v1.json",
        {
            "status": "RSGPT_GPU2_HEAD_COMPLETE",
            "config_sha256": config["config_sha256"],
            "row_count": len(rows),
            "predictions_sha256": runner.digest(raw),
            "parameter_updates": 0,
        },
    )


def run_gpu5(config: dict, lock: dict, job: dict, records: list[dict]) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU5:
        raise PermissionError("RSGPT tail shard is GPU5-only")
    start, end = config["split_count"], config["total_count"]
    out = ROOT / config["tail_output"]
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "predictions_tail.jsonl"
    identity = {
        "config_sha256": config["config_sha256"],
        "model_id": MODEL_ID,
        "checkpoint_sha256": job["checkpoint_artifact"]["sha256"],
        "start": start,
        "end": end,
    }
    marker = out / "identity.json"
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            raise ValueError("RSGPT GPU5 tail identity changed")
    elif raw.exists():
        raise ValueError("RSGPT GPU5 tail exists without identity")
    else:
        runner.atomic_json(marker, identity)
    with (out / "execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = read_jsonl(raw)
        validate_range_rows(rows, records, start, job["checkpoint_artifact"]["sha256"])
        predictor, native_multi_image = runner.load_predictor(job)
        print(f"RSGPT_GPU5_TAIL {start + len(rows)}->{end}", flush=True)
        for position in range(start + len(rows), end):
            record = records[position]
            if native_multi_image:
                paths = [Path(path) for path in record["image_paths"]]
                grid_sha = None
            else:
                paths, grid_sha = runner.grid_image(record, out / "grids")
            prediction = predictor(record, paths)
            row = {
                "sample_id": record["sample_id"],
                "question_id": record["question_id"],
                "dataset": record["dataset"],
                "split": record["split"],
                "task_category": record["task_category"],
                "answer_mode": record["answer_mode"],
                "prediction": str(prediction).strip(),
                "model_id": MODEL_ID,
                "checkpoint_sha256": job["checkpoint_artifact"]["sha256"],
                "grid_sha256": grid_sha,
            }
            runner.append_jsonl(raw, row)
            rows.append(row)
            if len(rows) % 25 == 0 or position + 1 == end:
                runner.atomic_json(
                    out / "status.json",
                    {
                        "status": "RUNNING",
                        "completed": len(rows),
                        "total": end - start,
                        "absolute_position": position + 1,
                    },
                )
                print(f"rsgpt_gpu5_tail evaluated={position + 1}/{end}", flush=True)
        validate_range_rows(rows, records, start, job["checkpoint_artifact"]["sha256"])
        runner.atomic_json(
            out / "completion.json",
            {
                "status": "RSGPT_GPU5_TAIL_COMPLETE",
                "config_sha256": config["config_sha256"],
                "row_count": len(rows),
                "predictions_sha256": runner.digest(raw),
                "parameter_updates": 0,
            },
        )


def merge(config: dict, lock: dict, lock_sha: str, job: dict, records: list[dict]) -> None:
    main_out = runner.resolve(job["output"])
    raw = main_out / "predictions.jsonl"
    head_marker = main_out / "parallel_gpu2_head_complete_20261006_v1.json"
    tail_out = ROOT / config["tail_output"]
    tail_raw = tail_out / "predictions_tail.jsonl"
    tail_marker = tail_out / "completion.json"
    if not head_marker.is_file() or not tail_marker.is_file():
        raise RuntimeError("Cannot merge incomplete RSGPT shards")
    head = read_jsonl(raw)
    tail = read_jsonl(tail_raw)
    checkpoint = job["checkpoint_artifact"]["sha256"]
    if (
        len(head) != config["split_count"]
        or len(tail) != config["total_count"] - config["split_count"]
    ):
        raise ValueError("RSGPT parallel shard counts differ")
    validate_range_rows(head, records, 0, checkpoint)
    validate_range_rows(tail, records, config["split_count"], checkpoint)
    if json.loads(head_marker.read_text()).get("predictions_sha256") != runner.digest(raw):
        raise ValueError("RSGPT GPU2 head changed after completion")
    if json.loads(tail_marker.read_text()).get("predictions_sha256") != runner.digest(tail_raw):
        raise ValueError("RSGPT GPU5 tail changed after completion")
    temporary = raw.with_suffix(".parallel-merge.tmp")
    with temporary.open("wb") as target:
        target.write(raw.read_bytes())
        target.write(tail_raw.read_bytes())
        target.flush()
        os.fsync(target.fileno())
    merged = read_jsonl(temporary)
    validate_range_rows(merged, records, 0, checkpoint)
    if len(merged) != config["total_count"]:
        raise RuntimeError("RSGPT merged output is incomplete")
    with (main_out / "execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        temporary.replace(raw)
        identity = json.loads((main_out / "execution_identity.json").read_text())
        runner.atomic_json(
            main_out / "predictions_complete.json",
            {
                "status": "PREDICTIONS_COMPLETE",
                "identity": identity,
                "sample_count": len(merged),
                "predictions_sha256": runner.digest(raw),
                "parameter_updates": 0,
                "parallel_config_sha256": config["config_sha256"],
            },
        )
        runner.atomic_json(
            main_out / "parallel_merge_complete_20261006_v1.json",
            {
                "status": "RSGPT_PARALLEL_MERGE_COMPLETE",
                "config_sha256": config["config_sha256"],
                "head_rows": len(head),
                "tail_rows": len(tail),
                "total_rows": len(merged),
                "predictions_sha256": runner.digest(raw),
                "parameter_updates": 0,
            },
        )
    print("RSGPT_PARALLEL_MERGE_COMPLETE", len(merged), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("gpu2", "gpu5", "merge", "finalize"), required=True)
    args = parser.parse_args()
    if runner.digest(args.config) != args.sha256:
        raise ValueError("RSGPT parallel registration changed")
    config = json.loads(args.config.read_text())
    config["config_sha256"] = args.sha256
    validate_config(config, Path(__file__))
    lock, lock_sha, job, records = load_identity(config)
    if args.mode == "gpu2":
        run_gpu2(config, lock, lock_sha)
    elif args.mode == "gpu5":
        run_gpu5(config, lock, job, records)
    elif args.mode == "merge":
        merge(config, lock, lock_sha, job, records)
    else:
        output = runner.resolve(job["output"])
        if not (output / "predictions_complete.json").is_file():
            raise RuntimeError("RSGPT finalization requires merged sealed predictions")
        runner.finalize_job(lock, lock_sha, MODEL_ID)


if __name__ == "__main__":
    main()
