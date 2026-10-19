#!/usr/bin/env python3
"""Resume RSGPT with a corrected GPU4 UUID and merge inherited v1 shards."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
from typing import Any

from scripts import resume_rsgpt_single_run_gpu2 as parent
from scripts import run_external_single_run_formal_test as runner

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = parent.MODEL_ID
STATUS = "RSGPT_GPU245_GPU4_UUID_REPAIR_REGISTERED"
V1_CONFIG_SHA256 = "c06e7170d74fa2070f6641861385f540d02d1555f52671b9c5a7ae288cba2402"
GPU_UUIDS = {
    "shard0": parent.GPU2_UUID,
    "shard1": "GPU-a680361b-b871-e0f3-0e03-2e317749d1b6",
    "shard2": "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82",
}
EXPECTED_RANGES = {
    "shard0": (70597, 87365),
    "shard1": (87365, 104133),
    "shard2": (104133, 120902),
}
PREFIX_SHA256 = "41ff5c8c354b667caac608e819490c67ecd6adb8b8982e0e5bea39fdad5694b4"
OLD_TAIL_CONFIG_SHA256 = "418f132a6366ce847693bb506f2dd0a8859990c82d7bb3b0521049778ec9160a"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def validate_range_rows(
    rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    start: int,
    checkpoint_sha256: str,
) -> None:
    if start < 0 or start + len(rows) > len(records):
        raise ValueError("RSGPT shard output exceeds frozen Test job")
    for offset, row in enumerate(rows):
        expected = records[start + offset]
        observed = tuple(str(row.get(key, "")) for key in ("dataset", "split", "question_id"))
        registered = tuple(str(expected[key]) for key in ("dataset", "split", "question_id"))
        if observed != registered:
            raise ValueError(f"RSGPT shard identity drift at offset {offset}")
        if row.get("model_id") != MODEL_ID:
            raise ValueError("RSGPT shard model identity drift")
        if row.get("checkpoint_sha256") != checkpoint_sha256:
            raise ValueError("RSGPT shard checkpoint identity drift")
        if "reference" in row or "answer" in row:
            raise PermissionError("RSGPT shard contains reference data")


def validate_config(config: dict[str, Any], script: Path) -> None:
    fixed = {
        "status": STATUS,
        "model_id": MODEL_ID,
        "test_allowed": True,
        "holdout_allowed": False,
        "total_count": 188743,
        "prefix_count": 70597,
        "head_end": 120902,
        "prefix_sha256": PREFIX_SHA256,
        "old_tail_config_sha256": OLD_TAIL_CONFIG_SHA256,
        "inherited_v1_config_sha256": V1_CONFIG_SHA256,
        "gpu_uuids": GPU_UUIDS,
        "ranges": {key: list(value) for key, value in EXPECTED_RANGES.items()},
    }
    if any(config.get(key) != value for key, value in fixed.items()):
        raise PermissionError("RSGPT GPU245 resume contract differs")
    if config.get("implementation") != {
        "path": "scripts/run_rsgpt_parallel_gpu245_resume_v2.py",
        "sha256": runner.digest(script),
    }:
        raise PermissionError("RSGPT GPU245 implementation identity differs")
    ranges = [tuple(config["ranges"][name]) for name in GPU_UUIDS]
    if ranges[0][0] != config["prefix_count"] or ranges[-1][1] != config["head_end"]:
        raise ValueError("RSGPT GPU245 ranges do not cover the unfinished head")
    if any(left[1] != right[0] for left, right in zip(ranges, ranges[1:])):
        raise ValueError("RSGPT GPU245 ranges contain a gap or overlap")
    if any(start >= end for start, end in ranges):
        raise ValueError("RSGPT GPU245 ranges must be positive")


def load_identity(config: dict[str, Any]):
    lock, lock_sha = parent.verify_lock(config)
    job = lock["jobs"][MODEL_ID]
    records = runner.load_test_job(lock)["records"]
    if len(records) != config["total_count"]:
        raise ValueError("Frozen Test job size changed")
    return lock, lock_sha, job, records


def shard_paths(config: dict[str, Any], name: str) -> tuple[Path, Path]:
    output = ROOT / config["shard_outputs"][name]
    return output, output / "predictions.jsonl"


def run_shard(
    config: dict[str, Any],
    name: str,
    job: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    expected_gpu = config["gpu_uuids"][name]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected_gpu:
        raise PermissionError(f"{name} must run only on its registered GPU")
    start, end = config["ranges"][name]
    output, raw = shard_paths(config, name)
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "config_sha256": config["config_sha256"],
        "model_id": MODEL_ID,
        "checkpoint_sha256": job["checkpoint_artifact"]["sha256"],
        "gpu_uuid": expected_gpu,
        "start": start,
        "end": end,
    }
    marker = output / "identity.json"
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            raise ValueError(f"{name} identity changed")
    elif raw.exists():
        raise ValueError(f"{name} predictions exist without identity")
    else:
        runner.atomic_json(marker, identity)

    with (output / "execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = read_jsonl(raw)
        checkpoint = job["checkpoint_artifact"]["sha256"]
        validate_range_rows(rows, records, start, checkpoint)
        predictor, native_multi_image = runner.load_predictor(job)
        print(f"RSGPT_GPU245_{name.upper()} {start + len(rows)}->{end}", flush=True)
        for position in range(start + len(rows), end):
            record = records[position]
            if native_multi_image:
                paths = [Path(path) for path in record["image_paths"]]
                grid_sha = None
            else:
                paths, grid_sha = runner.grid_image(record, output / "grids")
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
                "checkpoint_sha256": checkpoint,
                "grid_sha256": grid_sha,
            }
            runner.append_jsonl(raw, row)
            rows.append(row)
            if len(rows) % 25 == 0 or position + 1 == end:
                runner.atomic_json(
                    output / "status.json",
                    {
                        "status": "RUNNING",
                        "completed": len(rows),
                        "total": end - start,
                        "absolute_position": position + 1,
                    },
                )
                print(f"rsgpt_gpu245_{name} evaluated={position + 1}/{end}", flush=True)
        validate_range_rows(rows, records, start, checkpoint)
        runner.atomic_json(
            output / "completion.json",
            {
                "status": f"RSGPT_GPU245_{name.upper()}_COMPLETE",
                "config_sha256": config["config_sha256"],
                "row_count": len(rows),
                "predictions_sha256": runner.digest(raw),
                "parameter_updates": 0,
            },
        )


def merge(
    config: dict[str, Any],
    job: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    main_output = runner.resolve(job["output"])
    main_raw = main_output / "predictions.jsonl"
    prefix = read_jsonl(main_raw)
    checkpoint = job["checkpoint_artifact"]["sha256"]
    if len(prefix) != config["prefix_count"] or runner.digest(main_raw) != config["prefix_sha256"]:
        raise ValueError("Frozen RSGPT prefix changed after resharding")
    validate_range_rows(prefix, records, 0, checkpoint)

    parts = [main_raw]
    for name in GPU_UUIDS:
        start, end = config["ranges"][name]
        output, raw = shard_paths(config, name)
        marker = output / "completion.json"
        if not marker.is_file():
            raise RuntimeError(f"Cannot merge incomplete {name}")
        rows = read_jsonl(raw)
        completion = json.loads(marker.read_text())
        if len(rows) != end - start or completion.get("row_count") != len(rows):
            raise ValueError(f"{name} count differs")
        expected_config_sha = (
            config["inherited_v1_config_sha256"]
            if name in ("shard0", "shard2")
            else config["config_sha256"]
        )
        if completion.get("config_sha256") != expected_config_sha:
            raise ValueError(f"{name} config identity differs")
        if completion.get("predictions_sha256") != runner.digest(raw):
            raise ValueError(f"{name} changed after completion")
        validate_range_rows(rows, records, start, checkpoint)
        parts.append(raw)

    tail_output = ROOT / config["tail_output"]
    tail_raw = tail_output / "predictions_tail.jsonl"
    tail_marker = tail_output / "completion.json"
    if not tail_marker.is_file():
        raise RuntimeError("Cannot merge incomplete historical tail")
    tail = read_jsonl(tail_raw)
    tail_completion = json.loads(tail_marker.read_text())
    if tail_completion.get("config_sha256") != config["old_tail_config_sha256"]:
        raise ValueError("Historical tail config identity differs")
    if len(tail) != config["total_count"] - config["head_end"]:
        raise ValueError("Historical tail count differs")
    if tail_completion.get("predictions_sha256") != runner.digest(tail_raw):
        raise ValueError("Historical tail changed after completion")
    validate_range_rows(tail, records, config["head_end"], checkpoint)
    parts.append(tail_raw)

    temporary = main_raw.with_suffix(".gpu245-merge.tmp")
    with temporary.open("wb") as target:
        for part in parts:
            target.write(part.read_bytes())
        target.flush()
        os.fsync(target.fileno())
    merged = read_jsonl(temporary)
    if len(merged) != config["total_count"]:
        raise RuntimeError("RSGPT merged output is incomplete")
    validate_range_rows(merged, records, 0, checkpoint)

    with (main_output / "execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        temporary.replace(main_raw)
        identity = json.loads((main_output / "execution_identity.json").read_text())
        runner.atomic_json(
            main_output / "predictions_complete.json",
            {
                "status": "PREDICTIONS_COMPLETE",
                "identity": identity,
                "sample_count": len(merged),
                "predictions_sha256": runner.digest(main_raw),
                "parameter_updates": 0,
                "parallel_config_sha256": config["config_sha256"],
            },
        )
        runner.atomic_json(
            main_output / "parallel_gpu245_merge_complete_20261008_v1.json",
            {
                "status": "RSGPT_GPU245_PARALLEL_MERGE_COMPLETE",
                "config_sha256": config["config_sha256"],
                "total_rows": len(merged),
                "predictions_sha256": runner.digest(main_raw),
                "parameter_updates": 0,
            },
        )
    print(f"RSGPT_GPU245_PARALLEL_MERGE_COMPLETE {len(merged)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=(*GPU_UUIDS, "merge", "finalize"), required=True)
    args = parser.parse_args()
    if runner.digest(args.config) != args.sha256:
        raise ValueError("RSGPT GPU245 registration changed")
    config = json.loads(args.config.read_text())
    config["config_sha256"] = args.sha256
    validate_config(config, Path(__file__))
    lock, lock_sha, job, records = load_identity(config)
    if args.mode in GPU_UUIDS:
        run_shard(config, args.mode, job, records)
    elif args.mode == "merge":
        merge(config, job, records)
    else:
        output = runner.resolve(job["output"])
        if not (output / "predictions_complete.json").is_file():
            raise RuntimeError("RSGPT finalization requires sealed predictions")
        runner.finalize_job(lock, lock_sha, MODEL_ID)


if __name__ == "__main__":
    main()
