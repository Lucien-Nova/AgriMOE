"""CPU-only asset checks for a non-executable LoRA data-coverage proposal."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_COUNTS = {0: 10000, 1: 9220, 2: 9780, 3: 12000, 4: 17000, 5: 22000}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def checked(spec):
    path = Path(spec["path"])
    require(path.is_absolute() and digest(path) == spec["sha256"], "Asset identity differs")
    return path


def read(path):
    return json.loads(Path(path).read_text())


def inspect_rows(rows, forbidden_hashes):
    ids, images, groups = set(), set(), set()
    tasks, modes = Counter(), Counter()
    for row in rows:
        if row["dataset"] != "PlantExpertVQA":
            continue
        require(row["source_split"] == "train", "Non-Train expansion row")
        require(
            row["sample_id"] not in ids
            and row["content_sha256"] not in images
            and row["visual_group_id"] not in groups,
            "Duplicate expansion identity/image/group",
        )
        require(row["content_sha256"] not in forbidden_hashes, "Non-Train image overlap")
        task = row["task_id"]
        require(type(task) is int and task in TASK_COUNTS, "Unexpected Plant task")
        mode = "short" if task in (1, 2) else "generation"
        require(row["answer_mode"] == mode, "Task/answer-mode mismatch")
        ids.add(row["sample_id"])
        images.add(row["content_sha256"])
        groups.add(row["visual_group_id"])
        tasks[task] += 1
        modes[mode] += 1
    return {
        "record_count": len(ids),
        "unique_image_count": len(images),
        "unique_visual_group_count": len(groups),
        "task_counts": dict(tasks),
        "answer_mode_counts": dict(modes),
        "non_train_content_overlap": 0,
    }


def check_cache_metadata(marker, state, old_audit):
    require(
        marker["passed"] is True
        and marker["status"] == "AGRIMOE_FULLSCALE_CACHE_COMPLETE"
        and state["complete"] is True
        and marker["config_sha256"] == state["config_sha256"]
        and old_audit["status"] == "PASS"
        and old_audit["sealed_test_used"] is False,
        "Passing cache metadata required",
    )
    chunks = state["visual_chunks"]
    require(
        len(chunks) == marker["chunk_count"]
        and sum(r["record_count"] for r in chunks.values()) == marker["record_count"]
        and hashlib.sha256(
            "\n".join(chunks[n]["sha256"] for n in sorted(chunks)).encode()
        ).hexdigest()
        == marker["visual_chunk_set_sha256"],
        "Cache chunk-set metadata differs",
    )
    for key in ("stage1_checkpoint", "dofa_checkpoint"):
        require(
            state[key + "_sha256"] == old_audit["provenance"][key]["sha256"],
            "Encoder checkpoint provenance differs",
        )


def non_train_hashes(path):
    import pyarrow.parquet as parquet

    hashes = set()
    # These are identity metadata only. Never request questions, answers or predictions.
    for batch in parquet.ParquetFile(path).iter_batches(columns=["role", "image_sha256"]):
        roles = batch.column(0).to_pylist()
        images = batch.column(1).to_pylist()
        hashes.update(h for role, h in zip(roles, images) if role != "training" and h)
    return hashes


def preflight(config):
    require(
        config["schema"] == "agrimoe.lora_data_scale.proposal.v1"
        and config["execution_enabled"] is False
        and config["approved_by_user"] is False
        and config["runner"] is None,
        "This proposal cannot authorize model execution",
    )
    paths = {name: checked(spec) for name, spec in config["assets"].items()}
    index, marker, state = (read(paths[n]) for n in ("index", "cache_marker", "cache_state"))
    old = read(paths["original_cache_audit"])
    require(marker["build_state_sha256"] == digest(paths["cache_state"]), "Cache state hash")
    check_cache_metadata(marker, state, old)
    ready = read(paths["manifest_preflight"])
    audit = read(paths["overlap_audit"])
    require(
        ready["passed"] is True
        and ready["manifest_index_sha256"] == digest(paths["index"])
        and ready["identity_content_overlap_audit_sha256"] == digest(paths["overlap_audit"])
        and index["identity_content_overlap_audit"]["sha256"] == digest(paths["overlap_audit"])
        and audit["passed"] is True
        and all(audit["checks"].values()),
        "Manifest preflight/overlap audit differs",
    )

    def rows():
        for spec in index["shards"]:
            path = checked(spec)
            count = 0
            with path.open() as stream:
                for line in stream:
                    count += 1
                    yield json.loads(line)
            require(count == spec["record_count"], "Shard row count differs")

    forbidden = non_train_hashes(paths["identity_registry"])
    summary = inspect_rows(rows(), forbidden)
    require(summary["task_counts"] == TASK_COUNTS, "Exact Plant task quotas required")
    require(summary["record_count"] == 80000, "Expected 80,000 unique Plant rows")
    require(
        old["train_count"] == 23999
        and old["calibration_count"] == 2283
        and old["provenance"]["manifests"]["training/CDDM"]["sha256"]
        == digest(paths["cddm_train"]),
        "Original Train/Development binding differs",
    )
    cddm = read(paths["cddm_train"])
    require(len(cddm["records"]) == 11999, "Original CDDM count differs")
    return {
        "status": "CPU_ASSET_METADATA_PASS_NOT_TRAINING_PREFLIGHT",
        "proposal_id": config["experiment_id"],
        "model_calls": 0,
        "cuda_initialized": False,
        "plant": summary,
        "cddm_replay_rows": 11999,
        "candidate_exposures": 91999,
        "updates_per_arm": 2875,
        "last_accumulation_count": 31,
        "identity_registry_columns_read": ["role", "image_sha256"],
        "evaluation_questions_answers_predictions_read": False,
        "encoder_checkpoint_provenance_matches": True,
        "cache_chunk_count_metadata": marker["chunk_count"],
        "assets": config["assets"],
        "execution_ready": False,
        "remaining_checks": config["remaining_checks"],
        "limitations": [
            "Visual chunk bytes and actual tensors not loaded or rehashed by this metadata check.",
            "Parent may have seen expanded Train images; this is not new holdout data.",
            "Historical identity denylist audit is inherited, not a new near-duplicate audit.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = preflight(read(args.config))
    summary["config_sha256"] = digest(args.config)
    summary["checker_sha256"] = digest(__file__)
    with args.output.open("x") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(summary["status"])


if __name__ == "__main__":
    main()
