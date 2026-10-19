#!/usr/bin/env python3
"""Pack the preregistered Train-only balanced expansion pilot on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/development/agrimoe_balanced_expansion_pilot_20261012_v1.json"
MIXTURES = {
    "control_original_mix": {"CDDM": 2048, "PlantExpertVQA": 2048},
    "expanded_balanced_mix": {
        "CDDM": 768, "PlantExpertVQA": 768, "Agriculture-Vision": 768,
        "BigEarthNet-S2": 768, "SICKLE": 624, "WHU-Hi": 400,
    },
}
IDENTITY_FIELDS = ("dataset", "sample_id", "question_id", "visual_group_id", "task_id", "answer_mode")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def verified_file(spec: dict[str, Any], label: str) -> Path:
    path = resolve_path(spec["path"])
    if sha256_file(path) != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {label}")
    return path


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def validate_config(config: dict[str, Any]) -> None:
    if config.get("status") != "AGRIMOE_BALANCED_EXPANSION_PILOT_PREREGISTERED":
        raise ValueError("pilot config is not preregistered")
    if config.get("mixtures") != MIXTURES or config.get("arms") != list(MIXTURES):
        raise ValueError("mixture budget differs from preregistration")
    policy = config["selection_policy"]
    if (config.get("seed") != 20261012 or policy.get("stable_hash_seed") != 20261012
            or policy.get("strata") != ["dataset", "task_id", "answer_mode"]
            or policy.get("within_stratum") != "stable_hash_order"
            or policy.get("between_strata") != "round_robin"
            or policy.get("unique_visual_group_within_arm") is not True
            or policy.get("raw_answer_in_selection_manifest") is not False):
        raise ValueError("selection policy differs from preregistration")
    boundary = config["data_boundary"]
    if (boundary.get("parameter_updates_from") != ["train"]
            or boundary.get("plantdoc_references_read") is not False
            or boundary.get("automatic_test_after_training") is not False
            or any(boundary.get(key) != 0 for key in (
                "retained_or_test_forwards", "formal_test_forwards", "plantdoc_confirmation_forwards"))):
        raise ValueError("Train-only boundary violated")


def formal_record(sample: Any, index: int) -> dict[str, Any]:
    stage2 = sample.stage2
    names = {"cddm": "CDDM", "plantexpertvqa": "PlantExpertVQA"}
    prefix = stage2.sample_id.split("::", 1)[0]
    if prefix not in names or not stage2.pair_id or stage2.pair_id.split("::", 1)[0] != prefix:
        raise ValueError("unknown or inconsistent formal sample/pair dataset")
    if stage2.semantics.task_id is None:
        raise ValueError("missing formal task_id")
    return {
        "dataset": names[prefix], "sample_id": stage2.sample_id,
        "question_id": stage2.sample_id, "visual_group_id": stage2.pair_id,
        "task_id": stage2.semantics.task_id, "answer_mode": sample.answer_mode,
        "source": "formal_train", "source_index": index,
    }


def calibration_identities(samples: list[Any]) -> set[str]:
    # Do not access question, answer or any semantic annotation here.
    identities: set[str] = set()
    for sample in samples:
        if not sample.stage2.sample_id or not sample.stage2.pair_id:
            raise ValueError("calibration identity is missing")
        identities.update((sample.stage2.sample_id, sample.stage2.pair_id))
    return identities


def check_no_calibration_overlap(records: list[dict[str, Any]], identities: set[str]) -> None:
    for record in records:
        if identities.intersection(record[key] for key in ("sample_id", "question_id", "visual_group_id")):
            raise ValueError("formal calibration identity overlap")


def stable_rank(record: dict[str, Any], seed: int) -> str:
    identity = [seed, record["dataset"], record["sample_id"], record["question_id"], record["visual_group_id"]]
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def select_records(records: list[dict[str, Any]], quotas: dict[str, int], seed: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for dataset, quota in quotas.items():
        strata: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            if record["dataset"] == dataset:
                strata[(record["task_id"], record["answer_mode"])].append(record)
        queues = [deque(sorted(strata[key], key=lambda r: (stable_rank(r, seed), r["sample_id"])))
                  for key in sorted(strata)]
        count = 0
        while count < quota:
            progress = False
            for queue in queues:
                while queue and queue[0]["visual_group_id"] in seen:
                    queue.popleft()
                if queue:
                    record = queue.popleft()
                    seen.add(record["visual_group_id"])
                    selected.append(record)
                    count += 1
                    progress = True
                    if count == quota:
                        break
            if not progress:
                raise ValueError(f"insufficient unique visual groups: {dataset}, {count}/{quota}")
    return interleave_datasets(selected, list(quotas))


def interleave_datasets(records: list[dict[str, Any]], datasets: list[str]) -> list[dict[str, Any]]:
    queues = {dataset: deque() for dataset in datasets}
    for record in records:
        queues[record["dataset"]].append(record)
    interleaved = []
    while any(queues.values()):
        for dataset in datasets:
            if queues[dataset]:
                interleaved.append(queues[dataset].popleft())
    return interleaved


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def atomic_torch_save(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("xb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def load_fullscale(paths: dict[str, Path]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    index = read_json(paths["fullscale_index"])
    overlap = read_json(paths["fullscale_overlap_audit"])
    preflight = read_json(paths["fullscale_preflight"])
    complete = read_json(paths["fullscale_cache_complete"])
    for label, report in (("overlap", overlap), ("preflight", preflight), ("complete", complete)):
        if report.get("passed") is not True:
            raise ValueError(f"fullscale {label} audit did not pass")
    if not overlap.get("checks") or not all(overlap["checks"].values()):
        raise ValueError("fullscale overlap checks did not pass")
    if (preflight["manifest_index_sha256"] != sha256_file(paths["fullscale_index"])
            or preflight["identity_content_overlap_audit_sha256"] != sha256_file(paths["fullscale_overlap_audit"])
            or preflight.get("evaluation_answers_read") is not False
            or preflight.get("evaluation_predictions_read") is not False):
        raise ValueError("fullscale preflight provenance mismatch")
    state_path = paths["fullscale_cache_complete"].parent / "build_state.json"
    verified_file({"path": str(state_path), "sha256": complete["build_state_sha256"]}, "build_state")
    state = read_json(state_path)
    if (state.get("complete") is not True or state.get("chunk_size") != 128
            or len(state["visual_chunks"]) != complete["chunk_count"]
            or any(report["config_sha256"] != index["config_sha256"] for report in (state, preflight, complete))):
        raise ValueError("fullscale cache contract mismatch")
    chunk_set_sha = hashlib.sha256("\n".join(state["visual_chunks"][name]["sha256"]
                                               for name in sorted(state["visual_chunks"])).encode()).hexdigest()
    if chunk_set_sha != complete["visual_chunk_set_sha256"]:
        raise ValueError("fullscale chunk set SHA mismatch")
    records = []
    if [entry["name"] for entry in index["shards"]] != [f"shard_{i:02d}.jsonl" for i in range(4)]:
        raise ValueError("expected shard_00..03 manifests")
    for shard, entry in enumerate(index["shards"]):
        path = verified_file(entry, entry["name"])
        state_entry = state["manifest_shards"][shard]
        if state_entry["sha256"] != entry["sha256"] or state_entry["record_count"] != entry["record_count"]:
            raise ValueError("manifest/build_state mismatch")
        with path.open() as handle:
            rows = [json.loads(line) for line in handle]
        if len(rows) != entry["record_count"]:
            raise ValueError("manifest row count mismatch")
        for line, row in enumerate(rows):
            if row.get("source_split") != "train":
                raise ValueError("non-Train fullscale record")
            if row["dataset"] not in MIXTURES["expanded_balanced_mix"] or row["dataset"] == "PlantExpertVQA":
                continue
            record = {key: row[key] for key in IDENTITY_FIELDS}
            record.update(source="fullscale_train", shard=shard, line_index=line,
                          chunk=f"shard_{shard:02d}-{line // 128:05d}", offset=line % 128,
                          manifest_sha256=entry["sha256"])
            records.append(record)
    return records, state, overlap


def verify_payload(payload: dict[str, Any], records: list[dict[str, Any]], spec: dict[str, Any]) -> None:
    count = spec["record_count"]
    if any(len(payload[key]) != count for key in ("samples", "metadata", "question_ids")):
        raise ValueError("visual chunk length mismatch")
    for record in records:
        offset = record["offset"]
        sample = payload["samples"][offset]
        metadata = payload["metadata"][offset]
        if (payload["name"] != record["chunk"] or payload["manifest_sha256"] != record["manifest_sha256"]
                or payload["question_ids"][offset] != record["question_id"]
                or any(metadata[key] != record[key] for key in IDENTITY_FIELDS)
                or sample.stage2.sample_id != record["sample_id"]
                or sample.stage2.pair_id != record["visual_group_id"]
                or sample.stage2.semantics.task_id != record["task_id"]
                or sample.answer_mode != record["answer_mode"]):
            raise ValueError("manifest/visual sample alignment mismatch")


def prepare(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config_sha = sha256_file(config_path)
    config = read_json(config_path)
    validate_config(config)
    output = resolve_path(config["outputs"]["data_dir"])
    if output.exists():
        raise FileExistsError(f"refusing to overwrite output: {output}")
    paths = {}
    for label, spec in config["sources"].items():
        paths[label] = verified_file(spec, label)
        print(f"verified source: {label}", flush=True)
    records, state, overlap = load_fullscale(paths)
    print("verified fullscale manifests/build_state/audits; loading formal CPU cache", flush=True)
    cache = torch.load(paths["formal_cache"], map_location="cpu", weights_only=False)
    if not isinstance(cache, dict) or not all(isinstance(cache.get(k), list) for k in ("train", "calibration")):
        raise ValueError("formal cache must contain train/calibration lists")
    formal_audit = read_json(paths["formal_cache_audit"])
    if (formal_audit["train_count"] != len(cache["train"])
            or formal_audit["calibration_count"] != len(cache["calibration"])
            or formal_audit.get("sealed_test_used") is not False):
        raise ValueError("formal cache audit mismatch")
    calibration_ids = calibration_identities(cache["calibration"])
    formal = [formal_record(sample, i) for i, sample in enumerate(cache["train"])]
    check_no_calibration_overlap(formal, calibration_ids)
    records.extend(formal)
    selections = {arm: select_records(records, quotas, config["seed"]) for arm, quotas in MIXTURES.items()}
    print("selected both arms in dataset round-robin order", flush=True)
    for selected in selections.values():
        check_no_calibration_overlap(selected, calibration_ids)
    needed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for selected in selections.values():
        for record in selected:
            if record["source"] == "fullscale_train":
                needed[record["chunk"]].append(record)
    loaded = {}
    verified_chunks = {}
    for chunk_index, (name, selected) in enumerate(sorted(needed.items()), 1):
        spec = state["visual_chunks"][name]
        path = verified_file(spec, name)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        verify_payload(payload, selected, spec)
        for record in selected:
            loaded[(name, record["offset"])] = payload["samples"][record["offset"]]
        verified_chunks[name] = spec["sha256"]
        del payload
        if chunk_index % 32 == 0 or chunk_index == len(needed):
            print(f"verified and loaded visual chunks: {chunk_index}/{len(needed)}", flush=True)
    pack = {
        arm: [cache["train"][r["source_index"]] if r["source"] == "formal_train"
              else loaded[(r["chunk"], r["offset"])] for r in selected]
        for arm, selected in selections.items()
    }
    counts = {}
    for arm, selected in selections.items():
        counts[arm] = {
            "total": len(selected), "datasets": dict(Counter(r["dataset"] for r in selected)),
            "unique_visual_groups": len({r["visual_group_id"] for r in selected}),
            "task_answer_mode": dict(sorted(Counter(
                f'{r["dataset"]}::{r["task_id"]}::{r["answer_mode"]}' for r in selected).items())),
        }
        if counts[arm]["datasets"] != MIXTURES[arm] or counts[arm]["unique_visual_groups"] != 4096:
            raise ValueError("final arm counts mismatch")
    # Reserve only after all input checks; mkdir also rejects a concurrent writer.
    output.mkdir(parents=True, exist_ok=False)
    pack_path = output / "train_pack.pt"
    atomic_torch_save(pack_path, pack)
    selection = {"seed": config["seed"], "partition": "train", "arms": selections}
    atomic_write_json(output / "selection.json", selection)
    audit = {
        "packed_at": datetime.now().astimezone().isoformat(),
        "training_order": "dataset_round_robin_preserving_within_dataset_task_answer_mode_round_robin",
        "preparation_restart": {
            "reason": "interrupted dataset-blocked preparation before output creation; rebuilt with dataset round-robin",
            "previous_preparation_pid": 426924, "previous_output_created": False,
        },
        "passed": True, "pack_sha256": sha256_file(pack_path), "config_sha256": config_sha,
        "counts": counts, "sources": config["sources"], "verified_visual_chunks": verified_chunks,
        "build_state_sha256": sha256_file(paths["fullscale_cache_complete"].parent / "build_state.json"),
        "formal_calibration_identity_audit": {
            "calibration_samples": len(cache["calibration"]), "identity_count": len(calibration_ids),
            "train_and_selected_sample_pair_id_overlap": 0, "answer_fields_accessed": False,
        },
        "fullscale_overlap_audit": overlap,
        "boundary": {"partition": "train", "reference_files_opened": 0,
                     "evaluation_answer_fields_accessed": False, "model_forwards": 0, "device": "cpu"},
    }
    atomic_write_json(output / "audit.json", audit)
    print(json.dumps({"output": str(output), "pack_sha256": audit["pack_sha256"], "counts": counts}), flush=True)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.config)


if __name__ == "__main__":
    main()
