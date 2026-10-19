#!/usr/bin/env python3
"""Evaluate a frozen W24 checkpoint on source-resolved Development contracts.

This runner deliberately has no Test or retained-evaluation input surface.  It
resolves answer modes from the audited Development sources, applies the shared
formal prompt/scorer contract, and records zero parameter updates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator, VisionLanguageSample
from agrimoe.data.formal import (
    file_sha256,
    formal_text_sha256,
    load_formal_source_records,
)
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation import expert_load_statistics, group_expert_mutual_information
from agrimoe.evaluation.formal_vlm import (
    build_formal_prompt,
    paired_stratified_bootstrap,
    score_prediction_rows,
)
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts.run_uft_r2s_w22r_composite_smoke import build_composite_model

EXPECTED_STATUS = "W24_DEVELOPMENT_ANSWER_MODE_EVALUATION_PREREGISTERED"
EXPECTED_TRAINING_STATUS = "W24_V2_IO_BOUNDED_PROGRESSIVE_UNFREEZE_PREREGISTERED"
VISUAL_DATASETS = {"AgroInstruct", "CDDM", "EarthVQA", "PlantExpertVQA"}
INLINE_CHOICE_PATTERN = re.compile(r"(?<!\w)([A-Za-z])\s*[).]")


@dataclass(frozen=True)
class AnswerContract:
    question: str
    answer_mode: str
    task_category: str
    options: tuple[str, ...] = ()
    valid_letters: tuple[str, ...] = ()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return {"path": str(path), "sha256": observed}


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed_sha = sha256_file(protocol_path)
    if observed_sha != args.protocol_sha256:
        raise ValueError("W24 Development answer-mode protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W24 Development answer-mode evaluation")
    boundary = protocol.get("data_boundary", {})
    if boundary.get("allowed_partitions") != ["development"]:
        raise ValueError("answer-mode evaluation permits only Development")
    if boundary.get("test_forwards") != 0:
        raise ValueError("answer-mode evaluation must register zero Test forwards")
    if boundary.get("parameter_updates") != 0:
        raise ValueError("answer-mode evaluation must register zero parameter updates")
    if boundary.get("parameter_or_prompt_selection_from_test") is not False:
        raise ValueError("answer-mode evaluation must prohibit Test-based selection")

    expected_output = v1.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("answer-mode output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite answer-mode output: {args.output}")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed_sha},
        "artifacts": {},
        "implementation": {},
        "training_parents": {},
        "training_inputs": {},
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = _verify(specification, name)
    for relative, expected in protocol["implementation_sha256"].items():
        path = v1.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"answer-mode implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    training_protocol_path = Path(audit["artifacts"]["training_protocol"]["path"])
    training_protocol = json.loads(training_protocol_path.read_text())
    if training_protocol.get("status") != EXPECTED_TRAINING_STATUS:
        raise ValueError("answer-mode evaluator received the wrong W24 training protocol")
    v1.validate_non_test_boundary(training_protocol)
    for name, specification in training_protocol["parents"].items():
        audit["training_parents"][name] = _verify(specification, name)
    for name, specification in training_protocol["training_inputs"].items():
        audit["training_inputs"][name] = _verify(specification, name)

    result_path = Path(audit["artifacts"]["training_result"]["path"])
    training_result = json.loads(result_path.read_text())
    if (
        training_result.get("status") != "W24_V2_DEVELOPMENT_COMPLETED"
        or training_result.get("mode") != "development"
        or not all(training_result.get("checks", {}).values())
    ):
        raise ValueError("W24 training result has not passed its Development gates")
    policy = training_result.get("policy_audit", {})
    if policy.get("formal_test_forwards") != 0 or policy.get("retained_or_test_forwards") != 0:
        raise ValueError("W24 training result crossed the registered Test boundary")
    checkpoint = audit["artifacts"]["checkpoint"]
    if (
        Path(training_result["checkpoint"]["path"]).resolve()
        != Path(checkpoint["path"]).resolve()
        or training_result["checkpoint"]["sha256"] != checkpoint["sha256"]
    ):
        raise ValueError("registered checkpoint differs from the W24 Development result")
    return protocol, audit, training_protocol, training_result


def parse_inline_choices(question: str) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    matches = list(INLINE_CHOICE_PATTERN.finditer(question))
    if len(matches) < 2:
        raise ValueError("inline choice question does not contain at least two options")
    letters = tuple(match.group(1).upper() for match in matches)
    expected = tuple(chr(ord("A") + index) for index in range(len(matches)))
    if letters != expected:
        raise ValueError(f"inline choice letters are not contiguous: {letters}")
    stem = question[: matches[0].start()].strip().rstrip(":,;")
    options = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(question)
        option = question[match.end() : end].strip().rstrip(",;")
        if not option:
            raise ValueError(f"inline option {letters[index]} is empty")
        options.append(option)
    if not stem:
        raise ValueError("inline choice question has an empty stem")
    return stem, tuple(options), letters


def verify_spectral_sources(spectral_index_path: Path) -> dict[str, Any]:
    index = json.loads(spectral_index_path.read_text())
    if not index.get("passed") or set(index.get("partitions", {})) != {
        "train",
        "development",
    }:
        raise ValueError("spectral index is not restricted to Train/Development")
    sources = {}
    for source_value, specification in sorted(index["sources"].items()):
        if specification.get("read_only") is not True:
            raise ValueError(f"spectral source is not frozen read-only: {source_value}")
        source_path = v1.resolve_workspace_path(source_value)
        observed = sha256_file(source_path)
        if observed != specification["sha256"]:
            raise ValueError(f"spectral source SHA-256 mismatch: {source_path}")
        sources[str(source_path)] = observed
    manifest_path = v1.resolve_workspace_path(index["manifest"])
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != index["manifest_sha256"]:
        raise ValueError("spectral source manifest SHA-256 mismatch")
    return {
        "index": {"path": str(spectral_index_path), "sha256": sha256_file(spectral_index_path)},
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        "sources": sources,
    }


def load_development_data(
    training_protocol: dict[str, Any], spectral_audit: dict[str, Any]
) -> tuple[list[VisionLanguageSample], list[dict[str, Any]], dict[str, Any]]:
    """Load the frozen Development shards without materializing the Train partition."""

    inputs = training_protocol["training_inputs"]
    cache_audit_path = v1.resolve_workspace_path(inputs["stage4_cache_audit"]["path"])
    cache_audit = json.loads(cache_audit_path.read_text())
    partition_counts = cache_audit.get("visual", {}).get("partition_counts", {})
    if not cache_audit.get("passed") or set(partition_counts) != {
        "train",
        "development",
    }:
        raise ValueError("visual cache audit is not restricted to Train/Development")

    build_state = v1.resolve_workspace_path(cache_audit["build_state"])
    visual_root = build_state.parent / "visual"
    samples: list[VisionLanguageSample] = []
    metadata: list[dict[str, Any]] = []
    loaded_shards = []
    for name, expected_sha in sorted(cache_audit["visual"]["shard_hashes"].items()):
        partition = name.rsplit("-", 1)[0]
        if partition not in {"train", "development"}:
            raise ValueError(f"visual cache contains a forbidden partition: {partition}")
        if partition != "development":
            continue
        path = visual_root / f"{name}.pt"
        observed_sha = sha256_file(path)
        if observed_sha != expected_sha:
            raise ValueError(f"Development visual shard SHA-256 mismatch: {name}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("partition") != "development":
            raise ValueError(f"visual shard is not Development: {name}")
        fields = (payload["samples"], payload["datasets"], payload["task_ids"])
        if len({len(field) for field in fields}) != 1:
            raise ValueError(f"Development visual shard fields are misaligned: {name}")
        for sample, dataset, task_id in zip(*fields):
            samples.append(sample)
            metadata.append(v1.sample_metadata(sample, dataset, int(task_id)))
        loaded_shards.append(
            {"name": name, "path": str(path.resolve()), "sha256": observed_sha}
        )
    expected_visual_count = int(partition_counts["development"])
    if len(samples) != expected_visual_count:
        raise ValueError("Development visual shard count differs from its audit")

    spectral_index_path = v1.resolve_workspace_path(inputs["spectral_index"]["path"])
    spectral_index = json.loads(spectral_index_path.read_text())
    if not spectral_index.get("passed") or set(spectral_index.get("partitions", {})) != {
        "train",
        "development",
    }:
        raise ValueError("spectral index is not restricted to Train/Development")
    if spectral_audit["index"]["sha256"] != sha256_file(spectral_index_path):
        raise ValueError("verified spectral index identity changed before loading")

    markers = {
        "BigEarthNet-S2": "bigearthnet_vlm_cache.pt",
        "SICKLE": "train_calibration_test_cache.pt",
        "WHU-Hi-HongHu": "honghu_development_cache.pt",
    }
    verified_sources = {
        Path(path): source_sha for path, source_sha in spectral_audit["sources"].items()
    }
    loaded_sources = []
    for dataset, references in spectral_index["partitions"]["development"].items():
        matches = [path for path in verified_sources if path.name == markers.get(dataset)]
        if len(matches) != 1:
            raise ValueError(f"cannot resolve Development spectral source: {dataset}")
        source_path = matches[0]
        source = torch.load(source_path, map_location="cpu", weights_only=False)
        for reference in references:
            sample = source[reference["source_key"]][reference["source_index"]]
            if sample.stage2.sample_id != reference["sample_id"]:
                raise ValueError("Development spectral reference alignment changed")
            samples.append(sample)
            metadata.append(v1.sample_metadata(sample, dataset, int(reference["task_id"])))
        loaded_sources.append(
            {
                "dataset": dataset,
                "path": str(source_path),
                "sha256": verified_sources[source_path],
                "sample_count": len(references),
            }
        )

    expected_total = expected_visual_count + sum(
        len(references)
        for references in spectral_index["partitions"]["development"].values()
    )
    if len(samples) != expected_total or len(metadata) != expected_total:
        raise ValueError("Development-only loader lost or duplicated samples")
    return samples, metadata, {
        "partition": "development",
        "train_shards_loaded": 0,
        "visual_sample_count": expected_visual_count,
        "spectral_sample_count": expected_total - expected_visual_count,
        "sample_count": expected_total,
        "visual_shards": loaded_shards,
        "spectral_sources": loaded_sources,
    }


def _visual_contracts(
    resolved_index_path: Path,
) -> tuple[dict[str, AnswerContract], dict[str, Any]]:
    index = json.loads(resolved_index_path.read_text())
    if not index.get("passed"):
        raise ValueError("source-resolved Stage-4 index did not pass")
    specification = index["partitions"]["development"]
    records_path = v1.resolve_workspace_path(specification["path"])
    if sha256_file(records_path) != specification["sha256"]:
        raise ValueError("source-resolved Development JSONL SHA-256 mismatch")
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line]
    if len(records) != int(specification["record_count"]):
        raise ValueError("source-resolved Development record count changed")
    if any(record.get("partition") != "development" for record in records):
        raise ValueError("source-resolved input contains a non-Development record")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["manifest"])].append(record)
    contracts: dict[str, AnswerContract] = {}
    manifests: dict[str, Any] = {}
    for manifest_value, selected in sorted(grouped.items()):
        manifest_path = v1.resolve_workspace_path(manifest_value)
        declared_hashes = {str(record["manifest_sha256"]) for record in selected}
        if len(declared_hashes) != 1 or file_sha256(manifest_path) not in declared_hashes:
            raise ValueError(f"Development manifest SHA-256 mismatch: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        dataset = str(manifest["dataset"])
        if manifest.get("partition") != "development":
            raise ValueError(f"source manifest is not Development: {manifest_path}")
        if {str(record["dataset"]) for record in selected} != {dataset}:
            raise ValueError("resolved dataset differs from its source manifest")
        manifest_question_ids = {str(record["question_id"]) for record in manifest["records"]}
        if not {str(record["question_id"]) for record in selected}.issubset(
            manifest_question_ids
        ):
            raise ValueError("resolved question is absent from its Development manifest")

        source_audit = {}
        source_paths = []
        for source_value, expected in sorted(manifest["source_files"].items()):
            source_path = Path(source_value).resolve()
            observed = file_sha256(source_path)
            if observed != expected:
                raise ValueError(f"Development source SHA-256 mismatch: {source_path}")
            source_audit[str(source_path)] = observed
            source_paths.append(source_path)

        source_records: dict[str, dict[str, Any]] = {}
        if dataset == "PlantExpertVQA":
            annotations = [path for path in source_paths if path.suffix == ".parquet"]
            source_records = load_formal_source_records(dataset, "development", annotations)
        elif dataset == "EarthVQA":
            annotations = [path for path in source_paths if path.suffix == ".json"]
            prefixes = {
                str(record["question_id"]).split(":", 1)[0].casefold()
                for record in selected
            }
            if len(prefixes) != 1:
                raise ValueError("EarthVQA Development records span multiple source splits")
            source_records = load_formal_source_records(dataset, prefixes.pop(), annotations)

        for record in selected:
            sample_id = str(record["sample_id"])
            if sample_id in contracts:
                raise ValueError(f"duplicate Development sample_id: {sample_id}")
            if dataset in {"AgroInstruct", "CDDM"}:
                contract = AnswerContract(
                    question=str(record["question"]),
                    answer_mode="generation",
                    task_category=str(record["task"]),
                )
            else:
                source = source_records.get(str(record["question_id"]))
                if source is None:
                    raise ValueError(f"Development source question is missing: {sample_id}")
                if (
                    formal_text_sha256(source["question"]) != record["question_sha256"]
                    or formal_text_sha256(source["answer"]) != record["answer_sha256"]
                ):
                    raise ValueError(f"Development source text hash mismatch: {sample_id}")
                contract = AnswerContract(
                    question=str(source["question"]),
                    answer_mode=str(source["answer_mode"]),
                    task_category=str(record["task"]),
                    options=tuple(source["options"]),
                    valid_letters=tuple(source["valid_letters"]),
                )
            contracts[sample_id] = contract
        manifests[dataset] = {
            "path": str(manifest_path),
            "sha256": next(iter(declared_hashes)),
            "sample_count": len(selected),
            "sources": source_audit,
        }
    return contracts, {
        "resolved_index": {
            "path": str(resolved_index_path),
            "sha256": sha256_file(resolved_index_path),
        },
        "resolved_records": {
            "path": str(records_path),
            "sha256": specification["sha256"],
            "sample_count": len(records),
        },
        "manifests": manifests,
    }


def _spectral_contract(sample: VisionLanguageSample, task_id: int) -> AnswerContract:
    task_category = f"task_{task_id}"
    if task_id == 6:
        return AnswerContract(sample.question, "generation", task_category)
    if task_id in {7, 10, 12}:
        return AnswerContract(sample.question, "short", task_category)
    if task_id == 11:
        return AnswerContract(sample.question, "numeric", task_category)
    if task_id in {8, 9}:
        question, options, letters = parse_inline_choices(sample.question)
        return AnswerContract(question, "choice", task_category, options, letters)
    raise ValueError(f"unsupported spectral Development task: {task_id}")


def resolve_contracts(
    samples: list[VisionLanguageSample],
    metadata: list[dict[str, Any]],
    resolved_index_path: Path,
) -> tuple[list[AnswerContract], dict[str, Any]]:
    visual, source_audit = _visual_contracts(resolved_index_path)
    contracts = []
    seen_visual = set()
    for sample, item in zip(samples, metadata):
        sample_id = sample.stage2.sample_id
        dataset = str(item["dataset"])
        if dataset in VISUAL_DATASETS:
            if sample_id not in visual:
                raise ValueError(f"visual Development sample lacks a source contract: {sample_id}")
            contract = visual[sample_id]
            seen_visual.add(sample_id)
        else:
            contract = _spectral_contract(sample, int(item["task_id"]))
        prompt = build_formal_prompt(
            contract.question,
            answer_mode=contract.answer_mode,
            options=contract.options,
            valid_letters=contract.valid_letters,
        )
        if prompt.answer_mode != contract.answer_mode:
            raise RuntimeError("formal prompt changed the source answer mode")
        contracts.append(contract)
    if seen_visual != visual.keys():
        raise ValueError("source contract set differs from loaded Development visual samples")
    return contracts, source_audit


def _primary_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    values_by_task: dict[str, list[float]] = defaultdict(list)
    values_by_mode: dict[str, list[float]] = defaultdict(list)
    values_by_dataset: dict[str, list[float]] = defaultdict(list)
    for row in metrics["per_sample"]:
        value = float(
            row["token_f1"]
            if row["answer_mode"] == "generation"
            else row["task_correct"]
        )
        values_by_task[f"{row['dataset']}::{row['task_category']}"].append(value)
        values_by_mode[str(row["answer_mode"])].append(value)
        values_by_dataset[str(row["dataset"])].append(value)
    task = {name: float(np.mean(values)) for name, values in sorted(values_by_task.items())}
    mode = {name: float(np.mean(values)) for name, values in sorted(values_by_mode.items())}
    dataset = {
        name: float(np.mean(values)) for name, values in sorted(values_by_dataset.items())
    }
    return {
        "definition": "generation=token_f1; all structured/short modes=task_correct",
        "macro_dataset_task": float(np.mean(list(task.values()))),
        "macro_answer_mode": float(np.mean(list(mode.values()))),
        "micro": float(np.mean([value for values in values_by_task.values() for value in values])),
        "dataset_task": task,
        "answer_mode": mode,
        "dataset": dataset,
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    samples: list[VisionLanguageSample],
    metadata: list[dict[str, Any]],
    contracts: list[AnswerContract],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any] | None] = [None] * len(samples)
    per_sample_loads = []
    routed_tasks = []
    routed_modalities = []
    positions_by_mode: dict[str, list[int]] = defaultdict(list)
    for position, contract in enumerate(contracts):
        positions_by_mode[contract.answer_mode].append(position)

    model.eval()
    for mode, positions in sorted(positions_by_mode.items()):
        formal_prompts = [
            build_formal_prompt(
                contracts[position].question,
                answer_mode=mode,
                options=contracts[position].options,
                valid_letters=contracts[position].valid_letters,
            )
            for position in positions
        ]
        prompted = [
            VisionLanguageSample(samples[position].stage2, prompt.user, samples[position].answer)
            for position, prompt in zip(positions, formal_prompts)
        ]
        loader = DataLoader(
            prompted,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=VisionLanguageCollator(vocabulary),
        )
        offset = 0
        max_new_tokens = formal_prompts[0].max_new_tokens
        for batch in loader:
            batch_positions = positions[offset : offset + len(batch.answers)]
            batch_prompts = formal_prompts[offset : offset + len(batch.answers)]
            offset += len(batch.answers)
            batch = batch.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(batch)
            predictions = model.generate(batch, max_new_tokens=max_new_tokens)
            diagnostics = output.get("moe_diagnostics")
            if diagnostics is None or not diagnostics["layers"]:
                raise RuntimeError("answer-mode evaluation requires routing diagnostics")
            loads = torch.tensor(
                [layer["per_sample_load"] for layer in diagnostics["layers"]]
            ).mean(dim=0)
            per_sample_loads.append(loads)
            routed_tasks.append(
                batch.stage2.task_ids.masked_fill(~batch.stage2.task_mask, -1).cpu()
            )
            routed_modalities.append(v1.dominant_modality(batch))
            for local, (position, prediction, prompt) in enumerate(
                zip(batch_positions, predictions, batch_prompts)
            ):
                contract = contracts[position]
                item = metadata[position]
                rows[position] = {
                    "sample_id": samples[position].stage2.sample_id,
                    "dataset": str(item["dataset"]),
                    "task_category": contract.task_category,
                    "task_id": int(item["task_id"]),
                    "answer_mode": contract.answer_mode,
                    "prediction": prediction,
                    "reference": samples[position].answer,
                    "options": list(contract.options),
                    "valid_letters": list(contract.valid_letters),
                    "prompt_sha256": hashlib.sha256(prompt.user.encode()).hexdigest(),
                    "max_new_tokens": prompt.max_new_tokens,
                    "matched_language_loss": float(
                        output["per_sample_language_loss"][local].float().cpu()
                    ),
                }
        if offset != len(positions):
            raise RuntimeError(f"answer-mode evaluation lost {mode} samples")

    if any(row is None for row in rows):
        raise RuntimeError("answer-mode evaluation did not fill every Development row")
    completed_rows = [row for row in rows if row is not None]
    per_sample_load = torch.cat(per_sample_loads)
    routing = expert_load_statistics(per_sample_load.mean(dim=0))
    routing.update(
        {
            "task_expert_mutual_information": group_expert_mutual_information(
                torch.cat(routed_tasks), per_sample_load
            ),
            "modality_expert_mutual_information": group_expert_mutual_information(
                torch.cat(routed_modalities), per_sample_load
            ),
        }
    )
    return completed_rows, routing


def grouped_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    overall = score_prediction_rows(rows)
    by_mode = {
        mode: score_prediction_rows(selected)
        for mode, selected in sorted(
            (
                mode,
                [row for row in rows if row["answer_mode"] == mode],
            )
            for mode in {str(row["answer_mode"]) for row in rows}
        )
    }
    by_dataset = {
        dataset: score_prediction_rows(selected)
        for dataset, selected in sorted(
            (
                dataset,
                [row for row in rows if row["dataset"] == dataset],
            )
            for dataset in {str(row["dataset"]) for row in rows}
        )
    }
    return {
        "overall": overall,
        "by_answer_mode": by_mode,
        "by_dataset": by_dataset,
        "primary": _primary_summary(overall),
    }


def paired_primary_comparison(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    def with_primary(metrics: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                **row,
                "primary_score": float(
                    row["token_f1"]
                    if row["answer_mode"] == "generation"
                    else row["task_correct"]
                ),
            }
            for row in metrics["overall"]["per_sample"]
        ]

    candidate_rows = with_primary(candidate)
    baseline_rows = with_primary(baseline)
    bootstrap = paired_stratified_bootstrap(
        candidate_rows,
        baseline_rows,
        metric="primary_score",
        repeats=repeats,
        seed=seed,
    )
    candidate_by_id = {row["sample_id"]: row for row in candidate_rows}
    baseline_by_id = {row["sample_id"]: row for row in baseline_rows}
    if candidate_by_id.keys() != baseline_by_id.keys():
        raise ValueError("candidate and baseline Development identities differ")
    differences_by_mode: dict[str, list[float]] = defaultdict(list)
    for sample_id, row in candidate_by_id.items():
        other = baseline_by_id[sample_id]
        if row["answer_mode"] != other["answer_mode"]:
            raise ValueError("candidate and baseline answer modes differ")
        differences_by_mode[str(row["answer_mode"])].append(
            float(row["primary_score"]) - float(other["primary_score"])
        )
    return {
        "candidate_macro_dataset_task": candidate["primary"]["macro_dataset_task"],
        "baseline_macro_dataset_task": baseline["primary"]["macro_dataset_task"],
        "macro_dataset_task_difference": (
            candidate["primary"]["macro_dataset_task"]
            - baseline["primary"]["macro_dataset_task"]
        ),
        "paired_macro_dataset_task_bootstrap": bootstrap,
        "mean_paired_difference_by_answer_mode": {
            mode: float(np.mean(values))
            for mode, values in sorted(differences_by_mode.items())
        },
    }


def main() -> None:
    args = parse_args()
    protocol, audit, training_protocol, training_result = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    spectral_audit = verify_spectral_sources(
        Path(audit["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, development_loader_audit = load_development_data(
        training_protocol, spectral_audit
    )
    resolved_index_path = Path(audit["artifacts"]["resolved_index"]["path"])
    contracts, source_audit = resolve_contracts(samples, metadata, resolved_index_path)
    source_audit["spectral"] = spectral_audit

    device = torch.device("cuda")
    w22o_protocol = json.loads(
        v1.resolve_workspace_path(training_protocol["parents"]["w22o_protocol"]["path"])
        .read_text()
    )
    model, wrappers, model_audit = build_composite_model(
        w22o_protocol,
        v1.resolve_workspace_path(training_protocol["parents"]["w22r_checkpoint"]["path"]),
        device,
    )
    if len(wrappers) != 12:
        raise RuntimeError("W24 answer-mode evaluator expected twelve residual wrappers")
    model.requires_grad_(False).eval()
    vocabulary = ConceptVocabulary.load(
        v1.resolve_workspace_path(
            training_protocol["training_inputs"]["concept_vocabulary"]["path"]
        )
    )
    baseline_rows, baseline_routing = evaluate(
        model,
        samples,
        metadata,
        contracts,
        vocabulary,
        device,
        int(protocol["execution"]["batch_size"]),
    )
    baseline_metrics = grouped_metrics(baseline_rows)

    checkpoint_path = Path(audit["artifacts"]["checkpoint"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("format_version") != 2
        or checkpoint.get("protocol_sha256")
        != audit["artifacts"]["training_protocol"]["sha256"]
    ):
        raise ValueError("W24 Development checkpoint lineage mismatch")
    incompatible = model.load_state_dict(checkpoint["model_state"], strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            "W24 Development checkpoint contains unexpected tensors: "
            f"{incompatible.unexpected_keys[:3]}"
        )
    candidate_rows, candidate_routing = evaluate(
        model,
        samples,
        metadata,
        contracts,
        vocabulary,
        device,
        int(protocol["execution"]["batch_size"]),
    )
    candidate_metrics = grouped_metrics(candidate_rows)
    comparison = paired_primary_comparison(
        candidate_metrics,
        baseline_metrics,
        repeats=int(protocol["decision"]["bootstrap_repeats"]),
        seed=int(protocol["decision"]["bootstrap_seed"]),
    )
    candidate_mean_loss = float(
        np.mean([row["matched_language_loss"] for row in candidate_rows])
    )
    baseline_mean_loss = float(
        np.mean([row["matched_language_loss"] for row in baseline_rows])
    )
    decision_checks = {
        "candidate_primary_not_below_parent": (
            comparison["macro_dataset_task_difference"] >= 0.0
        ),
        "candidate_language_loss_not_above_parent": candidate_mean_loss <= baseline_mean_loss,
        "candidate_nonempty": all(str(row["prediction"]).strip() for row in candidate_rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "format_version": 1,
        "scope": "W24 frozen checkpoint source-resolved Development answer-mode evaluation",
        "status": "W24_DEVELOPMENT_ANSWER_MODE_EVALUATION_COMPLETED",
        "sample_count": len(candidate_rows),
        "answer_mode_counts": dict(
            sorted(Counter(row["answer_mode"] for row in candidate_rows).items())
        ),
        "dataset_counts": dict(
            sorted(Counter(row["dataset"] for row in candidate_rows).items())
        ),
        "audit": audit,
        "source_audit": source_audit,
        "development_loader_audit": development_loader_audit,
        "model_audit": model_audit,
        "training_result_sha256": audit["artifacts"]["training_result"]["sha256"],
        "checkpoint": audit["artifacts"]["checkpoint"],
        "metrics": {
            "candidate": candidate_metrics,
            "parent_baseline": baseline_metrics,
            "paired_comparison": comparison,
        },
        "mean_matched_language_loss": {
            "candidate": candidate_mean_loss,
            "parent_baseline": baseline_mean_loss,
            "candidate_minus_parent": candidate_mean_loss - baseline_mean_loss,
        },
        "routing": {
            "candidate": candidate_routing,
            "parent_baseline": baseline_routing,
        },
        "decision_checks": decision_checks,
        "policy_audit": {
            "partition": "development",
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_or_prompt_selection_from_test": False,
            "parent_training_formal_test_forwards": training_result["policy_audit"][
                "formal_test_forwards"
            ],
        },
        "predictions": {
            "candidate": candidate_rows,
            "parent_baseline": baseline_rows,
        },
    }
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "sample_count": report["sample_count"],
                "answer_mode_counts": report["answer_mode_counts"],
                "candidate_primary": candidate_metrics["primary"],
                "parent_primary": baseline_metrics["primary"],
                "paired_comparison": comparison,
                "decision_checks": decision_checks,
                "routing": report["routing"],
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
