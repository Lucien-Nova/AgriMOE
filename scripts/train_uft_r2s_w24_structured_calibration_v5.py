#!/usr/bin/env python3
"""Continue the frozen W24 v4 candidate with Train-only structured calibration.

The runner keeps every retained/formal input unavailable.  It reloads the frozen
v4 Development-only checkpoint, converts the audited Train/Development samples to
the same source-resolved answer prompts used by the Development scorer, and uses
answer-mode-balanced sampling.  Non-Router phases use micro-batch one; the Router
phase keeps multi-sample batches so task-MI remains trainable.
"""

from __future__ import annotations

import collections
import copy
import gc
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

import torch

from agrimoe.data import VisionLanguageSample
from agrimoe.data.formal import (
    file_sha256,
    formal_text_sha256,
    load_formal_source_records,
)
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import build_formal_prompt
from scripts import evaluate_uft_r2s_w24_development_answer_modes as answer_common
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts import train_uft_r2s_w24_progressive_unfreeze_v2 as v2
from scripts import train_uft_r2s_w24_semantic_progress_v4 as v4
from scripts import train_uft_r2s_w24_semantic_progress_v4_retry as retry_v4

EXPECTED_STATUS = "W24_V5_SOURCE_RESOLVED_STRUCTURED_CALIBRATION_PREREGISTERED"
EXPECTED_V4_CHECKPOINT_STATUS = (
    "W24_V4_FULL_SEMANTIC_SPLIT_ROUTER_ENGINEERING_RETRY_PREREGISTERED"
)
ANSWER_MODES = ("choice", "generation", "numeric", "numeric_range", "short")

BASE_LOAD_TRAINING_DATA = v1.load_training_data
BASE_SAMPLE_ORDER = v1.sample_order
BASE_BUILD_SCHEDULE = v2.build_schedule
BASE_BUILD_MODEL = v4.build_semantic_composite_model
BASE_SEMANTIC_PROGRESS_PAYLOAD = v4.semantic_progress_payload
BASE_VALIDATE_SEMANTIC_RESUME = v4.validate_semantic_resume

_PROTOCOL: dict[str, Any] | None = None
_PHASE_BY_EPOCH: dict[int, dict[str, Any]] = {}
_SAMPLING_AUDIT: dict[str, dict[str, Any]] = {}


def _resolve_index_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (v1.CODE_ROOT / path).resolve()


def _visual_contracts(
    resolved_index_path: Path, partition: str
) -> dict[str, answer_common.AnswerContract]:
    """Resolve one allowed partition while checking every source hash in its lineage."""

    if partition not in {"train", "development"}:
        raise ValueError(f"v5 forbids source partition: {partition}")
    index = json.loads(resolved_index_path.read_text())
    if not index.get("passed") or set(index.get("partitions", {})) != {
        "train",
        "development",
    }:
        raise ValueError("v5 resolved index is not Train/Development-only")
    specification = index["partitions"][partition]
    records_path = _resolve_index_path(specification["path"])
    if sha256_file(records_path) != specification["sha256"]:
        raise ValueError(f"v5 {partition} resolved-record SHA-256 mismatch")
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line]
    if len(records) != int(specification["record_count"]):
        raise ValueError(f"v5 {partition} resolved-record count changed")
    if any(record.get("partition") != partition for record in records):
        raise ValueError(f"v5 {partition} index contains another partition")

    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for record in records:
        grouped[str(record["manifest"])].append(record)
    contracts: dict[str, answer_common.AnswerContract] = {}
    for manifest_value, selected in sorted(grouped.items()):
        manifest_path = _resolve_index_path(manifest_value)
        declared_hashes = {str(record["manifest_sha256"]) for record in selected}
        if len(declared_hashes) != 1 or file_sha256(manifest_path) not in declared_hashes:
            raise ValueError(f"v5 {partition} manifest SHA-256 mismatch: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        dataset = str(manifest["dataset"])
        if manifest.get("partition") != partition:
            raise ValueError(f"v5 source manifest is not {partition}: {manifest_path}")
        source_paths = []
        for source_value, expected_sha in sorted(manifest["source_files"].items()):
            source_path = Path(source_value).resolve()
            if file_sha256(source_path) != expected_sha:
                raise ValueError(f"v5 source SHA-256 mismatch: {source_path}")
            source_paths.append(source_path)

        source_records: dict[str, dict[str, Any]] = {}
        if dataset == "PlantExpertVQA":
            source_records = load_formal_source_records(
                dataset,
                partition,
                [path for path in source_paths if path.suffix == ".parquet"],
            )
        elif dataset == "EarthVQA":
            prefixes = {
                str(record["question_id"]).split(":", 1)[0].casefold()
                for record in selected
            }
            if len(prefixes) != 1:
                raise ValueError(f"v5 EarthVQA {partition} spans source splits")
            source_records = load_formal_source_records(
                dataset,
                prefixes.pop(),
                [path for path in source_paths if path.suffix == ".json"],
            )

        for record in selected:
            sample_id = str(record["sample_id"])
            if sample_id in contracts:
                raise ValueError(f"v5 duplicate sample ID: {sample_id}")
            if dataset in {"AgroInstruct", "CDDM"}:
                contract = answer_common.AnswerContract(
                    question=str(record["question"]),
                    answer_mode="generation",
                    task_category=str(record["task"]),
                )
            else:
                source = source_records.get(str(record["question_id"]))
                if source is None:
                    raise ValueError(f"v5 source question is missing: {sample_id}")
                if (
                    formal_text_sha256(source["question"]) != record["question_sha256"]
                    or formal_text_sha256(source["answer"]) != record["answer_sha256"]
                ):
                    raise ValueError(f"v5 source text hash mismatch: {sample_id}")
                contract = answer_common.AnswerContract(
                    question=str(source["question"]),
                    answer_mode=str(source["answer_mode"]),
                    task_category=str(record["task"]),
                    options=tuple(source["options"]),
                    valid_letters=tuple(source["valid_letters"]),
                )
            contracts[sample_id] = contract
    return contracts


def resolve_partition_contracts(
    samples: Sequence[VisionLanguageSample],
    metadata: Sequence[dict[str, Any]],
    resolved_index_path: Path,
    partition: str,
    *,
    require_complete: bool = False,
) -> list[answer_common.AnswerContract]:
    visual = _visual_contracts(resolved_index_path, partition)
    contracts = []
    observed_visual: set[str] = set()
    for sample, item in zip(samples, metadata):
        sample_id = sample.stage2.sample_id
        if str(item["dataset"]) in answer_common.VISUAL_DATASETS:
            if sample_id not in visual:
                raise ValueError(f"v5 sample lacks a source contract: {sample_id}")
            contract = visual[sample_id]
            observed_visual.add(sample_id)
        else:
            contract = answer_common._spectral_contract(sample, int(item["task_id"]))
        if contract.answer_mode not in ANSWER_MODES:
            raise ValueError(f"v5 unsupported answer mode: {contract.answer_mode}")
        contracts.append(contract)
    if require_complete and observed_visual != visual.keys():
        raise ValueError("v5 full Development visual contract set changed")
    return contracts


def structured_target(answer: str, contract: answer_common.AnswerContract) -> str:
    target = str(answer).strip()
    if contract.answer_mode == "choice":
        target = target.upper()
        if target not in contract.valid_letters:
            raise ValueError(f"v5 choice target is not a valid option: {target!r}")
    if not target:
        raise ValueError("v5 structured target must be non-empty")
    return target


def prompt_partition(
    samples: Sequence[VisionLanguageSample],
    metadata: Sequence[dict[str, Any]],
    contracts: Sequence[answer_common.AnswerContract],
) -> tuple[list[VisionLanguageSample], list[dict[str, Any]]]:
    prompted: list[VisionLanguageSample] = []
    enriched: list[dict[str, Any]] = []
    for sample, item, contract in zip(samples, metadata, contracts):
        prompt = build_formal_prompt(
            contract.question,
            answer_mode=contract.answer_mode,
            options=contract.options,
            valid_letters=contract.valid_letters,
        )
        prompted.append(
            VisionLanguageSample(
                sample.stage2,
                prompt.user,
                structured_target(sample.answer, contract),
            )
        )
        enriched.append(
            {
                **item,
                "answer_mode": contract.answer_mode,
                "formal_prompt_sha256": hashlib.sha256(prompt.user.encode()).hexdigest(),
            }
        )
    return prompted, enriched


def load_structured_training_data(
    protocol: dict[str, Any], mode: str
) -> tuple[dict[str, list[VisionLanguageSample]], dict[str, list[dict[str, Any]]]]:
    samples, metadata = BASE_LOAD_TRAINING_DATA(protocol, mode)
    resolved_path = v1.resolve_workspace_path(
        protocol["training_inputs"]["resolved_records_index"]["path"]
    )
    for partition in ("train", "development"):
        contracts = resolve_partition_contracts(
            samples[partition],
            metadata[partition],
            resolved_path,
            partition,
            require_complete=mode == "development",
        )
        samples[partition], metadata[partition] = prompt_partition(
            samples[partition], metadata[partition], contracts
        )
    return samples, metadata


def _mode_quotas(epoch_size: int, weights: dict[str, float]) -> dict[str, int]:
    if set(weights) != set(ANSWER_MODES):
        raise ValueError("v5 sampler weights must cover every frozen answer mode")
    if epoch_size < len(weights) or any(float(value) <= 0 for value in weights.values()):
        raise ValueError("v5 sampler needs positive quotas for every answer mode")
    total = math.fsum(float(value) for value in weights.values())
    if not math.isclose(total, 1.0, abs_tol=1e-9):
        raise ValueError(f"v5 answer-mode weights must sum to one, got {total}")
    raw = {mode: epoch_size * float(weights[mode]) for mode in ANSWER_MODES}
    quotas = {mode: math.floor(value) for mode, value in raw.items()}
    remainder = epoch_size - sum(quotas.values())
    order = sorted(ANSWER_MODES, key=lambda mode: (-(raw[mode] - quotas[mode]), mode))
    for mode in order[:remainder]:
        quotas[mode] += 1
    return quotas


def answer_mode_balanced_order(
    metadata: Sequence[dict[str, Any]],
    epoch_size: int,
    seed: int,
    epoch: int,
    weights: dict[str, float],
    *,
    micro_batch_size: int,
    require_multitask_batches: bool,
) -> tuple[list[int], dict[str, Any]]:
    """Interleave modes and rotate dataset/task/modality strata deterministically."""

    generator = random.Random(seed + epoch)
    buckets: dict[str, dict[tuple[str, int, tuple[int, ...]], list[int]]] = {
        mode: collections.defaultdict(list) for mode in ANSWER_MODES
    }
    for index, item in enumerate(metadata):
        mode = str(item.get("answer_mode", ""))
        if mode not in buckets:
            raise ValueError(f"v5 metadata has an invalid answer mode: {mode!r}")
        key = (
            str(item["dataset"]),
            int(item["task_id"]),
            tuple(int(value) for value in item["modality_ids"]),
        )
        buckets[mode][key].append(index)
    missing = [mode for mode, values in buckets.items() if not values]
    if missing:
        raise ValueError(f"v5 sampler has empty answer modes: {missing}")

    quotas = _mode_quotas(epoch_size, weights)
    remaining = dict(quotas)
    used = {mode: 0 for mode in ANSWER_MODES}
    modes = []
    for position in range(epoch_size):
        available = [mode for mode in ANSWER_MODES if remaining[mode] > 0]
        mode = max(
            available,
            key=lambda value: (
                (position + 1) * quotas[value] / epoch_size - used[value],
                -ANSWER_MODES.index(value),
            ),
        )
        modes.append(mode)
        remaining[mode] -= 1
        used[mode] += 1

    strata = {mode: sorted(values) for mode, values in buckets.items()}
    for values in strata.values():
        generator.shuffle(values)
    cursors = {mode: 0 for mode in ANSWER_MODES}
    order: list[int] = []
    active_tasks: set[int] = set()
    for position, mode in enumerate(modes):
        if position % micro_batch_size == 0:
            active_tasks.clear()
        values = strata[mode]
        candidates = [
            offset
            for offset in range(len(values))
            if values[(cursors[mode] + offset) % len(values)][1] not in active_tasks
        ]
        offset = candidates[0] if candidates else 0
        cursor = (cursors[mode] + offset) % len(values)
        key = values[cursor]
        cursors[mode] = (cursor + 1) % len(values)
        records = buckets[mode][key]
        index = records[generator.randrange(len(records))]
        order.append(index)
        active_tasks.add(int(metadata[index]["task_id"]))

    eligible = []
    for start in range(0, len(order), micro_batch_size):
        batch = order[start : start + micro_batch_size]
        if len(batch) == micro_batch_size:
            eligible.append(len({int(metadata[index]["task_id"]) for index in batch}) >= 2)
    eligible_rate = float(sum(eligible) / len(eligible)) if eligible else 0.0
    if require_multitask_batches and eligible_rate < 0.5:
        raise ValueError(f"v5 Router sampling task-MI eligible rate is {eligible_rate:.6f}")
    audit = {
        "answer_mode_counts": dict(sorted(collections.Counter(modes).items())),
        "answer_mode_quotas": dict(sorted(quotas.items())),
        "unique_sample_count": len(set(order)),
        "task_mi_eligible_batch_rate": eligible_rate,
        "sample_count": len(order),
    }
    return order, audit


def build_v5_schedule(protocol: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    schedule = BASE_BUILD_SCHEDULE(protocol, mode)
    _PHASE_BY_EPOCH.clear()
    for item in schedule:
        phase = item["phase"]
        router = "router" in phase["train_roles"]
        if router and int(item["micro_batch_size"]) < 2:
            raise ValueError("v5 Router phases require multi-sample micro-batches")
        if not router and int(item["micro_batch_size"]) != 1:
            raise ValueError("v5 non-Router phases require micro_batch_size=1")
        if phase.get("sampling_policy") != "source_resolved_answer_mode_balanced":
            raise ValueError("v5 phases require the frozen answer-mode sampler")
        _PHASE_BY_EPOCH[int(item["global_epoch"])] = {
            **phase,
            "effective_micro_batch_size": int(item["micro_batch_size"]),
        }
    return schedule


def v5_sample_order(
    metadata: Sequence[dict[str, Any]], epoch_size: int, seed: int, epoch: int
) -> list[int]:
    phase = _PHASE_BY_EPOCH.get(epoch)
    if phase is None:
        raise ValueError(f"v5 sampler has no registered phase for epoch {epoch}")
    order, audit = answer_mode_balanced_order(
        metadata,
        epoch_size,
        seed,
        epoch,
        {name: float(value) for name, value in phase["answer_mode_weights"].items()},
        micro_batch_size=int(phase["effective_micro_batch_size"]),
        require_multitask_batches="router" in phase["train_roles"],
    )
    _SAMPLING_AUDIT[f"{phase['name']}::epoch_{epoch}"] = audit
    return order


def build_v5_model(
    w22o_protocol: dict[str, Any], adapter_path: Path, device: torch.device
) -> tuple[torch.nn.Module, list[torch.nn.Module], dict[str, Any]]:
    if _PROTOCOL is None:
        raise RuntimeError("v5 model construction has no loaded protocol")
    model, wrappers, audit = BASE_BUILD_MODEL(w22o_protocol, adapter_path, device)
    checkpoint_spec = _PROTOCOL["parents"]["v4_checkpoint"]
    checkpoint_path = v1.resolve_workspace_path(checkpoint_spec["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    expected_protocol_sha = str(_PROTOCOL["parents"]["v4_protocol"]["sha256"])
    if (
        checkpoint.get("format_version") != 2
        or checkpoint.get("protocol_sha256") != expected_protocol_sha
    ):
        raise ValueError("v5 frozen v4 checkpoint lineage mismatch")
    state = checkpoint.get("model_state")
    if not isinstance(state, dict) or not state:
        raise ValueError("v5 frozen v4 checkpoint has no model state")
    model_state = model.state_dict()
    mismatches = [
        name
        for name, value in state.items()
        if name not in model_state or tuple(value.shape) != tuple(model_state[name].shape)
    ]
    if mismatches:
        raise ValueError(f"v5 frozen v4 tensor mismatch: {mismatches[:3]}")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError("v5 frozen v4 checkpoint contains unexpected tensors")
    parent_audit = {
        "path": str(checkpoint_path.resolve()),
        "sha256": sha256_file(checkpoint_path),
        "tensor_count": len(state),
        "parameter_count": sum(int(value.numel()) for value in state.values()),
        "missing_frozen_parent_tensor_count": len(incompatible.missing_keys),
    }
    del checkpoint, state, model_state
    gc.collect()
    return model, wrappers, {**audit, "v4_parent_checkpoint": parent_audit}


def v5_progress_payload(*args: Any, **kwargs: Any) -> dict[str, Any]:
    payload = BASE_SEMANTIC_PROGRESS_PAYLOAD(*args, **kwargs)
    payload["structured_sampling_audit"] = copy.deepcopy(_SAMPLING_AUDIT)
    return payload


def validate_v5_resume(
    state: dict[str, Any], audit: dict[str, Any], mode: str, schedule_size: int
) -> None:
    BASE_VALIDATE_SEMANTIC_RESUME(state, audit, mode, schedule_size)
    sampling_audit = state.get("structured_sampling_audit")
    if not isinstance(sampling_audit, dict) or not sampling_audit:
        raise ValueError("v5 resume lacks structured sampling audit state")
    _SAMPLING_AUDIT.clear()
    _SAMPLING_AUDIT.update(copy.deepcopy(sampling_audit))


def finalize_v5_result(output_dir: Path, mode: str) -> dict[str, Any] | None:
    result_path = output_dir / "result.json"
    if not result_path.is_file() or _PROTOCOL is None:
        return None
    result = json.loads(result_path.read_text())
    phases = _PROTOCOL["training"]["phases"]
    checks = dict(result.get("checks", {}))
    checks.update(
        {
            "source_resolved_answer_modes_sampled": bool(_SAMPLING_AUDIT)
            and all(
                set(item["answer_mode_counts"]) == set(ANSWER_MODES)
                and item["answer_mode_counts"] == item["answer_mode_quotas"]
                for item in _SAMPLING_AUDIT.values()
            ),
            "non_router_micro_batch_one": all(
                int(phase["micro_batch_size"]) == 1
                for phase in phases
                if "router" not in phase["train_roles"]
            ),
            "router_micro_batch_multisample": all(
                int(phase["micro_batch_size"]) >= 2
                for phase in phases
                if "router" in phase["train_roles"]
            ),
            "router_sampler_task_mi_capable": all(
                item["task_mi_eligible_batch_rate"] >= 0.5
                for name, item in _SAMPLING_AUDIT.items()
                if "router" in name
            ),
            "formal_test_forwards_still_zero": result.get("policy_audit", {}).get(
                "formal_test_forwards"
            )
            == 0,
        }
    )
    passed = bool(checks) and all(checks.values())
    status = (
        "W24_V5_SMOKE_PASSED"
        if mode == "smoke" and passed
        else "W24_V5_DEVELOPMENT_COMPLETED"
        if mode == "development" and passed
        else "W24_V5_GATES_FAILED"
    )
    result.update(
        {
            "format_version": 5,
            "status": status,
            "runner_revision": 5,
            "checks": checks,
            "structured_sampling_audit": copy.deepcopy(_SAMPLING_AUDIT),
        }
    )
    atomic_write_json(result_path, result)
    return result


def main() -> None:
    global _PROTOCOL
    args = v2.parse_args()
    _PROTOCOL = json.loads(args.protocol.read_text())
    _SAMPLING_AUDIT.clear()
    originals = {
        "status": v4.EXPECTED_STATUS,
        "apply": v4.apply_semantic_phase_contract,
        "evaluate": v4.evaluate_full_semantic,
        "builder": v4.build_semantic_composite_model,
        "progress": v4.semantic_progress_payload,
        "resume": v4.validate_semantic_resume,
        "load": v1.load_training_data,
        "sample": v1.sample_order,
        "schedule": v2.build_schedule,
    }
    v4.EXPECTED_STATUS = EXPECTED_STATUS
    v4.apply_semantic_phase_contract = retry_v4.apply_revision4_semantic_phase_contract
    v4.evaluate_full_semantic = retry_v4.evaluate_revision4_full_semantic
    v4.build_semantic_composite_model = build_v5_model
    v4.semantic_progress_payload = v5_progress_payload
    v4.validate_semantic_resume = validate_v5_resume
    v1.load_training_data = load_structured_training_data
    v1.sample_order = v5_sample_order
    v2.build_schedule = build_v5_schedule
    try:
        v4.main()
    finally:
        v4.EXPECTED_STATUS = originals["status"]
        v4.apply_semantic_phase_contract = originals["apply"]
        v4.evaluate_full_semantic = originals["evaluate"]
        v4.build_semantic_composite_model = originals["builder"]
        v4.semantic_progress_payload = originals["progress"]
        v4.validate_semantic_resume = originals["resume"]
        v1.load_training_data = originals["load"]
        v1.sample_order = originals["sample"]
        v2.build_schedule = originals["schedule"]
    result = finalize_v5_result(args.output_dir, args.mode)
    if result is not None:
        print(json.dumps({"status": result["status"], "checks": result["checks"]}, indent=2))


if __name__ == "__main__":
    main()
