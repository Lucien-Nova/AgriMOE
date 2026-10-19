#!/usr/bin/env python3
"""Build leakage-gated, Train-only manifests for AgriMoE full-scale training.

The script is deliberately CPU-only.  Evaluation manifests are opened only as
identity/hash denylists; their answers and model predictions are never loaded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as parquet

from agrimoe.data.stage4_cache import (
    atomic_write_json,
    sha256_file,
    write_jsonl_atomic,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/formal_comparisons/stage3/agrimoe_fullscale_training_gpu5_v1.json"
DEFAULT_FORMAL_TEST_CONFIG = (
    ROOT / "configs/formal_comparisons/stage3/agrimoe_track_b_formal_test_v1.json"
)
DEFAULT_SICKLE_SPLIT = ROOT / "outputs/stage3_sickle_internal_protocol_v1/split_manifest.json"
DEFAULT_AGVISION_EXCLUSIONS = (
    ROOT / "outputs/uft_data_audit_v2/agriculture_vision_train_exclusions.json"
)
DEFAULT_AGVISION_REPORT = (
    ROOT / "outputs/uft_data_finalization_v1/agriculture_vision_train_report.json"
)

EXPECTED_STATUS = "AGRIMOE_FULLSCALE_GPU5_V1_AUTHORIZED"
EXPECTED_FORMAL_TEST_SHA256 = "4c9fe030bccc88c5d770ab7a455f206d21c66821b2ee20ce83109d3977ef2f89"
EXPECTED_SICKLE_SPLIT_SHA256 = "9c16fe2ac45971ec4ebcd121897b30b7027f4ead99dc5c3685ee99fb0ab84f73"
EXPECTED_AGVISION_EXCLUSIONS_SHA256 = (
    "2d31655277e7dcda5685072afb15fb24fd9357790e9eaad7e786543f7c5a287e"
)
EXPECTED_AGVISION_REPORT_SHA256 = (
    "cb07448a39b592e625cb29bd2c174a21dd75a8aa1b171b69436c54d02786fc69"
)

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_RECORD_FIELDS = (
    "dataset",
    "sample_id",
    "question_id",
    "visual_group_id",
    "task_id",
    "task",
    "answer_mode",
    "modality",
    "question",
    "answer",
    "options",
    "valid_letters",
    "content_sha256",
)
RECONSTRUCTION_FIELDS = {
    "source_index",
    "image_path",
    "rgb_path",
    "nir_path",
    "patch_id",
    "plot_id",
    "scene",
    "row",
    "column",
}
FORBIDDEN_EVALUATION_FIELDS = {
    "answer",
    "answers",
    "reference",
    "references",
    "prediction",
    "predictions",
    "model_output",
}

PLANT_CATEGORY_TO_TASK = {
    "Existence & Sanity Check": ("health_assessment", 2, "short"),
    "Plant Species Identification": ("plant_identification", 1, "short"),
    "General Health Assessment": ("health_assessment", 2, "short"),
    "Visual Attribute Grounding": ("visual_symptom_analysis", 4, "generation"),
    "Detailed Verification": ("visual_symptom_analysis", 4, "generation"),
    "Specific Disease Identification": ("disease_identification", 3, "generation"),
    "Comprehensive Description": ("visual_description", 0, "generation"),
    "Causal Reasoning": ("diagnostic_reasoning", 5, "generation"),
    "Counterfactual Reasoning": ("diagnostic_reasoning", 5, "generation"),
}
PLANT_CATEGORY_QUOTAS = {
    "Existence & Sanity Check": 780,
    "Plant Species Identification": 9_220,
    "General Health Assessment": 9_000,
    "Visual Attribute Grounding": 8_000,
    "Detailed Verification": 9_000,
    "Specific Disease Identification": 12_000,
    "Comprehensive Description": 10_000,
    "Causal Reasoning": 11_000,
    "Counterfactual Reasoning": 11_000,
}

AGVISION_CLASSES = (
    "double_plant",
    "drydown",
    "endrow",
    "nutrient_deficiency",
    "planter_skip",
    "storm_damage",
    "water",
    "waterway",
    "weed_cluster",
)
AGVISION_TASKS = {
    "anomaly_presence": (2, "short"),
    "anomaly_multilabel_identification": (3, "multi_choice"),
    "anomaly_region_description": (8, "short"),
    "anomaly_area_bin": (7, "short"),
}

BIGEARTHNET_AGRICULTURAL_CLASSES = (
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
)
SENTINEL2_BANDS = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B11",
    "B12",
)


class CapacityError(ValueError):
    """Raised when unique visual groups cannot meet a frozen task quota."""


@dataclass(frozen=True)
class TaskSpec:
    dataset: str
    quota_key: str
    task: str
    task_id: int
    answer_mode: str
    quota: int


@dataclass(frozen=True)
class ManifestProtocol:
    namespace: str
    shard_count: int
    records_per_shard: int
    dataset_quotas: Mapping[str, int]
    per_shard_dataset_quotas: Mapping[str, int]
    answer_mode_quotas: Mapping[str, int]
    task_specs: tuple[TaskSpec, ...]

    def validate(self) -> None:
        if self.shard_count <= 0 or self.records_per_shard <= 0:
            raise ValueError("shard count and shard size must be positive")
        if set(self.dataset_quotas) != set(self.per_shard_dataset_quotas):
            raise ValueError("aggregate and per-shard dataset keys differ")
        for dataset, per_shard in self.per_shard_dataset_quotas.items():
            if self.dataset_quotas[dataset] != per_shard * self.shard_count:
                raise ValueError(f"{dataset} aggregate/per-shard quotas disagree")
        task_keys = [(item.dataset, item.quota_key) for item in self.task_specs]
        if len(task_keys) != len(set(task_keys)):
            raise ValueError("task quota keys must be unique within a dataset")
        task_dataset_counts = Counter()
        task_mode_counts = Counter()
        for item in self.task_specs:
            if item.quota < 0:
                raise ValueError("task quotas cannot be negative")
            task_dataset_counts[item.dataset] += item.quota
            task_mode_counts[item.answer_mode] += item.quota
        if dict(task_dataset_counts) != dict(self.dataset_quotas):
            raise ValueError("task quotas do not sum to the dataset quotas")
        for mode, quota in self.answer_mode_quotas.items():
            if task_mode_counts[mode] != quota:
                raise ValueError(f"answer-mode quota differs for {mode}")
        undeclared = set(task_mode_counts).difference(self.answer_mode_quotas)
        if undeclared:
            raise ValueError(f"undeclared answer modes: {sorted(undeclared)}")
        if sum(self.dataset_quotas.values()) != self.records_per_shard * self.shard_count:
            raise ValueError("total dataset quota differs from the shard shape")


@dataclass
class IdentityBoundary:
    name: str
    dataset_names: set[str] = field(default_factory=set)
    qualified_sample_ids: set[str] = field(default_factory=set)
    qualified_question_ids: set[str] = field(default_factory=set)
    visual_group_ids: set[str] = field(default_factory=set)
    content_sha256s: set[str] = field(default_factory=set)
    component_sha256s: set[str] = field(default_factory=set)
    question_sha256s: set[str] = field(default_factory=set)
    image_question_sha256s: set[str] = field(default_factory=set)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add(
        self,
        *,
        dataset: str,
        sample_id: str = "",
        question_id: str = "",
        visual_group_id: str = "",
        content_sha256: str = "",
        component_sha256s: Iterable[str] = (),
        question_sha256: str = "",
    ) -> None:
        self.dataset_names.add(dataset)
        if sample_id:
            self.qualified_sample_ids.add(qualified_id(dataset, sample_id))
        if question_id:
            self.qualified_question_ids.add(qualified_id(dataset, question_id))
        if visual_group_id:
            self.visual_group_ids.add(visual_group_id)
        if content_sha256:
            self.content_sha256s.add(content_sha256)
        components = {value for value in component_sha256s if value}
        self.component_sha256s.update(components)
        if question_sha256:
            self.question_sha256s.add(question_sha256)
            for digest in components | ({content_sha256} if content_sha256 else set()):
                self.image_question_sha256s.add(stable_digest("image-question", digest, question_sha256))


@dataclass
class IdentityIndex:
    dataset_names: set[str]
    qualified_sample_ids: set[str]
    qualified_question_ids: set[str]
    visual_group_ids: set[str]
    content_sha256s: set[str]
    component_sha256s: set[str]
    question_sha256s: set[str]
    image_question_sha256s: set[str]
    duplicate_sample_ids: set[str]
    duplicate_question_ids: set[str]
    duplicate_visual_group_ids: set[str]
    duplicate_content_visual_groups: dict[str, set[str]]
    duplicate_component_visual_groups: dict[str, set[str]]


def production_task_specs() -> tuple[TaskSpec, ...]:
    specs = [
        TaskSpec("PlantExpertVQA", category, *PLANT_CATEGORY_TO_TASK[category][:2],
                 PLANT_CATEGORY_TO_TASK[category][2], quota)
        for category, quota in PLANT_CATEGORY_QUOTAS.items()
    ]
    specs.extend(
        TaskSpec("Agriculture-Vision", task, task, task_id, mode, 2_499)
        for task, (task_id, mode) in AGVISION_TASKS.items()
    )
    specs.extend(
        (
            TaskSpec(
                "BigEarthNet-S2",
                "agricultural_land_cover_multilabel",
                "agricultural_land_cover_multilabel",
                6,
                "multi_choice",
                2_000,
            ),
            TaskSpec(
                "BigEarthNet-S2",
                "agricultural_land_cover_presence",
                "agricultural_land_cover_presence",
                7,
                "short",
                2_000,
            ),
            TaskSpec("SICKLE", "crop_identification", "crop_identification", 10, "short", 1_318),
            TaskSpec("SICKLE", "yield_numeric", "yield_numeric", 11, "numeric", 282),
            TaskSpec(
                "WHU-Hi",
                "hyperspectral_land_cover_classification",
                "hyperspectral_land_cover_classification",
                12,
                "short",
                400,
            ),
        )
    )
    return tuple(specs)


def production_protocol(config: Mapping[str, Any]) -> ManifestProtocol:
    manifest = config["manifest"]
    protocol = ManifestProtocol(
        namespace=str(manifest["selection_namespace"]),
        shard_count=int(manifest["shard_count"]),
        records_per_shard=int(manifest["records_per_shard"]),
        dataset_quotas={key: int(value) for key, value in manifest["dataset_quotas"].items()},
        per_shard_dataset_quotas={
            key: int(value) for key, value in manifest["per_shard_dataset_quotas"].items()
        },
        answer_mode_quotas={
            key: int(value) for key, value in manifest["answer_mode_quotas"].items()
        },
        task_specs=production_task_specs(),
    )
    protocol.validate()
    if sum(protocol.dataset_quotas.values()) != int(manifest["total_records"]):
        raise ValueError("config total_records differs from the frozen protocol")
    if int(manifest["unique_visual_groups"]) != int(manifest["total_records"]):
        raise ValueError("full-scale protocol requires one record per visual group")
    return protocol


def stable_digest(*parts: Any) -> str:
    digest = hashlib.sha256()
    for part in parts:
        value = str(part).encode("utf-8")
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    return digest.hexdigest()


def qualified_id(dataset: str, value: str) -> str:
    return f"{dataset}\0{value}"


def normalized_text_sha256(value: Any) -> str:
    text = " ".join(str(value or "").strip().lower().split())
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text else ""


def content_sha256_from_components(components: Mapping[str, str]) -> str:
    if not components:
        raise ValueError("content hash requires at least one component")
    ordered = sorted((str(key), str(value)) for key, value in components.items())
    for _, digest in ordered:
        if not SHA256_PATTERN.fullmatch(digest):
            raise ValueError(f"invalid component SHA-256: {digest!r}")
    if len(ordered) == 1:
        return ordered[0][1]
    return stable_digest("multimodal-content-v1", json.dumps(ordered, separators=(",", ":")))


def _candidate_records(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        return [dict(value)]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [dict(item) for item in value]
    raise TypeError("candidate task values must be a record or a sequence of records")


@dataclass
class _FlowEdge:
    target: int
    reverse: int
    capacity: int


class _Dinic:
    def __init__(self, size: int) -> None:
        self.graph: list[list[_FlowEdge]] = [[] for _ in range(size)]

    def add_edge(self, source: int, target: int, capacity: int) -> int:
        forward_index = len(self.graph[source])
        reverse_index = len(self.graph[target])
        self.graph[source].append(_FlowEdge(target, reverse_index, capacity))
        self.graph[target].append(_FlowEdge(source, forward_index, 0))
        return forward_index

    def max_flow(self, source: int, sink: int) -> int:
        total = 0
        while True:
            levels = [-1] * len(self.graph)
            levels[source] = 0
            queue = deque([source])
            while queue:
                node = queue.popleft()
                for edge in self.graph[node]:
                    if edge.capacity and levels[edge.target] < 0:
                        levels[edge.target] = levels[node] + 1
                        queue.append(edge.target)
            if levels[sink] < 0:
                return total
            positions = [0] * len(self.graph)

            def send(node: int, amount: int) -> int:
                if node == sink:
                    return amount
                while positions[node] < len(self.graph[node]):
                    edge = self.graph[node][positions[node]]
                    if edge.capacity and levels[edge.target] == levels[node] + 1:
                        pushed = send(edge.target, min(amount, edge.capacity))
                        if pushed:
                            edge.capacity -= pushed
                            self.graph[edge.target][edge.reverse].capacity += pushed
                            return pushed
                    positions[node] += 1
                return 0

            while pushed := send(source, 1 << 60):
                total += pushed


def allocate_visual_groups_to_tasks(
    candidates: Mapping[str, Mapping[str, Any]],
    task_quotas: Mapping[str, int],
    *,
    namespace: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Use a deterministic mask-compressed max-flow to assign one task per visual group."""

    quotas = {str(task): int(quota) for task, quota in task_quotas.items() if int(quota) > 0}
    if any(value < 0 for value in task_quotas.values()):
        raise ValueError("task quotas cannot be negative")
    normalized: dict[str, dict[str, list[dict[str, Any]]]] = {}
    mask_buckets: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for group_id, by_task in candidates.items():
        supported = {}
        for task, values in by_task.items():
            if task in quotas:
                records = _candidate_records(values)
                if records:
                    supported[str(task)] = records
        if not supported:
            continue
        key = str(group_id)
        normalized[key] = supported
        mask_buckets[tuple(sorted(supported))].append(key)

    masks = sorted(mask_buckets)
    tasks = sorted(quotas)
    source = 0
    mask_offset = 1
    task_offset = mask_offset + len(masks)
    sink = task_offset + len(tasks)
    flow = _Dinic(sink + 1)
    task_nodes = {task: task_offset + index for index, task in enumerate(tasks)}
    mask_task_edges: dict[tuple[tuple[str, ...], str], tuple[int, int]] = {}
    for mask_index, mask in enumerate(masks):
        node = mask_offset + mask_index
        capacity = len(mask_buckets[mask])
        flow.add_edge(source, node, capacity)
        for task in mask:
            edge_index = flow.add_edge(node, task_nodes[task], capacity)
            mask_task_edges[(mask, task)] = (node, edge_index)
    for task in tasks:
        flow.add_edge(task_nodes[task], sink, quotas[task])

    required = sum(quotas.values())
    observed = flow.max_flow(source, sink)
    eligible_capacity = {
        task: sum(len(groups) for mask, groups in mask_buckets.items() if task in mask)
        for task in tasks
    }
    if observed != required:
        raise CapacityError(
            "unique visual-group capacity gate failed: "
            f"max_flow={observed}/{required}, quotas={dict(sorted(quotas.items()))}, "
            f"eligible_capacity={eligible_capacity}"
        )

    selected: list[dict[str, Any]] = []
    assigned_counts = Counter()
    for mask in masks:
        ordered_groups = sorted(
            mask_buckets[mask],
            key=lambda group: (stable_digest(namespace, "group", group), group),
        )
        cursor = 0
        for task in tasks:
            if task not in mask:
                continue
            node, edge_index = mask_task_edges[(mask, task)]
            edge = flow.graph[node][edge_index]
            assigned = flow.graph[edge.target][edge.reverse].capacity
            for group_id in ordered_groups[cursor : cursor + assigned]:
                options = sorted(
                    normalized[group_id][task],
                    key=lambda record: (
                        stable_digest(
                            namespace,
                            "qa",
                            group_id,
                            task,
                            record.get("question_id", ""),
                            record.get("sample_id", ""),
                        ),
                        str(record.get("question_id", "")),
                    ),
                )
                record = dict(options[0])
                record["quota_key"] = task
                record["selection_rank"] = stable_digest(
                    namespace, record["dataset"], group_id, task, record["sample_id"]
                )
                selected.append(record)
                assigned_counts[task] += 1
            cursor += assigned
        if cursor > len(ordered_groups):
            raise RuntimeError("max-flow assignment exceeded a mask bucket")

    if assigned_counts != Counter(quotas):
        raise RuntimeError(f"max-flow materialization drifted: {assigned_counts} != {quotas}")
    if len({record["visual_group_id"] for record in selected}) != len(selected):
        raise RuntimeError("max-flow selected a visual group more than once")
    return selected, {
        "candidate_visual_groups": len(normalized),
        "category_mask_count": len(mask_buckets),
        "eligible_capacity": eligible_capacity,
        "target_quotas": dict(sorted(quotas.items())),
        "selected_quotas": dict(sorted(assigned_counts.items())),
        "max_flow": observed,
        "passed": True,
    }


def task_shard_allocations(
    task_specs: Sequence[TaskSpec],
    shard_count: int,
    per_shard_dataset_quotas: Mapping[str, int],
) -> dict[tuple[str, str], tuple[int, ...]]:
    """Split task quotas with rotating remainders while preserving source totals."""

    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    by_dataset: dict[str, list[TaskSpec]] = defaultdict(list)
    for specification in task_specs:
        by_dataset[specification.dataset].append(specification)
    allocations: dict[tuple[str, str], tuple[int, ...]] = {}
    for dataset, specifications in by_dataset.items():
        offset = 0
        for specification in specifications:
            base, remainder = divmod(specification.quota, shard_count)
            values = [base] * shard_count
            for index in range(remainder):
                values[(offset + index) % shard_count] += 1
            offset = (offset + remainder) % shard_count
            allocations[(dataset, specification.quota_key)] = tuple(values)
        observed = [
            sum(allocations[(dataset, item.quota_key)][index] for item in specifications)
            for index in range(shard_count)
        ]
        expected = int(per_shard_dataset_quotas[dataset])
        if observed != [expected] * shard_count:
            raise ValueError(
                f"rotating task remainders cannot preserve {dataset} per-shard quota: {observed}"
            )
    return allocations


def proportional_interleave(
    records_by_dataset: Mapping[str, Sequence[dict[str, Any]]], *, namespace: str
) -> list[dict[str, Any]]:
    """Deterministically spread each source over the whole shard."""

    total = sum(len(records) for records in records_by_dataset.values())
    events = []
    for dataset in sorted(records_by_dataset):
        records = sorted(
            (dict(record) for record in records_by_dataset[dataset]),
            key=lambda record: (
                str(record.get("selection_rank", "")),
                str(record["question_id"]),
            ),
        )
        count = len(records)
        for index, record in enumerate(records):
            position = (index + 0.5) * total / count
            tie = stable_digest(namespace, "interleave", dataset, index, record["question_id"])
            events.append((position, tie, record))
    events.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in events]


def assign_records_to_shards(
    selected: Sequence[dict[str, Any]], protocol: ManifestProtocol
) -> list[list[dict[str, Any]]]:
    protocol.validate()
    allocations = task_shard_allocations(
        protocol.task_specs, protocol.shard_count, protocol.per_shard_dataset_quotas
    )
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in selected:
        grouped[(str(record["dataset"]), str(record["quota_key"]))].append(dict(record))
    shards_by_dataset: list[dict[str, list[dict[str, Any]]]] = [
        defaultdict(list) for _ in range(protocol.shard_count)
    ]
    for specification in protocol.task_specs:
        key = (specification.dataset, specification.quota_key)
        records = sorted(
            grouped.get(key, []),
            key=lambda record: (str(record.get("selection_rank", "")), record["question_id"]),
        )
        if len(records) != specification.quota:
            raise ValueError(f"selected task quota differs for {key}: {len(records)}")
        cursor = 0
        for shard_index, count in enumerate(allocations[key]):
            shards_by_dataset[shard_index][specification.dataset].extend(
                records[cursor : cursor + count]
            )
            cursor += count
        if cursor != len(records):
            raise RuntimeError(f"sharding did not consume all records for {key}")

    shards = []
    for shard_index, by_dataset in enumerate(shards_by_dataset):
        shard = proportional_interleave(
            by_dataset, namespace=f"{protocol.namespace}|shard-{shard_index:02d}"
        )
        if len(shard) != protocol.records_per_shard:
            raise ValueError(f"shard {shard_index} has {len(shard)} records")
        counts = Counter(record["dataset"] for record in shard)
        if dict(counts) != dict(protocol.per_shard_dataset_quotas):
            raise ValueError(f"shard {shard_index} dataset quotas differ: {counts}")
        shards.append(shard)
    return shards


def _component_values(record: Mapping[str, Any]) -> tuple[str, ...]:
    values = record.get("component_sha256s", {})
    if isinstance(values, Mapping):
        return tuple(str(value) for value in values.values())
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return tuple(str(value) for value in values)
    return ()


def validate_record_schema(record: Mapping[str, Any]) -> list[str]:
    errors = []
    missing = [field for field in REQUIRED_RECORD_FIELDS if field not in record]
    if missing:
        return [f"missing required fields: {missing}"]
    for field_name in (
        "dataset",
        "sample_id",
        "question_id",
        "visual_group_id",
        "task",
        "answer_mode",
        "modality",
        "question",
        "answer",
    ):
        if not isinstance(record[field_name], str) or not record[field_name].strip():
            errors.append(f"{field_name} must be a non-empty string")
    if isinstance(record["task_id"], bool) or not isinstance(record["task_id"], int):
        errors.append("task_id must be an integer")
    if not isinstance(record["options"], list) or not isinstance(record["valid_letters"], list):
        errors.append("options and valid_letters must be lists")
    digest = str(record["content_sha256"])
    if not SHA256_PATTERN.fullmatch(digest):
        errors.append("content_sha256 must be a lowercase SHA-256")
    components = _component_values(record)
    if not components or any(not SHA256_PATTERN.fullmatch(value) for value in components):
        errors.append("component_sha256s must contain valid lowercase SHA-256 values")
    if not any(
        field_name in record and record[field_name] not in (None, "")
        for field_name in RECONSTRUCTION_FIELDS
    ):
        errors.append("record has no source field from which its input can be rebuilt")
    if str(record.get("source_split", "")).lower() != "train":
        errors.append("source_split must be train")
    mode = str(record["answer_mode"])
    options = record["options"] if isinstance(record["options"], list) else []
    letters = record["valid_letters"] if isinstance(record["valid_letters"], list) else []
    if mode == "multi_choice":
        if not options or len(options) != len(letters):
            errors.append("multi_choice requires equally sized, non-empty options and letters")
        canonical_letters = [chr(ord("A") + index) for index in range(len(letters))]
        if letters != canonical_letters or len(set(letters)) != len(letters):
            errors.append("multi_choice letters must be unique ordered uppercase letters")
        answer_letters = str(record["answer"]).split(",")
        if (
            not answer_letters
            or any(value not in letters for value in answer_letters)
            or answer_letters != [value for value in letters if value in set(answer_letters)]
        ):
            errors.append("multi_choice answer is not a canonical ordered non-empty letter set")
    elif options or letters:
        errors.append("non-choice records must have empty options and valid_letters")
    if mode == "numeric" and not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", str(record["answer"])):
        errors.append("numeric answer is not canonical")
    return errors


def build_identity_index(records: Sequence[Mapping[str, Any]]) -> IdentityIndex:
    sample_counts = Counter()
    question_counts = Counter()
    visual_counts = Counter()
    content_owners: dict[str, set[str]] = defaultdict(set)
    component_owners: dict[str, set[str]] = defaultdict(set)
    datasets = set()
    question_hashes = set()
    image_question = set()
    for record in records:
        dataset = str(record["dataset"])
        visual = str(record["visual_group_id"])
        sample_counts[qualified_id(dataset, str(record["sample_id"]))] += 1
        question_counts[qualified_id(dataset, str(record["question_id"]))] += 1
        visual_counts[visual] += 1
        datasets.add(dataset)
        content = str(record["content_sha256"])
        content_owners[content].add(visual)
        question_hash = str(record.get("question_sha256") or normalized_text_sha256(record["question"]))
        question_hashes.add(question_hash)
        components = set(_component_values(record))
        for digest in components:
            component_owners[digest].add(visual)
        for digest in components | {content}:
            image_question.add(stable_digest("image-question", digest, question_hash))
    return IdentityIndex(
        dataset_names=datasets,
        qualified_sample_ids=set(sample_counts),
        qualified_question_ids=set(question_counts),
        visual_group_ids=set(visual_counts),
        content_sha256s=set(content_owners),
        component_sha256s=set(component_owners),
        question_sha256s=question_hashes,
        image_question_sha256s=image_question,
        duplicate_sample_ids={key for key, value in sample_counts.items() if value > 1},
        duplicate_question_ids={key for key, value in question_counts.items() if value > 1},
        duplicate_visual_group_ids={key for key, value in visual_counts.items() if value > 1},
        duplicate_content_visual_groups={
            key: value for key, value in content_owners.items() if len(value) > 1
        },
        duplicate_component_visual_groups={
            key: value for key, value in component_owners.items() if len(value) > 1
        },
    )


def _intersection_report(left: set[str], right: set[str], limit: int = 20) -> dict[str, Any]:
    overlap = left & right
    return {"count": len(overlap), "examples": sorted(overlap)[:limit]}


def audit_identity_content_overlaps(
    records: Sequence[Mapping[str, Any]], boundaries: Sequence[IdentityBoundary]
) -> dict[str, Any]:
    index = build_identity_index(records)
    reports = {}
    checks = {}
    for boundary in boundaries:
        report = {
            "dataset_name_overlap": _intersection_report(
                index.dataset_names, boundary.dataset_names
            ),
            "dataset_qualified_sample_id_overlap": _intersection_report(
                index.qualified_sample_ids, boundary.qualified_sample_ids
            ),
            "dataset_qualified_question_id_overlap": _intersection_report(
                index.qualified_question_ids, boundary.qualified_question_ids
            ),
            "visual_group_overlap": _intersection_report(
                index.visual_group_ids, boundary.visual_group_ids
            ),
            "aggregate_content_sha256_overlap": _intersection_report(
                index.content_sha256s, boundary.content_sha256s
            ),
            "component_sha256_overlap": _intersection_report(
                index.component_sha256s, boundary.component_sha256s
            ),
            "image_plus_question_overlap": _intersection_report(
                index.image_question_sha256s, boundary.image_question_sha256s
            ),
            "question_template_sha256_overlap_informational": _intersection_report(
                index.question_sha256s, boundary.question_sha256s
            ),
            "exact_qa_overlap": {
                "computed": False,
                "reason": "evaluation answers were not read",
            },
            "boundary_counts": {
                "datasets": len(boundary.dataset_names),
                "sample_ids": len(boundary.qualified_sample_ids),
                "question_ids": len(boundary.qualified_question_ids),
                "visual_groups": len(boundary.visual_group_ids),
                "content_sha256s": len(boundary.content_sha256s),
                "component_sha256s": len(boundary.component_sha256s),
            },
            "metadata": boundary.metadata,
        }
        gate_fields = (
            "dataset_qualified_sample_id_overlap",
            "dataset_qualified_question_id_overlap",
            "visual_group_overlap",
            "aggregate_content_sha256_overlap",
            "component_sha256_overlap",
            "image_plus_question_overlap",
        )
        report["passed"] = all(report[field_name]["count"] == 0 for field_name in gate_fields)
        reports[boundary.name] = report
        checks[f"no_overlap_with_{boundary.name}"] = report["passed"]
    return {
        "format_version": 1,
        "scope": "Train identity/content audit; evaluation labels and predictions not accessed",
        "train_counts": {
            "records": len(records),
            "datasets": len(index.dataset_names),
            "sample_ids": len(index.qualified_sample_ids),
            "question_ids": len(index.qualified_question_ids),
            "visual_groups": len(index.visual_group_ids),
            "content_sha256s": len(index.content_sha256s),
            "component_sha256s": len(index.component_sha256s),
        },
        "train_internal_duplicates": {
            "sample_ids": sorted(index.duplicate_sample_ids)[:20],
            "question_ids": sorted(index.duplicate_question_ids)[:20],
            "visual_group_ids": sorted(index.duplicate_visual_group_ids)[:20],
            "content_sha256s": sorted(index.duplicate_content_visual_groups)[:20],
            # A band/modality can legitimately be shared by two otherwise distinct
            # multimodal samples. Full-content identity remains the hard internal gate.
            "component_sha256s": sorted(index.duplicate_component_visual_groups)[:20],
        },
        "boundaries": reports,
        "checks": checks,
        "evaluation_answers_read": False,
        "evaluation_predictions_read": False,
        "passed": not (
            index.duplicate_sample_ids
            or index.duplicate_question_ids
            or index.duplicate_visual_group_ids
            or index.duplicate_content_visual_groups
        )
        and all(checks.values()),
    }


def _percentile(values: Sequence[int], percentile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    position = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[position]


def run_preflight(
    shards: Sequence[Sequence[dict[str, Any]]],
    protocol: ManifestProtocol,
    boundaries: Sequence[IdentityBoundary],
    *,
    provenance: Mapping[str, Any] | None = None,
    selection_audits: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    protocol.validate()
    records = [record for shard in shards for record in shard]
    schema_errors = []
    for index, record in enumerate(records):
        errors = validate_record_schema(record)
        if errors and len(schema_errors) < 50:
            schema_errors.append({"record_index": index, "errors": errors})
    dataset_counts = Counter(record.get("dataset") for record in records)
    mode_counts = Counter(record.get("answer_mode") for record in records)
    task_counts = Counter(
        (record.get("dataset"), record.get("quota_key")) for record in records
    )
    expected_task_counts = Counter(
        {(item.dataset, item.quota_key): item.quota for item in protocol.task_specs}
    )
    per_shard = []
    for shard_index, shard in enumerate(shards):
        group_counts = Counter(record.get("visual_group_id") for record in shard)
        questions_per_group = list(group_counts.values())
        per_shard.append(
            {
                "name": f"shard_{shard_index:02d}.jsonl",
                "records": len(shard),
                "unique_visual_groups": len(group_counts),
                "dataset_counts": dict(sorted(Counter(r.get("dataset") for r in shard).items())),
                "task_counts": {
                    f"{dataset}::{task}": count
                    for (dataset, task), count in sorted(
                        Counter((r.get("dataset"), r.get("quota_key")) for r in shard).items()
                    )
                },
                "answer_mode_counts": dict(
                    sorted(Counter(r.get("answer_mode") for r in shard).items())
                ),
                "questions_per_group": {
                    "p50": _percentile(questions_per_group, 0.50),
                    "p90": _percentile(questions_per_group, 0.90),
                    "max": max(questions_per_group, default=0),
                },
            }
        )
    overlap_audit = audit_identity_content_overlaps(records, boundaries)
    forbidden_modes = {"choice", "numeric_range", "bbox"}
    checks = {
        "schema_complete": not schema_errors,
        "shard_count_exact": len(shards) == protocol.shard_count,
        "records_per_shard_exact": all(
            len(shard) == protocol.records_per_shard for shard in shards
        ),
        "aggregate_record_count_exact": len(records) == sum(protocol.dataset_quotas.values()),
        "dataset_quotas_exact": all(
            dataset_counts[dataset] == quota for dataset, quota in protocol.dataset_quotas.items()
        )
        and set(dataset_counts) == set(protocol.dataset_quotas),
        "per_shard_dataset_quotas_exact": all(
            Counter(record["dataset"] for record in shard)
            == Counter(protocol.per_shard_dataset_quotas)
            for shard in shards
        ),
        "task_quotas_exact": task_counts == expected_task_counts,
        "answer_mode_quotas_exact": all(
            mode_counts[mode] == quota for mode, quota in protocol.answer_mode_quotas.items()
        )
        and not set(mode_counts).difference(protocol.answer_mode_quotas),
        "one_record_per_visual_group": len({r["visual_group_id"] for r in records})
        == len(records),
        "forbidden_new_answer_modes_absent": not forbidden_modes.intersection(mode_counts),
        "train_only_source_split": all(
            str(record.get("source_split", "")).lower() == "train" for record in records
        ),
        "identity_content_overlap_audit_passed": overlap_audit["passed"],
        "evaluation_answers_not_read": True,
        "evaluation_predictions_not_read": True,
    }
    return {
        "format_version": 1,
        "scope": "AgriMoE 95,996-record Train-only CPU manifest preflight",
        "namespace": protocol.namespace,
        "record_count": len(records),
        "unique_visual_group_count": len({record["visual_group_id"] for record in records}),
        "dataset_counts": dict(sorted(dataset_counts.items())),
        "task_counts": {
            f"{dataset}::{task}": count
            for (dataset, task), count in sorted(task_counts.items())
        },
        "answer_mode_counts": {
            mode: mode_counts[mode] for mode in sorted(protocol.answer_mode_quotas)
        },
        "shards": per_shard,
        "schema_errors": schema_errors,
        "selection_audits": dict(selection_audits or {}),
        "provenance": dict(provenance or {}),
        "overlap_audit": overlap_audit,
        "checks": checks,
        "passed": all(checks.values()),
    }


def commit_outputs(
    output_dir: Path,
    shards: Sequence[Sequence[dict[str, Any]]],
    preflight: Mapping[str, Any],
    protocol: ManifestProtocol,
    *,
    config_sha256: str,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write all files and expose the passing marker strictly last."""

    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite manifest directory: {output_dir}")
    if preflight.get("passed") is not True:
        raise PermissionError("CPU preflight failed; no manifest artifact may be committed")
    if len(shards) != protocol.shard_count:
        raise ValueError("cannot commit the wrong number of shards")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    try:
        shard_entries = []
        for shard_index, records in enumerate(shards):
            path = output_dir / f"shard_{shard_index:02d}.jsonl"
            write_jsonl_atomic(path, records)
            shard_entries.append(
                {
                    "index": shard_index,
                    "name": path.name,
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "record_count": len(records),
                    "dataset_counts": dict(
                        sorted(Counter(record["dataset"] for record in records).items())
                    ),
                }
            )
        audit_path = output_dir / "identity_content_overlap_audit.json"
        atomic_write_json(audit_path, preflight)
        audit_sha256 = sha256_file(audit_path)
        shard_set_sha256 = stable_digest(
            "manifest-shard-set-v1", *(entry["sha256"] for entry in shard_entries)
        )
        index = {
            "format_version": 1,
            "scope": "AgriMoE full-scale five-source Train-only manifest index",
            "namespace": protocol.namespace,
            "config_sha256": config_sha256,
            "record_count": sum(len(shard) for shard in shards),
            "unique_visual_group_count": sum(len(shard) for shard in shards),
            "shard_count": protocol.shard_count,
            "records_per_shard": protocol.records_per_shard,
            "dataset_quotas": dict(protocol.dataset_quotas),
            "per_shard_dataset_quotas": dict(protocol.per_shard_dataset_quotas),
            "answer_mode_quotas": dict(protocol.answer_mode_quotas),
            "task_quotas": [item.__dict__ for item in protocol.task_specs],
            "shards": shard_entries,
            "manifest_shard_set_sha256": shard_set_sha256,
            "identity_content_overlap_audit": {
                "path": str(audit_path),
                "sha256": audit_sha256,
                "passed": True,
            },
            "provenance": dict(provenance or {}),
        }
        index_path = output_dir / "index.json"
        atomic_write_json(index_path, index)
        index_sha256 = sha256_file(index_path)
        marker = {
            "format_version": 1,
            "status": "AGRIMOE_FULLSCALE_CPU_PREFLIGHT_PASS",
            "passed": True,
            "config_sha256": config_sha256,
            "manifest_index_sha256": index_sha256,
            "index_sha256": index_sha256,
            "manifest_shard_set_sha256": shard_set_sha256,
            "identity_content_overlap_audit_sha256": audit_sha256,
            "record_count": index["record_count"],
            "unique_visual_group_count": index["unique_visual_group_count"],
            "evaluation_answers_read": False,
            "evaluation_predictions_read": False,
        }
        # This is the authorization boundary and therefore must be the final write.
        atomic_write_json(output_dir / "cpu_preflight_pass.json", marker)
        return marker
    except BaseException:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def verified_file(path: Path, expected_sha256: str, label: str) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected_sha256}")
    return {"path": str(path), "sha256": observed}


def load_config(path: Path, expected_sha256: str | None) -> tuple[dict[str, Any], str, dict[str, Any]]:
    path = path.expanduser().resolve()
    observed = sha256_file(path)
    if expected_sha256 and observed != expected_sha256:
        raise ValueError(f"full-scale config SHA-256 mismatch: {observed}")
    config = json.loads(path.read_text())
    boundary = config.get("data_boundary", {})
    if (
        config.get("status") != EXPECTED_STATUS
        or boundary.get("allowed_source_partitions") != ["train"]
        or int(boundary.get("development_forwards", -1)) != 0
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
    ):
        raise PermissionError("full-scale config does not preserve the Train-only boundary")
    provenance = {"config": {"path": str(path), "sha256": observed}, "sources": {}}
    for label, specification in config["sources"].items():
        source_path = resolve_path(specification["path"])
        provenance["sources"][label] = verified_file(
            source_path, str(specification["sha256"]), f"source.{label}"
        )
    production_protocol(config)
    return config, observed, provenance


def _boundary_from_grouped_rows(
    name: str, grouped: Mapping[tuple[str, str], Mapping[str, Any]], metadata: dict[str, Any]
) -> IdentityBoundary:
    boundary = IdentityBoundary(name=name, metadata=metadata)
    for (dataset, _identity_key), group in grouped.items():
        components = tuple(sorted(group["image_sha256s"]))
        component_map = {f"image_{index:02d}": value for index, value in enumerate(components)}
        content = content_sha256_from_components(component_map) if components else ""
        visual = f"{dataset}:{content}" if content else f"{dataset}:sample:{group['sample_id']}"
        boundary.add(
            dataset=dataset,
            sample_id=group["sample_id"],
            question_id=group["question_id"],
            visual_group_id=visual,
            content_sha256=content,
            component_sha256s=components,
            question_sha256=group["question_sha256"],
        )
    return boundary


def load_registry_context(
    path: Path,
) -> tuple[dict[str, dict[str, str]], list[IdentityBoundary], dict[str, Any]]:
    """Project identity columns only; answer columns are intentionally not requested."""

    plant_train: dict[str, dict[str, str]] = {}
    groups: dict[str, dict[tuple[str, str], dict[str, Any]]] = {
        "registry_development": {},
        "registry_evaluation": {},
    }
    columns = [
        "dataset",
        "split",
        "role",
        "sample_id",
        "question_id",
        "image_path",
        "image_sha256",
        "question_sha256",
    ]
    row_count = 0
    for batch in parquet.ParquetFile(path).iter_batches(batch_size=50_000, columns=columns):
        for row in batch.to_pylist():
            row_count += 1
            dataset = str(row["dataset"] or "")
            role = str(row["role"] or "")
            sample_id = str(row["sample_id"] or "")
            question_id = str(row["question_id"] or "")
            if dataset == "PlantExpertVQA" and role == "training" and row["split"] == "train":
                value = {
                    "sample_id": str(row["sample_id"] or ""),
                    "image_path": str(row["image_path"] or ""),
                    "image_sha256": str(row["image_sha256"] or ""),
                    "question_sha256": str(row["question_sha256"] or ""),
                }
                previous = plant_train.setdefault(question_id, value)
                if previous != value:
                    raise ValueError(f"conflicting PlantExpertVQA registry identity: {question_id}")
            if role == "training":
                continue
            boundary_name = "registry_development" if role == "development" else "registry_evaluation"
            identity_key = question_id or f"sample:{sample_id}"
            key = (dataset, identity_key)
            group = groups[boundary_name].setdefault(
                key,
                {
                    "sample_id": sample_id,
                    "question_id": question_id,
                    "question_sha256": str(row["question_sha256"] or ""),
                    "image_sha256s": set(),
                },
            )
            if group["sample_id"] != sample_id:
                raise ValueError(f"conflicting registry sample identity: {key}")
            digest = str(row["image_sha256"] or "")
            if digest:
                group["image_sha256s"].add(digest)
    boundaries = [
        _boundary_from_grouped_rows(
            name,
            values,
            {
                "source": str(path),
                "projected_columns": columns,
                "answer_columns_read": False,
            },
        )
        for name, values in groups.items()
    ]
    return plant_train, boundaries, {
        "registry_rows": row_count,
        "plant_train_questions": len(plant_train),
        "answer_columns_read": False,
    }


def load_formal_test_boundary(path: Path) -> tuple[IdentityBoundary, dict[str, Any]]:
    evidence = verified_file(path, EXPECTED_FORMAL_TEST_SHA256, "formal Test config")
    config = json.loads(path.read_text())
    boundary = IdentityBoundary(
        name="unified_formal_test",
        metadata={
            "config": evidence,
            "identity_fields_read": ["sample_id", "question_id", "question_sha256", "images"],
            "answer_fields_read": False,
            "prediction_files_opened": False,
        },
    )
    observed_records = 0
    manifest_evidence = []
    for specification in config["manifests"]:
        manifest_path = resolve_path(specification["path"])
        manifest_evidence.append(
            verified_file(manifest_path, str(specification["sha256"]), specification["name"])
        )
        payload = json.loads(manifest_path.read_text())
        records = payload.get("records")
        if not isinstance(records, list) or len(records) != int(specification["records"]):
            raise ValueError(f"formal Test manifest count drift: {manifest_path}")
        dataset = str(specification["dataset"])
        for record in records:
            forbidden = FORBIDDEN_EVALUATION_FIELDS.intersection(record)
            if forbidden:
                raise PermissionError(
                    f"formal identity manifest unexpectedly exposes forbidden fields: {sorted(forbidden)}"
                )
            images = sorted(record.get("images") or [], key=lambda item: int(item["index"]))
            components = {f"image_{index:02d}": str(item["sha256"]) for index, item in enumerate(images)}
            content = content_sha256_from_components(components) if components else ""
            visual = (
                f"{dataset}:{content}"
                if content
                else f"{dataset}:sample:{record.get('sample_id', '')}"
            )
            boundary.add(
                dataset=dataset,
                sample_id=str(record.get("sample_id") or ""),
                question_id=str(record.get("question_id") or ""),
                visual_group_id=visual,
                content_sha256=content,
                component_sha256s=components.values(),
                question_sha256=str(record.get("question_sha256") or ""),
            )
            observed_records += 1
    if observed_records != int(config["data"]["total_records"]):
        raise ValueError("unified formal Test record total drifted")
    return boundary, {
        "config": evidence,
        "manifests": manifest_evidence,
        "record_count": observed_records,
        "answers_read": False,
        "predictions_read": False,
    }


def _json_section(text: str, key: str, next_key: str) -> str:
    start_token = f'"{key}"'
    end_token = f'"{next_key}"'
    start = text.find(start_token)
    end = text.find(end_token, start + len(start_token))
    if start < 0 or end < 0 or end <= start:
        raise ValueError(f"cannot isolate identity-only JSON section {key}")
    return text[start:end]


def load_sickle_identity_boundaries(
    path: Path,
) -> tuple[list[IdentityBoundary], set[str], dict[str, Any]]:
    """Protect official validation identities without reserving old Train-only splits."""

    evidence = verified_file(path, EXPECTED_SICKLE_SPLIT_SHA256, "SICKLE split identity source")
    text = path.read_text()
    historical_counts = {}
    sections = (("calibration", "internal_test"), ("internal_test", "sealed_official_val_sample_ids"))
    for name, next_name in sections:
        section = _json_section(text, name, next_name)
        sample_ids = re.findall(r'"sample_id"\s*:\s*"([0-9]+)"', section)
        if len(sample_ids) != 48 or len(set(sample_ids)) != 48:
            raise ValueError(f"SICKLE {name} identity count drifted")
        historical_counts[name] = len(sample_ids)

    official_match = re.search(
        r'"sealed_official_val_sample_ids"\s*:\s*\[(.*?)\]', text, re.DOTALL
    )
    if official_match is None:
        raise ValueError("SICKLE official validation identity section is missing")
    official_ids = re.findall(r'"([0-9]+)"', official_match.group(1))
    if len(official_ids) != 24 or len(set(official_ids)) != 24:
        raise ValueError("SICKLE official validation identity count drifted")

    boundary = IdentityBoundary(
        name="sickle_official_validation",
        metadata={
            "source": evidence,
            "sample_id_count": len(official_ids),
            "answer_fields_read": False,
            "extraction": "identity-literal projection",
        },
    )
    for sample_id in official_ids:
        boundary.add(
            dataset="SICKLE",
            sample_id=sample_id,
            visual_group_id=f"SICKLE:{sample_id}",
        )

    # Calibration and internal_test were historical subdivisions of the official Train
    # partition.  They are audited here for provenance, but are not independent held-out
    # data in this expanded-data protocol and therefore must not reduce Train capacity.
    audit = {
        "source": evidence,
        "official_validation_count": len(official_ids),
        "historical_train_subsplit_counts": historical_counts,
        "historical_train_subsplits_enforced_as_holdout": False,
        "answers_read": False,
    }
    return [boundary], set(official_ids), audit


def _base_record(
    *,
    dataset: str,
    sample_id: str,
    question_id: str,
    visual_group_id: str,
    task_id: int,
    task: str,
    answer_mode: str,
    modality: str,
    question: str,
    answer: str,
    source_index: int,
    options: Sequence[str] = (),
    valid_letters: Sequence[str] = (),
    **source_fields: Any,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "sample_id": sample_id,
        "question_id": question_id,
        "visual_group_id": visual_group_id,
        "task_id": int(task_id),
        "task": task,
        "answer_mode": answer_mode,
        "modality": modality,
        "question": str(question).strip(),
        "answer": str(answer).strip(),
        "options": [str(value) for value in options],
        "valid_letters": [str(value) for value in valid_letters],
        "content_sha256": "0" * 64,
        "component_sha256s": {"pending": "0" * 64},
        "question_sha256": normalized_text_sha256(question),
        "answer_sha256": normalized_text_sha256(answer),
        "source_split": "train",
        "source_index": int(source_index),
        **source_fields,
    }


def load_plant_candidate_groups(
    parquet_path: Path,
    registry: Mapping[str, Mapping[str, str]],
    denied_components: set[str],
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    columns = [
        "qa_id",
        "image_id",
        "image_path",
        "question_text",
        "answer",
        "question_category",
    ]
    source_root = parquet_path.parent.parent
    source_index = 0
    skipped_denied = 0
    for batch in parquet.ParquetFile(parquet_path).iter_batches(batch_size=25_000, columns=columns):
        for row in batch.to_pylist():
            question_id = str(row["qa_id"])
            identity = registry.get(question_id)
            if identity is None:
                raise ValueError(f"PlantExpertVQA Train ID absent from registry: {question_id}")
            image_sha256 = str(identity["image_sha256"])
            if not SHA256_PATTERN.fullmatch(image_sha256):
                raise ValueError(f"PlantExpertVQA image hash missing: {question_id}")
            if image_sha256 in denied_components:
                skipped_denied += 1
                source_index += 1
                continue
            category = str(row["question_category"] or "").strip()
            if category not in PLANT_CATEGORY_TO_TASK:
                source_index += 1
                continue
            question = str(row["question_text"] or "").strip()
            answer = str(row["answer"] or "").strip()
            if not question or not answer:
                source_index += 1
                continue
            if normalized_text_sha256(question) != identity["question_sha256"]:
                raise ValueError(f"PlantExpertVQA question identity drift: {question_id}")
            image_path = (source_root / str(row["image_path"])).resolve()
            if str(image_path) != str(Path(identity["image_path"]).resolve()):
                raise ValueError(f"PlantExpertVQA image path drift: {question_id}")
            task, task_id, mode = PLANT_CATEGORY_TO_TASK[category]
            visual = f"PlantExpertVQA:{image_sha256}"
            record = _base_record(
                dataset="PlantExpertVQA",
                sample_id=question_id,
                question_id=question_id,
                visual_group_id=visual,
                task_id=task_id,
                task=task,
                answer_mode=mode,
                modality="rgb",
                question=question,
                answer=answer,
                source_index=source_index,
                image_path=str(image_path),
                source_image_id=str(row["image_id"]),
                source_category=category,
                source_annotation=str(parquet_path),
            )
            record["content_sha256"] = image_sha256
            record["component_sha256s"] = {"rgb": image_sha256}
            groups[visual][category].append(record)
            source_index += 1
    return groups, {
        "source_rows": source_index,
        "candidate_visual_groups": len(groups),
        "denied_rows": skipped_denied,
    }


def _letters(count: int) -> tuple[str, ...]:
    if count <= 0 or count > 26:
        raise ValueError("option count must be between 1 and 26")
    return tuple(chr(ord("A") + index) for index in range(count))


def load_agvision_candidate_groups(
    path: Path, excluded_ids: set[str]
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    rows = 0
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            source = json.loads(line)
            rows += 1
            source_id = str(source["source_sample_id"])
            if source_id in excluded_ids:
                raise ValueError(f"excluded Agriculture-Vision tile returned: {source_id}")
            task = str(source["task"])
            if task not in AGVISION_TASKS:
                raise ValueError(f"unknown Agriculture-Vision task: {task}")
            task_id, mode = AGVISION_TASKS[task]
            answer = str(source["answer"]).strip()
            options: tuple[str, ...] = ()
            letters: tuple[str, ...] = ()
            if mode == "multi_choice":
                labels = [value.strip() for value in answer.split(",") if value.strip()]
                if labels == ["none"] or not labels:
                    continue
                unknown = set(labels).difference(AGVISION_CLASSES)
                if unknown:
                    raise ValueError(f"unknown Agriculture-Vision labels: {sorted(unknown)}")
                options = AGVISION_CLASSES
                letters = _letters(len(options))
                answer = ",".join(
                    letter for letter, label in zip(letters, options) if label in set(labels)
                )
            visual = f"Agriculture-Vision:{source_id}"
            record = _base_record(
                dataset="Agriculture-Vision",
                sample_id=str(source["sample_id"]),
                question_id=str(source["sample_id"]),
                visual_group_id=visual,
                task_id=task_id,
                task=task,
                answer_mode=mode,
                modality="rgb+nir",
                question=str(source["question"]),
                answer=answer,
                options=options,
                valid_letters=letters,
                source_index=line_number - 1,
                rgb_path=str(Path(source["rgb_path"]).resolve()),
                nir_path=str(Path(source["nir_path"]).resolve()),
                source_sample_id=source_id,
                source_annotation=str(path),
            )
            groups[visual][task].append(record)
    return groups, {"source_rows": rows, "candidate_visual_groups": len(groups)}


def load_bigearthnet_candidate_groups(
    manifest_path: Path, label_path: Path, namespace: str
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text())
    labels = json.loads(label_path.read_text())
    if tuple(manifest["bands"]) != SENTINEL2_BANDS:
        raise ValueError("BigEarthNet band order differs from the loader contract")
    label_records = labels["records"]
    data_root = Path(manifest["data_root"]).resolve()
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    train_rows = 0
    for source_index, patch in enumerate(manifest["patches"]):
        if patch["split"] != "train":
            continue
        train_rows += 1
        patch_id = str(patch["patch_id"])
        official = set(label_records[patch_id]["labels"])
        agricultural = [label for label in BIGEARTHNET_AGRICULTURAL_CLASSES if label in official]
        if not agricultural:
            continue
        visual = f"BigEarthNet-S2:{patch_id}"
        band_paths = {
            band: str((data_root / patch_id / f"{patch_id}_{band}.tif").resolve())
            for band in SENTINEL2_BANDS
        }
        letters = _letters(len(BIGEARTHNET_AGRICULTURAL_CLASSES))
        multilabel_answer = ",".join(
            letter
            for letter, label in zip(letters, BIGEARTHNET_AGRICULTURAL_CLASSES)
            if label in official
        )
        common = {
            "source_index": source_index,
            "patch_id": patch_id,
            "source_sample_id": patch_id,
            "tile": str(patch["tile"]),
            "band_paths": band_paths,
            "source_annotation": str(manifest_path),
            "source_label_annotation": str(label_path),
        }
        multi_task = "agricultural_land_cover_multilabel"
        groups[visual][multi_task].append(
            _base_record(
                dataset="BigEarthNet-S2",
                sample_id=patch_id,
                question_id=f"{patch_id}:{multi_task}",
                visual_group_id=visual,
                task_id=6,
                task=multi_task,
                answer_mode="multi_choice",
                modality="msi",
                question="Which agricultural land-cover classes are present in this multispectral patch?",
                answer=multilabel_answer,
                options=BIGEARTHNET_AGRICULTURAL_CLASSES,
                valid_letters=letters,
                **common,
            )
        )
        presence_task = "agricultural_land_cover_presence"
        query_index = int(stable_digest(namespace, patch_id, presence_task), 16) % len(
            BIGEARTHNET_AGRICULTURAL_CLASSES
        )
        queried = BIGEARTHNET_AGRICULTURAL_CLASSES[query_index]
        groups[visual][presence_task].append(
            _base_record(
                dataset="BigEarthNet-S2",
                sample_id=patch_id,
                question_id=f"{patch_id}:{presence_task}",
                visual_group_id=visual,
                task_id=7,
                task=presence_task,
                answer_mode="short",
                modality="msi",
                question=f"Is {queried.lower()} present in this multispectral patch?",
                answer="yes" if queried in official else "no",
                queried_class=queried,
                **common,
            )
        )
    return groups, {
        "source_train_rows": train_rows,
        "agricultural_candidate_visual_groups": len(groups),
    }


def _canonical_number(value: str) -> str:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite numeric target: {value}")
    return str(int(number)) if number.is_integer() else format(number, ".15g")


def _normalize_plot(value: str) -> str:
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else format(number, ".15g")


def load_sickle_candidate_groups(
    table_path: Path, denied_sample_ids: set[str]
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    official_train = 0
    denied = 0
    positive_yield = 0
    with table_path.open(newline="", encoding="utf-8-sig") as handle:
        for source_index, row in enumerate(csv.DictReader(handle)):
            if str(row["SPLIT"]).lower() != "train":
                continue
            official_train += 1
            sample_id = _normalize_plot(row["UNIQUE_ID"])
            if sample_id in denied_sample_ids:
                denied += 1
                continue
            visual = f"SICKLE:{sample_id}"
            physical_plot = _normalize_plot(row["PLOT_ID"])
            common = {
                "source_index": source_index,
                # SourceResolver currently indexes this field by UNIQUE_ID.
                "plot_id": sample_id,
                "physical_plot_id": physical_plot,
                "source_sample_id": sample_id,
                "source_annotation": str(table_path),
                "sensor": "S2",
                "max_acquisitions": 1,
            }
            crop = str(row["CROP"] or "").strip()
            if crop:
                task = "crop_identification"
                groups[visual][task].append(
                    _base_record(
                        dataset="SICKLE",
                        sample_id=sample_id,
                        question_id=f"{sample_id}:{task}",
                        visual_group_id=visual,
                        task_id=10,
                        task=task,
                        answer_mode="short",
                        modality="msi",
                        question="Which crop is recorded for this temporal multispectral plot?",
                        answer=crop,
                        **common,
                    )
                )
            yield_value = float(str(row["YIELD"] or "0"))
            if math.isfinite(yield_value) and yield_value > 0:
                positive_yield += 1
                task = "yield_numeric"
                groups[visual][task].append(
                    _base_record(
                        dataset="SICKLE",
                        sample_id=sample_id,
                        question_id=f"{sample_id}:{task}",
                        visual_group_id=visual,
                        task_id=11,
                        task=task,
                        answer_mode="numeric",
                        modality="msi",
                        question="What yield value is recorded for this temporal plot?",
                        answer=_canonical_number(row["YIELD"]),
                        **common,
                    )
                )
    return groups, {
        "official_train_rows": official_train,
        "denied_train_rows": denied,
        "safe_visual_groups": len(groups),
        "safe_positive_yield_groups": positive_yield,
    }


def load_whu_candidate_groups(
    manifest_path: Path,
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text())
    task = "hyperspectral_land_cover_classification"
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for source_index, patch in enumerate(manifest["patches"]):
        if patch["split"] != "train":
            continue
        sample_id = str(patch["sample_id"])
        visual = f"WHU-Hi:{patch['scene']}:{patch['row']}:{patch['column']}"
        groups[visual][task].append(
            _base_record(
                dataset="WHU-Hi",
                sample_id=sample_id,
                question_id=f"{sample_id}:{task}",
                visual_group_id=visual,
                task_id=12,
                task=task,
                answer_mode="short",
                modality="hsi",
                question="Which reference land-cover class ID dominates this hyperspectral patch?",
                answer=str(int(patch["dominant_label"])),
                source_index=source_index,
                patch_id=sample_id,
                source_sample_id=sample_id,
                scene=str(patch["scene"]),
                row=int(patch["row"]),
                column=int(patch["column"]),
                patch_size=int(manifest["patch_size"]),
                source_annotation=str(manifest_path),
            )
        )
    return groups, {"train_candidate_visual_groups": len(groups)}


def _hash_paths(paths: Iterable[str], workers: int) -> dict[str, str]:
    unique = sorted({str(Path(path).resolve()) for path in paths})
    if workers <= 0:
        raise ValueError("hash workers must be positive")

    def one(value: str) -> tuple[str, str]:
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(path)
        return value, sha256_file(path)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return dict(executor.map(one, unique))


def finalize_plant_hashes(records: list[dict[str, Any]], workers: int) -> None:
    observed = _hash_paths((record["image_path"] for record in records), workers)
    for record in records:
        expected = record["content_sha256"]
        actual = observed[str(Path(record["image_path"]).resolve())]
        if actual != expected:
            raise ValueError(f"PlantExpertVQA selected image SHA drift: {record['question_id']}")


def finalize_agvision_hashes(records: list[dict[str, Any]], workers: int) -> None:
    observed = _hash_paths(
        (path for record in records for path in (record["rgb_path"], record["nir_path"])),
        workers,
    )
    for record in records:
        components = {
            "rgb": observed[str(Path(record["rgb_path"]).resolve())],
            "nir": observed[str(Path(record["nir_path"]).resolve())],
        }
        record["component_sha256s"] = components
        record["content_sha256"] = content_sha256_from_components(components)


def finalize_bigearthnet_hashes(records: list[dict[str, Any]], workers: int) -> None:
    observed = _hash_paths(
        (path for record in records for path in record["band_paths"].values()), workers
    )
    for record in records:
        components = {
            band: observed[str(Path(record["band_paths"][band]).resolve())]
            for band in SENTINEL2_BANDS
        }
        record["component_sha256s"] = components
        record["content_sha256"] = content_sha256_from_components(components)


def finalize_sickle_hashes(
    records: list[dict[str, Any]], sickle_root: Path, workers: int
) -> None:
    from agrimoe.data.sickle import SickleTemporalDataset

    dataset = SickleTemporalDataset(
        sickle_root, "train", sensors=("S2",), max_acquisitions=1
    )
    selected_paths = {}
    for sample_id in sorted({record["source_sample_id"] for record in records}):
        paths = list(dataset._paths[sample_id]["S2"])
        candidates = dataset._evenly_sample(
            paths, dataset.max_acquisitions * dataset.quality_candidate_multiplier
        )
        loaded = [(path, dataset._load_acquisition(path, "S2")) for path in candidates]
        retained = [
            item for item in loaded if item[1][2].float().mean() >= dataset.min_valid_fraction
        ]
        if not retained:
            retained = [max(loaded, key=lambda item: float(item[1][2].float().mean()))]
        retained = dataset._evenly_sample(retained, dataset.max_acquisitions)
        selected_paths[sample_id] = retained[0][0]
    observed = _hash_paths((str(path) for path in selected_paths.values()), workers)
    for record in records:
        path = selected_paths[record["source_sample_id"]].resolve()
        digest = observed[str(path)]
        record["image_path"] = str(path)
        record["source_acquisition_path"] = str(path)
        record["component_sha256s"] = {"s2_npz": digest}
        record["content_sha256"] = digest


def refill_sickle_content_duplicates(
    selected: Sequence[dict[str, Any]],
    candidate_groups: Mapping[str, Mapping[str, Any]],
    *,
    sickle_root: Path,
    workers: int,
    namespace: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replace byte-identical SICKLE selections while preserving every task quota."""

    ordered = sorted(
        (dict(record) for record in selected),
        key=lambda record: (str(record.get("selection_rank", "")), record["question_id"]),
    )
    kept = []
    removed = []
    seen_content = set()
    for record in ordered:
        content = str(record["content_sha256"])
        if content in seen_content:
            removed.append(record)
            continue
        seen_content.add(content)
        kept.append(record)

    missing = Counter(record["quota_key"] for record in removed)
    if not missing:
        return kept, {
            "duplicate_hash_count": 0,
            "duplicate_record_excess": 0,
            "refilled_by_task": {},
            "candidate_records_hashed": 0,
            "passed": True,
        }

    originally_selected_groups = {str(record["visual_group_id"]) for record in selected}
    refill_candidates = []
    for group_id, by_task in candidate_groups.items():
        if group_id in originally_selected_groups:
            continue
        for task in sorted(missing):
            options = _candidate_records(by_task.get(task, ()))
            if not options:
                continue
            options.sort(
                key=lambda record: (
                    stable_digest(
                        namespace,
                        "qa",
                        group_id,
                        task,
                        record.get("question_id", ""),
                        record.get("sample_id", ""),
                    ),
                    str(record.get("question_id", "")),
                )
            )
            record = dict(options[0])
            record["quota_key"] = task
            record["selection_rank"] = stable_digest(
                namespace, record["dataset"], group_id, task, record["sample_id"]
            )
            refill_candidates.append(record)

    finalize_sickle_hashes(refill_candidates, sickle_root, workers)
    refill_candidates.sort(
        key=lambda record: (str(record["selection_rank"]), record["question_id"])
    )
    refilled = []
    refilled_counts = Counter()
    used_groups = {str(record["visual_group_id"]) for record in kept}
    for record in refill_candidates:
        task = str(record["quota_key"])
        if refilled_counts[task] >= missing[task]:
            continue
        visual_group = str(record["visual_group_id"])
        content = str(record["content_sha256"])
        if visual_group in used_groups or content in seen_content:
            continue
        used_groups.add(visual_group)
        seen_content.add(content)
        refilled_counts[task] += 1
        refilled.append(record)

    if refilled_counts != missing:
        raise CapacityError(
            "SICKLE unique-content refill capacity failed: "
            f"refilled={dict(refilled_counts)}, required={dict(missing)}"
        )
    output = [*kept, *refilled]
    if Counter(record["quota_key"] for record in output) != Counter(
        record["quota_key"] for record in selected
    ):
        raise RuntimeError("SICKLE content refill changed task quotas")
    if len({record["content_sha256"] for record in output}) != len(output):
        raise RuntimeError("SICKLE content refill retained duplicate visual content")
    if len({record["visual_group_id"] for record in output}) != len(output):
        raise RuntimeError("SICKLE content refill reused a visual group")
    return output, {
        "duplicate_hash_count": len(
            {record["content_sha256"] for record in removed}
        ),
        "duplicate_record_excess": len(removed),
        "refilled_by_task": dict(sorted(refilled_counts.items())),
        "candidate_records_hashed": len(refill_candidates),
        "passed": True,
    }


def finalize_whu_hashes(records: list[dict[str, Any]], manifest_path: Path) -> None:
    from agrimoe.data.envi import WHUHiPatchDataset

    dataset = WHUHiPatchDataset(manifest_path, "train")
    for record in records:
        cube = dataset.raster.read_window(
            int(record["row"]),
            int(record["column"]),
            int(record["patch_size"]),
            int(record["patch_size"]),
        )
        contiguous = np.ascontiguousarray(cube)
        digest = hashlib.sha256(contiguous.tobytes(order="C")).hexdigest()
        record["component_sha256s"] = {"hsi_patch": digest}
        record["content_sha256"] = digest
        record["source_raster_header"] = str(dataset.raster.header_path.resolve())
        record["source_raster_data"] = str(dataset.raster.data_path.resolve())


def _select_dataset(
    dataset: str,
    groups: Mapping[str, Mapping[str, Any]],
    protocol: ManifestProtocol,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    quotas = {
        item.quota_key: item.quota for item in protocol.task_specs if item.dataset == dataset
    }
    return allocate_visual_groups_to_tasks(
        groups, quotas, namespace=f"{protocol.namespace}|{dataset}"
    )


def build_production_shards(
    config: Mapping[str, Any],
    protocol: ManifestProtocol,
    *,
    formal_test_config: Path,
    sickle_split: Path,
    agvision_exclusions: Path,
    agvision_report: Path,
    hash_workers: int,
    provenance: dict[str, Any],
) -> tuple[list[list[dict[str, Any]]], list[IdentityBoundary], dict[str, Any]]:
    sources = {key: resolve_path(value["path"]) for key, value in config["sources"].items()}
    plant_registry, registry_boundaries, registry_audit = load_registry_context(
        sources["identity_registry"]
    )
    formal_boundary, formal_audit = load_formal_test_boundary(formal_test_config)
    sickle_boundaries, sickle_denied, sickle_boundary_audit = load_sickle_identity_boundaries(
        sickle_split
    )
    boundaries = [*registry_boundaries, formal_boundary, *sickle_boundaries]
    denied_components = set().union(*(boundary.component_sha256s for boundary in boundaries))

    exclusion_evidence = verified_file(
        agvision_exclusions,
        EXPECTED_AGVISION_EXCLUSIONS_SHA256,
        "Agriculture-Vision exclusions",
    )
    report_evidence = verified_file(
        agvision_report, EXPECTED_AGVISION_REPORT_SHA256, "Agriculture-Vision report"
    )
    exclusions = json.loads(agvision_exclusions.read_text())
    excluded_ids = {str(item["sample_id"]) for item in exclusions}
    if len(excluded_ids) != 659:
        raise ValueError("Agriculture-Vision exclusion count drifted")
    report = json.loads(agvision_report.read_text())
    if report.get("passed") is not True or int(report["excluded_identity_count"]) != 659:
        raise ValueError("Agriculture-Vision source report is not passing")

    provenance["boundaries"] = {
        "registry_projection": registry_audit,
        "unified_formal_test": formal_audit,
        "sickle": sickle_boundary_audit,
        "agriculture_vision_exclusions": exclusion_evidence,
        "agriculture_vision_report": report_evidence,
        "test_answers_read": False,
        "test_predictions_read": False,
    }

    # Historical calibration/internal-test identities came from official Train and are
    # eligible here; the official validation identities remain denied above.
    sickle_groups, sickle_source_audit = load_sickle_candidate_groups(
        sources["sickle_table"], sickle_denied
    )
    sickle_selected, sickle_selection = _select_dataset("SICKLE", sickle_groups, protocol)

    plant_groups, plant_source_audit = load_plant_candidate_groups(
        sources["plant_parquet"], plant_registry, denied_components
    )
    plant_selected, plant_selection = _select_dataset(
        "PlantExpertVQA", plant_groups, protocol
    )
    agvision_groups, agvision_source_audit = load_agvision_candidate_groups(
        sources["agriculture_vision"], excluded_ids
    )
    agvision_selected, agvision_selection = _select_dataset(
        "Agriculture-Vision", agvision_groups, protocol
    )
    bigearth_groups, bigearth_source_audit = load_bigearthnet_candidate_groups(
        sources["bigearthnet_manifest"], sources["bigearthnet_labels"], protocol.namespace
    )
    bigearth_selected, bigearth_selection = _select_dataset(
        "BigEarthNet-S2", bigearth_groups, protocol
    )
    whu_groups, whu_source_audit = load_whu_candidate_groups(sources["whu_longkou_manifest"])
    whu_selected, whu_selection = _select_dataset("WHU-Hi", whu_groups, protocol)

    finalize_plant_hashes(plant_selected, hash_workers)
    finalize_agvision_hashes(agvision_selected, hash_workers)
    finalize_bigearthnet_hashes(bigearth_selected, hash_workers)
    finalize_sickle_hashes(
        sickle_selected, resolve_path(config["cache"]["sickle_root"]), hash_workers
    )
    sickle_selected, sickle_content_audit = refill_sickle_content_duplicates(
        sickle_selected,
        sickle_groups,
        sickle_root=resolve_path(config["cache"]["sickle_root"]),
        workers=hash_workers,
        namespace=protocol.namespace,
    )
    sickle_selection["unique_content_refill"] = sickle_content_audit
    finalize_whu_hashes(whu_selected, sources["whu_longkou_manifest"])
    selected = [
        *plant_selected,
        *agvision_selected,
        *bigearth_selected,
        *sickle_selected,
        *whu_selected,
    ]
    shards = assign_records_to_shards(selected, protocol)
    selection_audits = {
        "PlantExpertVQA": {"source": plant_source_audit, "selection": plant_selection},
        "Agriculture-Vision": {
            "source": agvision_source_audit,
            "selection": agvision_selection,
        },
        "BigEarthNet-S2": {
            "source": bigearth_source_audit,
            "selection": bigearth_selection,
        },
        "SICKLE": {"source": sickle_source_audit, "selection": sickle_selection},
        "WHU-Hi": {"source": whu_source_audit, "selection": whu_selection},
    }
    return shards, boundaries, selection_audits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--config-sha256")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--formal-test-config", type=Path, default=DEFAULT_FORMAL_TEST_CONFIG)
    parser.add_argument("--sickle-split-manifest", type=Path, default=DEFAULT_SICKLE_SPLIT)
    parser.add_argument("--agvision-exclusions", type=Path, default=DEFAULT_AGVISION_EXCLUSIONS)
    parser.add_argument("--agvision-report", type=Path, default=DEFAULT_AGVISION_REPORT)
    parser.add_argument("--hash-workers", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite manifest directory: {output_dir}")
    config, config_sha256, provenance = load_config(args.config, args.config_sha256)
    protocol = production_protocol(config)
    shards, boundaries, selection_audits = build_production_shards(
        config,
        protocol,
        formal_test_config=args.formal_test_config.resolve(),
        sickle_split=args.sickle_split_manifest.resolve(),
        agvision_exclusions=args.agvision_exclusions.resolve(),
        agvision_report=args.agvision_report.resolve(),
        hash_workers=args.hash_workers,
        provenance=provenance,
    )
    preflight = run_preflight(
        shards,
        protocol,
        boundaries,
        provenance=provenance,
        selection_audits=selection_audits,
    )
    if not preflight["passed"]:
        failed = [name for name, passed in preflight["checks"].items() if not passed]
        print(
            json.dumps(
                {
                    "status": "CPU_PREFLIGHT_FAILED",
                    "failed_checks": failed,
                    "overlap_audit": preflight["overlap_audit"],
                },
                indent=2,
            ),
            flush=True,
        )
        raise PermissionError(f"CPU preflight gates failed: {failed}")
    marker = commit_outputs(
        output_dir,
        shards,
        preflight,
        protocol,
        config_sha256=config_sha256,
        provenance=provenance,
    )
    print(json.dumps(marker, indent=2), flush=True)


if __name__ == "__main__":
    main()
