#!/usr/bin/env python3
"""Run preregistered non-Test native probes on frozen W24 v7 features."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from agrimoe.data import (
    BigEarthNetMSIPatchDataset,
    ConceptVocabulary,
    MultimodalCollator,
    WHUHiPatchDataset,
)
from agrimoe.data.stage4_cache import (
    atomic_torch_save,
    atomic_write_bytes,
    atomic_write_json,
    sha256_file,
)
from agrimoe.evaluation.linear_probe import ordered_ids_sha256
from agrimoe.models.query_former import Stage2QueryModel
from scripts.build_uft_r2s_factor_cache import load_final_visual_tokenizer
from scripts.evaluate_track_v_linear_probe import (
    fit_multilabel_probe,
    fit_single_label_probe,
    score_probe,
    set_seed,
)
from scripts.train_stage2_vlm_acceptance import (
    encode_qwen_questions,
    load_query_config,
)

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
ALLOWED_SPLITS = ("train", "development")
DATASETS = ("bigearthnet", "whu_longkou")
STATUS = "W24_V7_NATIVE_PROBE_NON_TEST_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    subparsers = parser.add_subparsers(dest="action", required=True)
    subparsers.add_parser("neutral", help="encode and freeze the label-free neutral prompt")
    extract = subparsers.add_parser("extract", help="extract one frozen Train/Development cache")
    extract.add_argument("--dataset", choices=DATASETS, required=True)
    extract.add_argument("--split", choices=ALLOWED_SPLITS, required=True)
    probe = subparsers.add_parser("probe", help="fit on Train and score Development")
    probe.add_argument("--dataset", choices=DATASETS, required=True)
    probe.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def resolve_workspace_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (WORKSPACE / path).resolve()


def require_sha256(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected}")
    return observed


def validate_non_test_protocol(protocol: dict[str, Any]) -> None:
    """Fail closed unless the protocol exposes only Train and Development."""

    if protocol.get("format_version") != 1 or protocol.get("status") != STATUS:
        raise ValueError("native-probe protocol identity is invalid")
    boundary = protocol.get("data_boundary")
    if not isinstance(boundary, dict):
        raise TypeError("native-probe protocol lacks a data boundary")
    if tuple(boundary.get("allowed_splits", ())) != ALLOWED_SPLITS:
        raise PermissionError("native-probe protocol must allow only Train and Development")
    if boundary.get("formal_evaluation_authorized") is not False:
        raise PermissionError("native-probe protocol unexpectedly authorizes formal evaluation")
    if int(boundary.get("formal_or_test_forwards", -1)) != 0:
        raise PermissionError("native-probe protocol has a nonzero formal/Test forward budget")
    if int(boundary.get("model_parameter_updates", -1)) != 0:
        raise PermissionError("native-probe protocol must freeze every W24 v7 parameter")

    datasets = protocol.get("datasets")
    if not isinstance(datasets, dict) or tuple(datasets) != DATASETS:
        raise ValueError("native-probe dataset registry changed")
    for name, config in datasets.items():
        if set(config.get("splits", {})) != set(ALLOWED_SPLITS):
            raise PermissionError(f"{name} exposes an unregistered split")
        for split in ALLOWED_SPLITS:
            split_config = config["splits"][split]
            if int(split_config.get("sample_count", 0)) <= 0:
                raise ValueError(f"{name}/{split} has no registered samples")
            source_split = split_config.get("source_split")
            expected = split if split == "train" else "val"
            if source_split != expected:
                raise PermissionError(f"{name}/{split} maps to {source_split!r}, not {expected!r}")

    prompt = protocol.get("feature_extraction", {}).get("neutral_prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("native-probe neutral prompt must be non-empty")
    if protocol["feature_extraction"].get("task_conditioning") != "disabled":
        raise PermissionError("native-probe task conditioning must be disabled")
    if protocol["feature_extraction"].get("concept_conditioning") != "disabled":
        raise PermissionError("native-probe concept conditioning must be disabled")


def merge_protocol(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively apply an immutable engineering-retry overlay."""

    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_protocol(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_protocol(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    resolved = path.expanduser().resolve() if path.is_absolute() else resolve_workspace_path(path)
    observed = require_sha256(resolved, expected_sha256, "native-probe protocol")
    payload = load_json(resolved)
    parent_record = payload.get("parent_protocol")
    if parent_record is None:
        protocol = payload
    else:
        if not isinstance(parent_record, dict) or not isinstance(payload.get("overrides"), dict):
            raise TypeError("engineering-retry protocol lacks a parent or overrides object")
        parent_path = resolve_workspace_path(parent_record["path"])
        parent_sha256 = require_sha256(
            parent_path,
            str(parent_record["sha256"]),
            "native-probe parent protocol",
        )
        protocol = merge_protocol(load_json(parent_path), payload["overrides"])
        protocol["engineering_retry"] = payload.get("engineering_retry")
        protocol["parent_protocol"] = {
            "path": str(parent_path),
            "sha256": parent_sha256,
        }
    validate_non_test_protocol(protocol)
    for relative, expected in protocol["implementation_sha256"].items():
        require_sha256(
            resolve_workspace_path(relative),
            str(expected),
            f"implementation {relative}",
        )
    return protocol, observed


def verify_runtime_inputs(protocol: dict[str, Any]) -> dict[str, Any]:
    audit: dict[str, Any] = {}
    for name in (
        "checkpoint",
        "concept_vocabulary",
        "query_config",
        "stage1_checkpoint",
        "dofa_checkpoint",
        "u2_checkpoint",
        "r6_run_config",
    ):
        record = protocol["runtime_inputs"][name]
        path = resolve_workspace_path(record["path"])
        audit[name] = {
            "path": str(path),
            "sha256": require_sha256(path, str(record["sha256"]), name),
        }
    qwen = protocol["runtime_inputs"]["qwen_model"]
    qwen_root = resolve_workspace_path(qwen["path"])
    qwen_files = {}
    for relative, expected in qwen["files"].items():
        path = qwen_root / relative
        qwen_files[relative] = require_sha256(path, str(expected), f"Qwen {relative}")
    audit["qwen_model"] = {"path": str(qwen_root), "files": qwen_files}
    return audit


def output_root(protocol: dict[str, Any]) -> Path:
    return resolve_workspace_path(protocol["execution"]["output_root"])


def neutral_paths(protocol: dict[str, Any]) -> tuple[Path, Path]:
    root = output_root(protocol)
    return root / "neutral_prompt.pt", root / "neutral_prompt.report.json"


def neutral_identity(protocol_sha256: str, protocol: dict[str, Any]) -> dict[str, Any]:
    prompt = protocol["feature_extraction"]["neutral_prompt"]
    return {
        "format_version": 1,
        "protocol_sha256": protocol_sha256,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "conditioning": {
            "task_mask": False,
            "concept_mask": False,
            "text_mask": True,
        },
    }


def validate_neutral_identity(
    observed: Any, protocol_sha256: str, protocol: dict[str, Any]
) -> None:
    if not isinstance(observed, dict):
        raise TypeError("neutral prompt cache identity must be an object")
    allowed = {
        protocol_sha256,
        *(str(value) for value in protocol.get("compatible_neutral_protocol_sha256", [])),
    }
    if observed.get("protocol_sha256") not in allowed:
        raise ValueError("neutral prompt cache protocol identity differs")
    normalized = {**observed, "protocol_sha256": protocol_sha256}
    if normalized != neutral_identity(protocol_sha256, protocol):
        raise ValueError("neutral prompt cache identity differs")


def load_neutral_embedding(
    protocol: dict[str, Any], protocol_sha256: str
) -> tuple[torch.Tensor, dict[str, Any]]:
    cache_path, report_path = neutral_paths(protocol)
    if not cache_path.is_file() or not report_path.is_file():
        raise FileNotFoundError("neutral prompt cache is incomplete; run the neutral action first")
    report = load_json(report_path)
    identity = report.get("identity")
    validate_neutral_identity(identity, protocol_sha256, protocol)
    cache_sha256 = require_sha256(
        cache_path, str(report["cache_sha256"]), "neutral prompt cache"
    )
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    if payload.get("identity") != identity:
        raise ValueError("neutral prompt tensor identity differs")
    embedding = payload.get("embedding")
    expected_dim = int(protocol["feature_extraction"]["text_embedding_dim"])
    if not isinstance(embedding, torch.Tensor) or embedding.shape != (1, expected_dim):
        raise ValueError("neutral prompt embedding shape differs")
    if not torch.isfinite(embedding).all():
        raise FloatingPointError("neutral prompt embedding contains NaN or Inf")
    return embedding.float(), {
        "path": str(cache_path),
        "sha256": cache_sha256,
        "report_path": str(report_path),
        "report_sha256": sha256_file(report_path),
    }


def prepare_neutral_embedding(
    protocol: dict[str, Any], protocol_sha256: str, runtime: dict[str, Any], device: torch.device
) -> dict[str, Any]:
    cache_path, report_path = neutral_paths(protocol)
    if cache_path.exists() or report_path.exists():
        _, audit = load_neutral_embedding(protocol, protocol_sha256)
        return {"status": "NEUTRAL_PROMPT_ALREADY_COMPLETE", **audit}
    prompt = protocol["feature_extraction"]["neutral_prompt"]
    embedding = encode_qwen_questions(
        [prompt], Path(runtime["qwen_model"]["path"]), device
    ).float()
    expected_dim = int(protocol["feature_extraction"]["text_embedding_dim"])
    if embedding.shape != (1, expected_dim) or not torch.isfinite(embedding).all():
        raise RuntimeError("Qwen neutral prompt encoder returned an invalid tensor")
    identity = neutral_identity(protocol_sha256, protocol)
    atomic_torch_save(
        cache_path,
        {"format_version": 1, "identity": identity, "embedding": embedding},
    )
    report = {
        "format_version": 1,
        "status": "W24_V7_NEUTRAL_PROMPT_FROZEN",
        "identity": identity,
        "cache_path": str(cache_path),
        "cache_sha256": sha256_file(cache_path),
        "embedding_shape": list(embedding.shape),
        "label_or_option_text_used": False,
        "model_parameter_updates": 0,
        "runtime_inputs": runtime,
    }
    atomic_write_json(report_path, report)
    return report


def dataset_manifest(protocol: dict[str, Any], dataset: str) -> tuple[Path, dict[str, Any]]:
    record = protocol["datasets"][dataset]["manifest"]
    path = resolve_workspace_path(record["path"])
    require_sha256(path, str(record["sha256"]), f"{dataset} manifest")
    return path, load_json(path)


def registered_sample_ids(manifest: dict[str, Any], source_split: str, dataset: str) -> list[str]:
    records = manifest.get("patches")
    if not isinstance(records, list):
        raise TypeError(f"{dataset} manifest has no patch list")
    key = "patch_id" if dataset == "bigearthnet" else "sample_id"
    sample_ids = [str(record[key]) for record in records if record.get("split") == source_split]
    if not sample_ids or len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"{dataset}/{source_split} sample IDs are empty or duplicated")
    return sample_ids


def build_dataset(
    protocol: dict[str, Any], dataset: str, split: str
) -> tuple[Dataset[Any], list[str], dict[str, Any]]:
    if split not in ALLOWED_SPLITS:
        raise PermissionError(f"unregistered native-probe split: {split}")
    config = protocol["datasets"][dataset]
    split_config = config["splits"][split]
    source_split = str(split_config["source_split"])
    manifest_path, manifest = dataset_manifest(protocol, dataset)
    sample_ids = registered_sample_ids(manifest, source_split, dataset)
    source_audit = {}
    for name, record in config.get("source_files", {}).items():
        source_path = resolve_workspace_path(record["path"])
        source_audit[name] = {
            "path": str(source_path),
            "sha256": require_sha256(
                source_path, str(record["sha256"]), f"{dataset} source {name}"
            ),
        }
    if dataset == "bigearthnet":
        labels = config["labels"]
        labels_path = resolve_workspace_path(labels["path"])
        labels_sha256 = require_sha256(
            labels_path, str(labels["sha256"]), "BigEarthNet labels"
        )
        source: Dataset[Any] = BigEarthNetMSIPatchDataset(
            manifest_path,
            source_split,
            include_derived_rgb=False,
            label_index_path=labels_path,
        )
        data_audit = {"labels_path": str(labels_path), "labels_sha256": labels_sha256}
    else:
        source = WHUHiPatchDataset(manifest_path, source_split)
        data_audit = {}
    expected = int(split_config["sample_count"])
    if len(source) != expected or len(sample_ids) != expected:
        raise RuntimeError(
            f"{dataset}/{split} count changed: dataset={len(source)} "
            f"IDs={len(sample_ids)} expected={expected}"
        )
    id_key = "patch_id" if dataset == "bigearthnet" else "sample_id"
    observed_ids = [str(record[id_key]) for record in getattr(source, "records")]
    if observed_ids != sample_ids:
        raise RuntimeError(f"{dataset}/{split} loader order differs from the manifest")
    return source, sample_ids, {
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "source_split": source_split,
        "sample_count": expected,
        "sample_order_sha256": ordered_ids_sha256(sample_ids),
        "source_files": source_audit,
        **data_audit,
    }


def build_label_free_query_inputs(
    batch_size: int,
    concept_count: int,
    neutral_embedding: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if batch_size <= 0 or concept_count <= 0:
        raise ValueError("label-free query input dimensions must be positive")
    if neutral_embedding.ndim != 2 or neutral_embedding.shape[0] != 1:
        raise ValueError("neutral embedding must have shape [1,D]")
    return {
        "task_ids": torch.full((batch_size,), -1, dtype=torch.long, device=device),
        "task_mask": torch.zeros(batch_size, dtype=torch.bool, device=device),
        "concept_targets": torch.zeros(
            (batch_size, concept_count), dtype=torch.float32, device=device
        ),
        "concept_mask": torch.zeros(
            (batch_size, concept_count), dtype=torch.bool, device=device
        ),
        "text_embeddings": neutral_embedding.to(device).expand(batch_size, -1),
        "text_mask": torch.ones(batch_size, dtype=torch.bool, device=device),
    }


def build_frozen_query_model(
    protocol: dict[str, Any], runtime: dict[str, Any], device: torch.device
) -> tuple[Stage2QueryModel, dict[str, Any]]:
    _, query_config = load_query_config(Path(runtime["query_config"]["path"]))
    vocabulary = ConceptVocabulary.load(runtime["concept_vocabulary"]["path"])
    architecture = protocol["feature_extraction"]["query_model"]
    model = Stage2QueryModel(
        visual_dim=int(architecture["visual_dim"]),
        hidden_dim=int(architecture["hidden_dim"]),
        output_dim=int(architecture["output_dim"]),
        num_tasks=int(architecture["num_tasks"]),
        concept_vocabulary_size=vocabulary.size,
        text_embedding_dim=int(protocol["feature_extraction"]["text_embedding_dim"]),
        query_config=query_config,
        num_layers=int(architecture["num_layers"]),
        num_heads=int(architecture["num_heads"]),
    )
    model.enable_r2s_repair(
        question_queries=int(architecture["dedicated_question_queries"]), visual_anchor=True
    )
    model.set_concept_conditioning(False)
    checkpoint = torch.load(
        runtime["checkpoint"]["path"], map_location="cpu", weights_only=False
    )
    source = checkpoint.get("model_state")
    if not isinstance(source, dict):
        raise TypeError("W24 v7 checkpoint has no model_state")
    prefix = "stage2_model.query_model."
    state = {
        name.removeprefix(prefix): value
        for name, value in source.items()
        if name.startswith(prefix)
    }
    if not state:
        raise ValueError("W24 v7 checkpoint has no Query-Former tensors")
    expected = set(model.state_dict())
    if set(state) != expected:
        missing = sorted(expected.difference(state))
        unexpected = sorted(set(state).difference(expected))
        raise ValueError(
            "W24 v7 Query-Former tensor set mismatch: "
            f"missing={missing[:4]} unexpected={unexpected[:4]}"
        )
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval().to(device)
    return model, {
        "checkpoint_path": runtime["checkpoint"]["path"],
        "checkpoint_sha256": runtime["checkpoint"]["sha256"],
        "tensor_count": len(state),
        "concept_count": vocabulary.size,
        "feature_name": "stage2_model.query_model.pooled_query",
        "feature_dim": int(architecture["hidden_dim"]),
        "task_conditioning": False,
        "concept_conditioning": False,
    }


def extraction_identity(
    protocol_sha256: str,
    dataset: str,
    split: str,
    data_audit: dict[str, Any],
    neutral_audit: dict[str, Any],
    checkpoint_sha256: str,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "protocol_sha256": protocol_sha256,
        "dataset": dataset,
        "split": split,
        "sample_count": int(data_audit["sample_count"]),
        "sample_order_sha256": data_audit["sample_order_sha256"],
        "manifest_sha256": data_audit["manifest_sha256"],
        "labels_sha256": data_audit.get("labels_sha256"),
        "neutral_embedding_sha256": neutral_audit["sha256"],
        "checkpoint_sha256": checkpoint_sha256,
    }


def empty_progress(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "format_version": 1,
        "identity": identity,
        "next_index": 0,
        "processed_batch_count": 0,
        "resume_count": 0,
        "features": [],
        "targets": [],
        "sample_ids": [],
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def validate_progress(
    state: dict[str, Any], identity: dict[str, Any], registered_ids: Sequence[str]
) -> None:
    if state.get("format_version") != 1 or state.get("identity") != identity:
        raise ValueError("native-probe progress identity differs")
    next_index = int(state.get("next_index", -1))
    if not 0 <= next_index <= int(identity["sample_count"]):
        raise ValueError("native-probe progress index is invalid")
    sample_ids = [str(value) for value in state.get("sample_ids", [])]
    features = state.get("features")
    targets = state.get("targets")
    if not isinstance(features, list) or not isinstance(targets, list):
        raise TypeError("native-probe progress tensors must be lists")
    feature_count = sum(int(value.shape[0]) for value in features)
    target_count = sum(int(value.shape[0]) for value in targets)
    if feature_count != next_index or target_count != next_index or len(sample_ids) != next_index:
        raise ValueError("native-probe progress is not an exact tensor prefix")
    if sample_ids != list(registered_ids[:next_index]):
        raise ValueError("native-probe progress sample order differs")


def target_tensor(batch: Any, dataset: str) -> torch.Tensor:
    if dataset == "bigearthnet":
        if any(not isinstance(value, torch.Tensor) for value in batch.targets):
            raise TypeError("BigEarthNet batch has a missing multi-label target")
        return torch.stack(list(batch.targets)).float()
    labels = []
    for metadata in batch.metadata:
        label = int(metadata["dominant_label"])
        if label <= 0:
            raise ValueError("WHU-Hi dominant labels must be one-based positive IDs")
        labels.append(label - 1)
    return torch.tensor(labels, dtype=torch.long)


def cache_paths(protocol: dict[str, Any], dataset: str, split: str) -> tuple[Path, Path, Path]:
    root = output_root(protocol) / "features" / dataset
    return root / f"{split}.pt", root / f"{split}.report.json", root / f"{split}.progress.pt"


def parameter_versions(module: nn.Module) -> dict[str, int]:
    return {name: int(parameter._version) for name, parameter in module.named_parameters()}


def collate_native(samples: list[Any]) -> Any:
    return MultimodalCollator(variable_bands="pad")(samples)


def extract_features(
    protocol: dict[str, Any],
    protocol_sha256: str,
    runtime: dict[str, Any],
    dataset_name: str,
    split: str,
    device: torch.device,
) -> dict[str, Any]:
    if device.type != "cuda":
        raise RuntimeError("frozen W24 v7 visual feature extraction requires CUDA")
    dataset, registered_ids, data_audit = build_dataset(protocol, dataset_name, split)
    neutral, neutral_audit = load_neutral_embedding(protocol, protocol_sha256)
    identity = extraction_identity(
        protocol_sha256,
        dataset_name,
        split,
        data_audit,
        neutral_audit,
        runtime["checkpoint"]["sha256"],
    )
    cache_path, report_path, progress_path = cache_paths(protocol, dataset_name, split)
    if cache_path.exists() or report_path.exists():
        raise FileExistsError(f"refusing to overwrite completed native-probe cache: {cache_path}")

    if progress_path.exists():
        state = torch.load(progress_path, map_location="cpu", weights_only=False)
        validate_progress(state, identity, registered_ids)
        state["resume_count"] = int(state["resume_count"]) + 1
        torch.set_rng_state(state["torch_rng_state"])
        if state["cuda_rng_state"]:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    else:
        state = empty_progress(identity)

    query_model, query_audit = build_frozen_query_model(protocol, runtime, device)
    visual_args = SimpleNamespace(
        stage1_checkpoint=Path(runtime["stage1_checkpoint"]["path"]),
        dofa_checkpoint=Path(runtime["dofa_checkpoint"]["path"]),
        dofa_source_root=resolve_workspace_path(protocol["runtime_inputs"]["dofa_source_root"]),
        u2_checkpoint=Path(runtime["u2_checkpoint"]["path"]),
        r6_run_dir=Path(runtime["r6_run_config"]["path"]).parent,
    )
    visual, rgb_adapter, visual_audit = load_final_visual_tokenizer(visual_args, device)
    before = {
        "query_model": parameter_versions(query_model),
        "visual_tokenizer": parameter_versions(visual),
        "rgb_adapter": parameter_versions(rgb_adapter),
    }
    next_index = int(state["next_index"])
    subset = Subset(dataset, range(next_index, len(dataset)))
    batch_size = int(protocol["feature_extraction"]["batch_size"][dataset_name])
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(protocol["feature_extraction"]["workers"]),
        pin_memory=True,
        collate_fn=collate_native,
    )
    checkpoint_interval = int(protocol["feature_extraction"]["checkpoint_interval_batches"])
    concept_count = int(query_audit["concept_count"])
    for batch in loader:
        targets = target_tensor(batch, dataset_name)
        images = batch.to(device, non_blocking=True)
        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                visual_output = visual(images)
                rgb_mask = visual_output.mask & (visual_output.modality_ids == 0)
                visual_tokens = rgb_adapter(visual_output.tokens, rgb_mask)
                if not rgb_mask.any() and not torch.equal(
                    visual_tokens, visual_output.tokens
                ):
                    raise RuntimeError("RGB adapter changed an MSI/HSI-only batch")
                label_free = build_label_free_query_inputs(
                    len(batch.sample_ids), concept_count, neutral, device
                )
                output = query_model(
                    visual_tokens,
                    visual_output.mask,
                    modality_ids=visual_output.modality_ids,
                    token_type_ids=visual_output.token_type_ids,
                    **label_free,
                )
        pooled = output.get("pooled_query")
        if not isinstance(pooled, torch.Tensor) or pooled.shape != (
            len(batch.sample_ids),
            int(query_audit["feature_dim"]),
        ):
            raise RuntimeError("W24 v7 Query-Former returned an invalid pooled feature")
        pooled = pooled.float().cpu()
        if not torch.isfinite(pooled).all():
            raise FloatingPointError("W24 v7 native-probe feature contains NaN or Inf")
        start = int(state["next_index"])
        expected_ids = registered_ids[start : start + len(batch.sample_ids)]
        if list(batch.sample_ids) != expected_ids:
            raise RuntimeError("native-probe DataLoader order changed")
        state["features"].append(pooled)
        state["targets"].append(targets.cpu())
        state["sample_ids"].extend(batch.sample_ids)
        state["next_index"] = int(state["next_index"]) + len(batch.sample_ids)
        state["processed_batch_count"] = int(state["processed_batch_count"]) + 1
        due = int(state["processed_batch_count"]) % checkpoint_interval == 0
        if due or int(state["next_index"]) == len(dataset):
            state["torch_rng_state"] = torch.get_rng_state()
            state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
            atomic_torch_save(progress_path, state)
            print(
                json.dumps(
                    {
                        "status": "checkpointed",
                        "dataset": dataset_name,
                        "split": split,
                        "next_index": state["next_index"],
                        "sample_count": len(dataset),
                    }
                ),
                flush=True,
            )

    validate_progress(state, identity, registered_ids)
    if int(state["next_index"]) != len(dataset):
        raise RuntimeError("native-probe extraction stopped before the registered split ended")
    after = {
        "query_model": parameter_versions(query_model),
        "visual_tokenizer": parameter_versions(visual),
        "rgb_adapter": parameter_versions(rgb_adapter),
    }
    if after != before:
        raise RuntimeError("a frozen W24 v7 feature-extraction parameter changed")
    features = torch.cat(state["features"])
    targets = torch.cat(state["targets"])
    payload = {
        "format_version": 1,
        "identity": identity,
        "sample_ids": list(state["sample_ids"]),
        "features": features,
        "targets": targets,
    }
    atomic_torch_save(cache_path, payload)
    report = {
        "format_version": 1,
        "status": "W24_V7_NATIVE_PROBE_FEATURES_COMPLETE",
        "evidence_level": "B-development",
        "formal_result": False,
        "identity": identity,
        "cache_path": str(cache_path),
        "cache_sha256": sha256_file(cache_path),
        "progress_path": str(progress_path),
        "progress_sha256": sha256_file(progress_path),
        "feature_shape": list(features.shape),
        "target_shape": list(targets.shape),
        "resume_count": int(state["resume_count"]),
        "processed_batch_count": int(state["processed_batch_count"]),
        "model_parameter_updates": 0,
        "formal_or_test_forwards": 0,
        "label_or_option_text_used_for_features": False,
        "neutral_prompt": protocol["feature_extraction"]["neutral_prompt"],
        "query_model": query_audit,
        "visual_frontend": visual_audit,
        "data": data_audit,
        "neutral_embedding": neutral_audit,
        "runtime_inputs": runtime,
    }
    atomic_write_json(report_path, report)
    return report


def load_feature_cache(
    protocol: dict[str, Any], protocol_sha256: str, dataset: str, split: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    cache_path, report_path, _ = cache_paths(protocol, dataset, split)
    report = load_json(report_path)
    if report.get("status") != "W24_V7_NATIVE_PROBE_FEATURES_COMPLETE":
        raise ValueError("native-probe feature report is incomplete")
    identity = report.get("identity")
    if not isinstance(identity, dict) or identity.get("protocol_sha256") != protocol_sha256:
        raise ValueError("native-probe feature protocol identity differs")
    if identity.get("dataset") != dataset or identity.get("split") != split:
        raise ValueError("native-probe feature dataset/split identity differs")
    require_sha256(cache_path, str(report["cache_sha256"]), "native-probe feature cache")
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    if payload.get("identity") != identity:
        raise ValueError("native-probe feature tensor identity differs")
    sample_ids = [str(value) for value in payload.get("sample_ids", [])]
    features, targets = payload.get("features"), payload.get("targets")
    if not isinstance(features, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError("native-probe cache lacks feature or target tensors")
    if len(sample_ids) != len(features) or len(targets) != len(features):
        raise ValueError("native-probe cache tensor counts differ")
    if ordered_ids_sha256(sample_ids) != identity["sample_order_sha256"]:
        raise ValueError("native-probe cache sample order differs")
    if not torch.isfinite(features).all():
        raise FloatingPointError("native-probe cached features contain NaN or Inf")
    return payload, {
        "path": str(cache_path),
        "sha256": report["cache_sha256"],
        "report_path": str(report_path),
        "report_sha256": sha256_file(report_path),
    }


def json_lines(rows: Sequence[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode()


def run_probe(
    protocol: dict[str, Any],
    protocol_sha256: str,
    dataset: str,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    if seed not in protocol["linear_probe"]["seeds"]:
        raise ValueError("linear-probe seed is not preregistered")
    set_seed(seed)
    train, train_audit = load_feature_cache(protocol, protocol_sha256, dataset, "train")
    development, development_audit = load_feature_cache(
        protocol, protocol_sha256, dataset, "development"
    )
    if train["features"].shape[1] != development["features"].shape[1]:
        raise ValueError("Train and Development feature dimensions differ")
    config = protocol["datasets"][dataset]
    class_count = int(config["class_count"])
    optimization = protocol["linear_probe"]["optimization"]
    if dataset == "bigearthnet":
        classifier, history = fit_multilabel_probe(
            train["features"], train["targets"], class_count=class_count,
            optimization=optimization, seed=seed, device=device,
        )
    else:
        classifier, history = fit_single_label_probe(
            train["features"], train["targets"], class_count=class_count,
            optimization=optimization, seed=seed, device=device,
        )
    metrics, rows = score_probe(
        classifier,
        development["features"],
        development["targets"],
        dataset="bigearthnet" if dataset == "bigearthnet" else "whu_longkou",
        class_count=class_count,
        threshold=float(protocol["linear_probe"]["multilabel_threshold"]),
    )
    sample_ids = [str(value) for value in development["sample_ids"]]
    for row, sample_id in zip(rows, sample_ids):
        row["sample_id"] = sample_id
    result_dir = output_root(protocol) / "probes" / dataset / f"seed_{seed}"
    if result_dir.exists():
        raise FileExistsError(f"refusing to overwrite native-probe result: {result_dir}")
    result_dir.mkdir(parents=True)
    classifier_path = result_dir / "classifier.pt"
    history_path = result_dir / "history.jsonl"
    rows_path = result_dir / "per_sample.jsonl"
    report_path = result_dir / "report.json"
    atomic_torch_save(
        classifier_path,
        {
            "format_version": 1,
            "protocol_sha256": protocol_sha256,
            "dataset": dataset,
            "seed": seed,
            "feature_dim": classifier.in_features,
            "class_count": classifier.out_features,
            "classifier": classifier.state_dict(),
            "training_rule": "fixed final epoch; no Development checkpoint selection",
        },
    )
    atomic_write_bytes(history_path, json_lines(history))
    atomic_write_bytes(rows_path, json_lines(rows))
    report = {
        "format_version": 1,
        "status": "W24_V7_NATIVE_PROBE_DEVELOPMENT_COMPLETE",
        "evidence_level": "B-development",
        "formal_result": False,
        "dataset": dataset,
        "seed": seed,
        "split": "development",
        "sample_count": len(sample_ids),
        "sample_order_sha256": ordered_ids_sha256(sample_ids),
        "metrics": metrics,
        "protocol_sha256": protocol_sha256,
        "train_cache": train_audit,
        "development_cache": development_audit,
        "classifier": {"path": str(classifier_path), "sha256": sha256_file(classifier_path)},
        "history": {"path": str(history_path), "sha256": sha256_file(history_path)},
        "per_sample": {"path": str(rows_path), "sha256": sha256_file(rows_path)},
        "linear_head_optimizer_steps": len(history),
        "model_parameter_updates": 0,
        "formal_or_test_forwards": 0,
        "selection_use": "Development reporting only; no formal/Test choice",
    }
    atomic_write_json(report_path, report)
    return report


def main() -> None:
    args = parse_args()
    protocol, protocol_sha256 = load_protocol(args.protocol, args.protocol_sha256)
    runtime = verify_runtime_inputs(protocol)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    seed = int(protocol["execution"]["seed"])
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if args.action == "neutral":
        result = prepare_neutral_embedding(protocol, protocol_sha256, runtime, device)
    elif args.action == "extract":
        result = extract_features(
            protocol, protocol_sha256, runtime, args.dataset, args.split, device
        )
    else:
        result = run_probe(protocol, protocol_sha256, args.dataset, args.seed, device)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    gc.collect()


if __name__ == "__main__":
    main()
