#!/usr/bin/env python3
"""Extract atomic expert features from frozen W24 v7 BigEarthNet Train data."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from scripts import evaluate_uft_r2s_w24_v7_native_probes as parent
from scripts.build_uft_r2s_factor_cache import load_final_visual_tokenizer

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
STATUS = "W24_V7_BIGEARTHNET_EXPERT_FEATURES_NON_TEST_PREREGISTERED"
FEATURE_NAMES = (
    "visual_spatial_mean",
    "visual_band_mean",
    "visual_anchor",
    "pooled_query",
    "query_mean",
    "query_std",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", choices=("train", "development"), required=True)
    return parser.parse_args()


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (WORKSPACE / path).resolve()


def require_sha256(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected}")
    return observed


def validate_data_boundary(protocol: dict[str, Any], split: str) -> None:
    boundary = protocol.get("data_boundary", {})
    allowed = tuple(str(value) for value in boundary.get("allowed_splits", []))
    if (
        split not in allowed
        or not allowed
        or any(value not in ("train", "development") for value in allowed)
        or boundary.get("formal_evaluation_authorized") is not False
        or int(boundary.get("formal_or_test_forwards", -1)) != 0
        or int(boundary.get("model_parameter_updates", -1)) != 0
    ):
        raise PermissionError("expert-feature protocol does not fail closed")


def load_protocol(
    path: Path, expected_sha256: str, split: str
) -> tuple[dict[str, Any], str, dict[str, Any], str]:
    resolved = path.expanduser().resolve() if path.is_absolute() else resolve_path(path)
    observed = require_sha256(resolved, expected_sha256, "expert-feature protocol")
    protocol = json.loads(resolved.read_text())
    if protocol.get("format_version") != 1 or protocol.get("status") != STATUS:
        raise ValueError("expert-feature protocol identity differs")
    validate_data_boundary(protocol, split)
    for relative, expected in protocol["implementation_sha256"].items():
        require_sha256(resolve_path(relative), str(expected), f"implementation {relative}")
    record = protocol["parent_native_protocol"]
    parent_protocol, parent_sha256 = parent.load_protocol(
        resolve_path(record["path"]), str(record["sha256"])
    )
    return protocol, observed, parent_protocol, parent_sha256


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.ndim != 3 or mask.shape != values.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("masked mean inputs do not align")
    if not mask.any(dim=1).all():
        raise ValueError("masked mean requires one valid value per sample")
    weights = mask[:, :, None].to(values.dtype)
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


def extract_atomic_features(
    visual_tokens: torch.Tensor,
    visual_mask: torch.Tensor,
    token_type_ids: torch.Tensor,
    query_output: dict[str, Any],
) -> dict[str, torch.Tensor]:
    if token_type_ids.shape != visual_mask.shape or token_type_ids.dtype != torch.long:
        raise ValueError("visual token types do not align")
    spatial_mask = visual_mask & (token_type_ids == 0)
    band_mask = visual_mask & (token_type_ids == 1)
    spatial = masked_mean(visual_tokens, spatial_mask)
    band = masked_mean(visual_tokens, band_mask)
    visual_anchor = query_output.get("visual_anchor")
    pooled_query = query_output.get("pooled_query")
    query_tokens = query_output.get("query_tokens")
    query_mask = query_output.get("query_mask")
    if (
        not isinstance(visual_anchor, torch.Tensor)
        or not isinstance(pooled_query, torch.Tensor)
        or not isinstance(query_tokens, torch.Tensor)
        or not isinstance(query_mask, torch.Tensor)
    ):
        raise TypeError("Query-Former output lacks registered expert features")
    query_mean = masked_mean(query_tokens, query_mask)
    centered = query_tokens - query_mean[:, None, :]
    query_variance = masked_mean(centered.square(), query_mask)
    features = {
        "visual_spatial_mean": spatial,
        "visual_band_mean": band,
        "visual_anchor": visual_anchor,
        "pooled_query": pooled_query,
        "query_mean": query_mean,
        "query_std": query_variance.clamp_min(0).sqrt(),
    }
    if tuple(features) != FEATURE_NAMES:
        raise RuntimeError("expert-feature order changed")
    batch_size = len(visual_tokens)
    if any(value.ndim != 2 or len(value) != batch_size for value in features.values()):
        raise ValueError("expert-feature tensors have invalid shapes")
    if any(not torch.isfinite(value).all() for value in features.values()):
        raise FloatingPointError("expert-feature tensors contain NaN or Inf")
    return features


def extraction_identity(
    protocol_sha256: str,
    parent_protocol_sha256: str,
    split: str,
    data_audit: dict[str, Any],
    checkpoint_sha256: str,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "protocol_sha256": protocol_sha256,
        "parent_protocol_sha256": parent_protocol_sha256,
        "dataset": "bigearthnet",
        "split": split,
        "sample_count": int(data_audit["sample_count"]),
        "sample_order_sha256": data_audit["sample_order_sha256"],
        "manifest_sha256": data_audit["manifest_sha256"],
        "labels_sha256": data_audit["labels_sha256"],
        "checkpoint_sha256": checkpoint_sha256,
        "feature_names": list(FEATURE_NAMES),
    }


def empty_progress(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "format_version": 1,
        "identity": identity,
        "next_index": 0,
        "processed_batch_count": 0,
        "resume_count": 0,
        "features": {name: [] for name in FEATURE_NAMES},
        "targets": [],
        "sample_ids": [],
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def validate_progress(
    state: dict[str, Any], identity: dict[str, Any], registered_ids: list[str]
) -> None:
    if state.get("format_version") != 1 or state.get("identity") != identity:
        raise ValueError("expert-feature progress identity differs")
    next_index = int(state.get("next_index", -1))
    if not 0 <= next_index <= int(identity["sample_count"]):
        raise ValueError("expert-feature progress index is invalid")
    features = state.get("features")
    if not isinstance(features, dict) or tuple(features) != FEATURE_NAMES:
        raise ValueError("expert-feature progress names differ")
    for name, chunks in features.items():
        feature_count = (
            sum(int(value.shape[0]) for value in chunks)
            if isinstance(chunks, list)
            else -1
        )
        if feature_count != next_index:
            raise ValueError(f"expert-feature progress count differs for {name}")
    targets = state.get("targets")
    sample_ids = [str(value) for value in state.get("sample_ids", [])]
    if not isinstance(targets, list) or sum(int(value.shape[0]) for value in targets) != next_index:
        raise ValueError("expert-feature target progress count differs")
    if len(sample_ids) != next_index or sample_ids != registered_ids[:next_index]:
        raise ValueError("expert-feature progress sample order differs")


def cache_paths(protocol: dict[str, Any], split: str) -> tuple[Path, Path, Path]:
    root = resolve_path(protocol["execution"]["output_root"])
    return root / f"{split}.pt", root / f"{split}.report.json", root / f"{split}.progress.pt"


def parameter_versions(module: nn.Module) -> dict[str, int]:
    return {name: int(parameter._version) for name, parameter in module.named_parameters()}


def main() -> None:
    args = parse_args()
    protocol, protocol_sha256, parent_protocol, parent_sha256 = load_protocol(
        args.protocol, args.protocol_sha256, args.split
    )
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("expert-feature extraction requires CUDA")
    runtime = parent.verify_runtime_inputs(parent_protocol)
    dataset, registered_ids, data_audit = parent.build_dataset(
        parent_protocol, "bigearthnet", args.split
    )
    identity = extraction_identity(
        protocol_sha256,
        parent_sha256,
        args.split,
        data_audit,
        runtime["checkpoint"]["sha256"],
    )
    cache_path, report_path, progress_path = cache_paths(protocol, args.split)
    if cache_path.exists() or report_path.exists():
        raise FileExistsError(f"refusing to overwrite expert-feature cache: {cache_path}")
    if progress_path.exists():
        state = torch.load(progress_path, map_location="cpu", weights_only=False)
        validate_progress(state, identity, registered_ids)
        state["resume_count"] = int(state["resume_count"]) + 1
        torch.set_rng_state(state["torch_rng_state"])
        if state["cuda_rng_state"]:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    else:
        state = empty_progress(identity)

    neutral, neutral_audit = parent.load_neutral_embedding(parent_protocol, parent_sha256)
    query_model, query_audit = parent.build_frozen_query_model(
        parent_protocol, runtime, device
    )
    visual_args = SimpleNamespace(
        stage1_checkpoint=Path(runtime["stage1_checkpoint"]["path"]),
        dofa_checkpoint=Path(runtime["dofa_checkpoint"]["path"]),
        dofa_source_root=parent.resolve_workspace_path(
            parent_protocol["runtime_inputs"]["dofa_source_root"]
        ),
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
    loader = DataLoader(
        Subset(dataset, range(next_index, len(dataset))),
        batch_size=int(protocol["execution"]["batch_size"]),
        shuffle=False,
        num_workers=int(protocol["execution"]["workers"]),
        pin_memory=True,
        collate_fn=parent.collate_native,
    )
    interval = int(protocol["execution"]["checkpoint_interval_batches"])
    concept_count = int(query_audit["concept_count"])
    for batch in loader:
        targets = parent.target_tensor(batch, "bigearthnet")
        images = batch.to(device, non_blocking=True)
        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                visual_output = visual(images)
                if not isinstance(visual_output.token_type_ids, torch.Tensor):
                    raise TypeError("BigEarthNet visual tokens lack token-type IDs")
                rgb_mask = visual_output.mask & (visual_output.modality_ids == 0)
                visual_tokens = rgb_adapter(visual_output.tokens, rgb_mask)
                if rgb_mask.any():
                    raise RuntimeError("BigEarthNet expert extraction received RGB tokens")
                label_free = parent.build_label_free_query_inputs(
                    len(batch.sample_ids), concept_count, neutral, device
                )
                query_output = query_model(
                    visual_tokens,
                    visual_output.mask,
                    modality_ids=visual_output.modality_ids,
                    token_type_ids=visual_output.token_type_ids,
                    **label_free,
                )
                atomic_features = extract_atomic_features(
                    visual_tokens,
                    visual_output.mask,
                    visual_output.token_type_ids,
                    query_output,
                )
        start = int(state["next_index"])
        expected_ids = registered_ids[start : start + len(batch.sample_ids)]
        if list(batch.sample_ids) != expected_ids:
            raise RuntimeError("expert-feature DataLoader order changed")
        for name, values in atomic_features.items():
            expected_dim = int(protocol["features"][name]["dim"])
            if values.shape != (len(batch.sample_ids), expected_dim):
                raise ValueError(f"expert-feature dimension differs for {name}")
            state["features"][name].append(values.float().cpu())
        state["targets"].append(targets.cpu())
        state["sample_ids"].extend(batch.sample_ids)
        state["next_index"] = start + len(batch.sample_ids)
        state["processed_batch_count"] = int(state["processed_batch_count"]) + 1
        due = int(state["processed_batch_count"]) % interval == 0
        if due or int(state["next_index"]) == len(dataset):
            state["torch_rng_state"] = torch.get_rng_state()
            state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
            atomic_torch_save(progress_path, state)
            print(
                json.dumps(
                    {
                        "status": "checkpointed",
                        "split": args.split,
                        "next_index": state["next_index"],
                        "sample_count": len(dataset),
                    }
                ),
                flush=True,
            )

    validate_progress(state, identity, registered_ids)
    if int(state["next_index"]) != len(dataset):
        raise RuntimeError("expert-feature extraction stopped before split completion")
    after = {
        "query_model": parameter_versions(query_model),
        "visual_tokenizer": parameter_versions(visual),
        "rgb_adapter": parameter_versions(rgb_adapter),
    }
    if after != before:
        raise RuntimeError("a frozen expert-feature parameter changed")
    features = {name: torch.cat(state["features"][name]) for name in FEATURE_NAMES}
    targets = torch.cat(state["targets"])
    payload = {
        "format_version": 1,
        "identity": identity,
        "features": features,
        "targets": targets,
        "sample_ids": list(state["sample_ids"]),
    }
    atomic_torch_save(cache_path, payload)
    report = {
        "format_version": 1,
        "status": "W24_V7_BIGEARTHNET_EXPERT_FEATURES_COMPLETE",
        "formal_result": False,
        "evidence_level": "B-train" if args.split == "train" else "B-development",
        "identity": identity,
        "cache_path": str(cache_path),
        "cache_sha256": sha256_file(cache_path),
        "progress_path": str(progress_path),
        "progress_sha256": sha256_file(progress_path),
        "feature_shapes": {name: list(value.shape) for name, value in features.items()},
        "target_shape": list(targets.shape),
        "resume_count": int(state["resume_count"]),
        "processed_batch_count": int(state["processed_batch_count"]),
        "parent_neutral_embedding": neutral_audit,
        "query_model": query_audit,
        "visual_frontend": visual_audit,
        "label_or_option_text_used_for_features": False,
        "model_parameter_updates": 0,
        "formal_or_test_forwards": 0,
    }
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), flush=True)
    gc.collect()


if __name__ == "__main__":
    main()
