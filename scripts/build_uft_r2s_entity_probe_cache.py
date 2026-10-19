#!/usr/bin/env python3
"""Build a deduplicated frozen visual-statistics cache for W2 entity probes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, sha256_file
from scripts.train_uft_r2s_strong_baseline_seed import (
    StrongBaselineDataset,
    build_strong_baseline,
    load_potential_state,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--v4-protocol", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite entity-probe cache: {args.output}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W2 protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "ENTITY_PROBE_CACHE_BUILD":
        raise ValueError("protocol does not authorize W2 feature extraction")
    if args.seed != int(protocol["seed"]):
        raise ValueError("seed differs from the W2 protocol")
    if args.batch_size != int(protocol["feature_cache"]["batch_size"]):
        raise ValueError("feature-cache batch size differs from W2 protocol")
    locked = {
        "v4_protocol": args.v4_protocol,
        "v0_checkpoint": args.checkpoint,
        "source_cache": args.cache,
        "r6_run_config": args.r6_run_dir / "run_config.json",
        "r6_checkpoint": args.r6_run_dir / "checkpoint_trainable.pt",
        "u2_checkpoint": args.u2_checkpoint,
        "concept_vocabulary": args.concept_vocabulary,
        "query_config": args.query_config,
        "r5_model_config": args.r5_model_config,
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from W2 protocol")
    for relative, expected in protocol["inputs"]["qwen_model_files"].items():
        if sha256_file(args.qwen_model / relative) != expected:
            raise ValueError(f"Qwen file differs from W2 protocol: {relative}")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"implementation changed after W2 freeze: {relative}")
    return protocol, json.loads(args.v4_protocol.read_text())


def unique_indices(payload: dict[str, Any], partition: str) -> list[int]:
    """Select one row per image after checking that reused images have one label pair."""

    selected = {}
    labels = {}
    for index in payload["partitions"][partition]:
        record = payload["records"][index]
        pair_id = record["pair_id"]
        observed = (record["crop"], record["disease"])
        if pair_id in labels and labels[pair_id] != observed:
            raise ValueError(f"conflicting entity labels for reused image: {pair_id}")
        labels[pair_id] = observed
        selected.setdefault(pair_id, index)
    return list(selected.values())


def visual_statistics(
    projected_visual: torch.Tensor, visual_mask: torch.Tensor
) -> torch.Tensor:
    """Concatenate masked mean, standard deviation, and maximum token statistics."""

    mask = visual_mask[:, :, None]
    count = mask.sum(dim=1).clamp_min(1)
    mean = projected_visual.masked_fill(~mask, 0.0).sum(dim=1) / count
    centered = (projected_visual - mean[:, None, :]).masked_fill(~mask, 0.0)
    variance = centered.float().square().sum(dim=1) / count
    maximum = projected_visual.float().masked_fill(~mask, -torch.inf).amax(dim=1)
    return torch.cat((mean.float(), variance.sqrt(), maximum), dim=1)


def extract_partition(
    bridge: torch.nn.Module,
    payload: dict[str, Any],
    indices: list[int],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    batch_size: int,
    partition: str,
) -> dict[str, Any]:
    loader = DataLoader(
        StrongBaselineDataset(payload, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    crop_lookup = {term: index for index, term in enumerate(vocabulary.categories["crop"])}
    disease_lookup = {
        term: index for index, term in enumerate(vocabulary.categories["disease"])
    }
    features = []
    crop_targets = []
    disease_targets = []
    task_ids = []
    sample_ids = []
    pair_ids = []
    image_sha256 = []
    query_model = bridge.stage2_model.query_model
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            stage2 = batch.stage2.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                projected = query_model.visual_projector(
                    stage2.visual_tokens,
                    stage2.visual_mask,
                    stage2.modality_ids,
                    stage2.token_type_ids,
                )
            features.append(visual_statistics(projected, stage2.visual_mask).cpu())
            start = batch_index * batch_size
            for index in indices[start : start + len(projected)]:
                record = payload["records"][index]
                crop_targets.append(crop_lookup.get(record["crop"], -1))
                disease_targets.append(disease_lookup.get(record["disease"], -1))
                task_ids.append(int(record["task_id"]))
                sample_ids.append(record["sample_id"])
                pair_ids.append(record["pair_id"])
                image_sha256.append(record["image_sha256"])
            if (batch_index + 1) % 25 == 0:
                print(
                    f"feature partition={partition} batches={batch_index + 1}/{len(loader)}",
                    flush=True,
                )
    feature_tensor = torch.cat(features)
    return {
        "features": feature_tensor,
        "crop_targets": torch.tensor(crop_targets, dtype=torch.long),
        "disease_targets": torch.tensor(disease_targets, dtype=torch.long),
        "task_ids": torch.tensor(task_ids, dtype=torch.long),
        "sample_ids": tuple(sample_ids),
        "pair_ids": tuple(pair_ids),
        "image_sha256": tuple(image_sha256),
        "sample_order_sha256": hashlib.sha256("\n".join(sample_ids).encode()).hexdigest(),
        "count": len(sample_ids),
        "feature_dim": int(feature_tensor.shape[1]),
    }


def main() -> None:
    args = parse_args()
    protocol, v4_protocol = load_protocol(args)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    bridge, model_audit = build_strong_baseline(args, v4_protocol, device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_potential_state(bridge, checkpoint["model_state"])
    bridge.to(device).requires_grad_(False).eval()
    payload = load_private_mmap_cache(args.cache)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    partitions = {}
    for partition in ("train", "calibration"):
        indices = unique_indices(payload, partition)
        partitions[partition] = extract_partition(
            bridge,
            payload,
            indices,
            vocabulary,
            device,
            args.batch_size,
            partition,
        )
    audit = {
        "format_version": 1,
        "scope": "UFT-R2-S W2 frozen visual entity-probe cache",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "seed": args.seed,
        "model": model_audit,
        "checkpoint": {
            "path": str(args.checkpoint.resolve()),
            "sha256": sha256_file(args.checkpoint),
            "parameter_updates": 0,
        },
        "feature_definition": "projected_visual masked mean + std + max",
        "partitions": partitions,
        "policy": {
            "deduplicated_by_pair_id": True,
            "target_labels_used_as_model_input": False,
            "formal_test_or_holdout_forwards": 0,
        },
    }
    atomic_torch_save(args.output, audit)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "sha256": sha256_file(args.output),
                "train_count": partitions["train"]["count"],
                "calibration_count": partitions["calibration"]["count"],
                "feature_dim": partitions["train"]["feature_dim"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
