#!/usr/bin/env python3
"""Train one Stage 2B Revision 2 arm with optional spectral teacher replay."""

from __future__ import annotations

import argparse
import gc
import hashlib
import logging
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset
from train_stage2b_online_joint import (
    build_language_bridge,
    build_visual_tokenizer,
    dataset_groups,
    encoded_stage2_batches,
    load_metadata,
    optimizer_groups,
    qwen_provenance,
    require_sha256,
    set_seed,
    validate_args,
    visual_audit_state,
    visual_drift_report,
)

from agrimoe.data import (
    BalancedMultimodalGroupDataset,
    BigEarthNetMSIPatchDataset,
    ConceptVocabulary,
    GroupedMultimodalCollator,
    OnlineVisionLanguageCollator,
    Stage2BOnlineDataset,
    WHUHiPatchDataset,
)
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation import evaluate_stage2
from agrimoe.models.language.retention_bridge import (
    RetentionRegularizedOnlineBridge,
    semantic_token_ids,
)
from agrimoe.trainers.retention_vlm_trainer import RetentionVisionLanguageTrainer
from agrimoe.trainers.vision_language_trainer import VisionLanguageTrainerConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("joint", "frozen"), required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--metadata-cache", type=Path, required=True)
    parser.add_argument("--expected-metadata-sha256", required=True)
    parser.add_argument("--stage2a-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage2a-checkpoint-sha256", required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage1-checkpoint-sha256", required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bigearthnet-replay-manifest", type=Path, required=True)
    parser.add_argument("--longkou-replay-manifest", type=Path, required=True)
    parser.add_argument("--replay-samples-per-modality", type=int, default=510)
    parser.add_argument("--replay-group-batch-size", type=int, default=2)
    parser.add_argument("--retention-interval", type=int, default=8)
    parser.add_argument("--retention-weight", type=float, default=8.0)
    parser.add_argument("--train-per-dataset", type=int, default=12000)
    parser.add_argument("--development-per-dataset", type=int, default=1200)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replay-workers", type=int, default=2)
    parser.add_argument("--visual-learning-rate", type=float, default=2e-6)
    parser.add_argument("--alignment-learning-rate", type=float, default=2e-6)
    parser.add_argument("--bridge-learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--verify-image-sha256", action="store_true")
    return parser.parse_args()


def validate_revision2_args(args: argparse.Namespace) -> None:
    validate_args(args)
    if not args.candidate_id.strip():
        raise ValueError("Revision 2 candidate ID must be non-empty")
    if min(
        args.replay_samples_per_modality,
        args.replay_group_batch_size,
        args.retention_interval,
    ) <= 0:
        raise ValueError("Revision 2 replay budgets must be positive")
    if args.retention_weight < 0 or args.replay_workers < 0:
        raise ValueError("Revision 2 retention weight or workers are invalid")
    if args.arm == "joint" and args.retention_weight <= 0:
        raise ValueError("Revision 2 Joint requires a positive retention weight")
    if args.arm == "frozen" and args.retention_weight != 0:
        raise ValueError("Revision 2 Frozen must not execute replay backpropagation")


def _identity_sha256(values: list[str]) -> str:
    content = "\n".join(values).encode()
    return hashlib.sha256(content).hexdigest()


def build_replay_loader(
    args: argparse.Namespace,
) -> tuple[DataLoader | None, dict[str, Any]]:
    """Build balanced MSI/HSI Train-only replay and record exact sample identities."""

    manifests = {
        "bigearthnet_train": args.bigearthnet_replay_manifest,
        "longkou_train": args.longkou_replay_manifest,
    }
    manifest_audit = {
        name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
        for name, path in manifests.items()
    }
    if args.arm == "frozen":
        return None, {
            "enabled": False,
            "manifests": manifest_audit,
            "sealed_test_consumed": False,
        }

    msi_source = BigEarthNetMSIPatchDataset(
        args.bigearthnet_replay_manifest,
        "train",
        include_derived_rgb=False,
    )
    hsi_source = WHUHiPatchDataset(args.longkou_replay_manifest, "train")
    sample_count = args.replay_samples_per_modality
    if sample_count > min(len(msi_source), len(hsi_source)):
        raise ValueError("replay budget exceeds an available Train split")
    msi = Subset(msi_source, range(sample_count))
    hsi = Subset(hsi_source, range(sample_count))
    replay_dataset = BalancedMultimodalGroupDataset((msi, hsi))
    generator = torch.Generator().manual_seed(args.seed + 1_000_003)
    loader = DataLoader(
        replay_dataset,
        batch_size=args.replay_group_batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.replay_workers,
        pin_memory=True,
        persistent_workers=args.replay_workers > 0,
        collate_fn=GroupedMultimodalCollator(variable_bands="pad"),
    )
    msi_ids = [str(record["patch_id"]) for record in msi_source.records[:sample_count]]
    hsi_ids = [str(record["sample_id"]) for record in hsi_source.records[:sample_count]]
    audit = {
        "enabled": True,
        "manifests": manifest_audit,
        "samples_per_modality": sample_count,
        "group_batch_size": args.replay_group_batch_size,
        "effective_sample_batch_size": args.replay_group_batch_size * 2,
        "retention_interval": args.retention_interval,
        "retention_weight": args.retention_weight,
        "msi_sample_ids_sha256": _identity_sha256(msi_ids),
        "hsi_sample_ids_sha256": _identity_sha256(hsi_ids),
        "labels_used": False,
        "sealed_test_consumed": False,
    }
    return loader, audit


def main() -> None:
    args = parse_args()
    validate_revision2_args(args)
    set_seed(args.seed)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Stage 2B Revision 2 training requires CUDA")

    stage1_sha = require_sha256(
        args.stage1_checkpoint,
        args.expected_stage1_checkpoint_sha256,
        "Stage 1 transfer checkpoint",
    )
    train_records, development_records, metadata_audit = load_metadata(args)
    development_records = sorted(
        development_records,
        key=lambda record: (
            record["dataset"],
            int(record["task_id"]),
            record["sample_id"],
        ),
    )
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    collator = OnlineVisionLanguageCollator(vocabulary)
    train_dataset = Stage2BOnlineDataset(
        train_records,
        verify_image_sha256=args.verify_image_sha256,
    )
    development_dataset = Stage2BOnlineDataset(
        development_records,
        verify_image_sha256=args.verify_image_sha256,
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = {
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
        "collate_fn": collator,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    development_loader = DataLoader(
        development_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        **loader_options,
    )
    retention_loader, replay_audit = build_replay_loader(args)

    bridge, inherited_audit = build_language_bridge(args, vocabulary)
    original_allowed_count = len(bridge.alphanumeric_token_ids)
    bridge.alphanumeric_token_ids = semantic_token_ids(bridge.tokenizer)
    decoding_audit = {
        "policy": "decoded-alphanumeric-non-special-first-token-v2",
        "v1_allowed_token_count": original_allowed_count,
        "v2_allowed_token_count": len(bridge.alphanumeric_token_ids),
        "special_token_intersection_count": len(
            set(bridge.alphanumeric_token_ids).intersection(bridge.tokenizer.all_special_ids)
        ),
    }

    student = build_visual_tokenizer(args)
    teacher = None
    if args.arm == "joint":
        teacher = build_visual_tokenizer(args)
        teacher.freeze_visual_modules()
    model = RetentionRegularizedOnlineBridge(
        student,
        bridge,
        teacher,
        unfrozen_visual_blocks=2 if args.arm == "joint" else 0,
    ).to(device)
    reference_visual_state = visual_audit_state(model)
    parameter_groups, optimizer_audit = optimizer_groups(model, args)
    optimizer = torch.optim.AdamW(parameter_groups)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    run_config = {
        "stage": "Stage 2B Revision 2 spectral-retention joint fine-tuning",
        "candidate_id": args.candidate_id,
        "arm": args.arm,
        "seed": args.seed,
        "data": metadata_audit,
        "spectral_replay": replay_audit,
        "decoding": decoding_audit,
        "stage1_checkpoint": {
            "path": str(args.stage1_checkpoint.resolve()),
            "sha256": stage1_sha,
        },
        "inherited_stage2a": inherited_audit,
        "dofa_checkpoint": {
            "path": str(args.dofa_checkpoint.resolve()),
            "sha256": sha256_file(args.dofa_checkpoint),
        },
        "qwen_model": {
            "path": str(args.qwen_model.resolve()),
            "files": qwen_provenance(args.qwen_model),
        },
        "query_config": {
            "path": str(args.query_config.resolve()),
            "sha256": sha256_file(args.query_config),
        },
        "optimizer_groups": optimizer_audit,
        "effective_batch_size": args.batch_size * args.accumulation_steps,
        "sealed_test_consumed": False,
    }
    trainer = RetentionVisionLanguageTrainer(
        model,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir),
            epochs=args.epochs,
            accumulation_steps=args.accumulation_steps,
            max_grad_norm=1.0,
            amp=True,
            generation_samples=len(development_dataset),
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=False,
            evaluate_final=True,
        ),
        device,
        run_config=run_config,
        evaluation_groups=dataset_groups(development_records),
        retention_loader=retention_loader,
        retention_interval=args.retention_interval,
        retention_weight=args.retention_weight,
    )
    history = trainer.fit(train_loader, development_loader)

    stage2_metrics = evaluate_stage2(
        model.stage2_model,
        encoded_stage2_batches(model, development_loader, device),
        device,
    )
    atomic_write_json(args.output_dir / "stage2_evaluation.json", stage2_metrics)
    diagnostic_batch = next(iter(development_loader)).to(device)
    with torch.no_grad():
        encoded = model.encode_batch(diagnostic_batch)
        diagnostics = model.stage2_model(encoded.stage2)["diagnostics"]
    torch.save(
        {
            key: value.cpu() if isinstance(value, torch.Tensor) else value
            for key, value in diagnostics.items()
        },
        args.output_dir / "attention_validation.pt",
    )
    drift = visual_drift_report(model, reference_visual_state)
    atomic_write_json(args.output_dir / "visual_drift.json", drift)
    summary = {
        "format_version": 2,
        "candidate_id": args.candidate_id,
        "arm": args.arm,
        "seed": args.seed,
        "vlm": history[-1]["val"],
        "stage2": stage2_metrics,
        "visual_drift": drift,
        "spectral_replay": replay_audit,
        "decoding": decoding_audit,
        "checkpoint": {
            "path": str((args.output_dir / "checkpoint_trainable.pt").resolve()),
            "sha256": sha256_file(args.output_dir / "checkpoint_trainable.pt"),
        },
        "sealed_test_consumed": False,
    }
    atomic_write_json(args.output_dir / "stage2b_revision2_summary.json", summary)
    logging.info(
        "Stage 2B Revision 2 %s seed %d complete: %s",
        args.arm,
        args.seed,
        summary["vlm"],
    )
    del trainer, optimizer, model, teacher, student, bridge
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
