#!/usr/bin/env python3
"""Run preregistered UFT U0 and U1 for one independent R6-initialized Seed."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)
from scripts.evaluate_stage3_revision5_development import load_r5_overlay
from scripts.train_stage3_revision5_seed import build_bridge, load_config


REGISTERED_SEEDS = (20260891, 20260892, 20260893)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-sha256", required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-optimizer-steps", type=int, default=0)
    return parser.parse_args()


def cycle_select(samples: list[Any], count: int, generator: torch.Generator) -> list[Any]:
    selected = []
    while len(selected) < count:
        order = torch.randperm(len(samples), generator=generator).tolist()
        selected.extend(samples[index] for index in order)
    return selected[:count]


def epoch_samples(payload: dict[str, Any], seed: int, epoch: int) -> list[Any]:
    generator = torch.Generator().manual_seed(seed + epoch * 10_003)
    selected = []
    for dataset, quota in payload["epoch_quotas"].items():
        selected.extend(cycle_select(payload["groups"][dataset], int(quota), generator))
    order = torch.randperm(len(selected), generator=generator).tolist()
    return [selected[index] for index in order]


def order_sha(samples: list[Any]) -> str:
    digest = hashlib.sha256()
    for sample in samples:
        digest.update(f"{sample.stage2.sample_id}\n".encode())
    return digest.hexdigest()


def parent_args(args: argparse.Namespace, run: dict[str, Any]) -> SimpleNamespace:
    parent = run["run"]["parent_load"]
    return SimpleNamespace(
        seed=int(args.seed - 30),
        query_config=args.query_config,
        qwen_model=args.qwen_model,
        m2_parent_checkpoint=Path(parent["m2_parent"]["path"]),
        m2_parent_sha256=parent["m2_parent"]["sha256"],
        r4_parent_checkpoint=Path(parent["r4_parent"]["path"]),
        r4_parent_sha256=parent["r4_parent"]["sha256"],
    )


def build_model(args: argparse.Namespace, device: torch.device) -> tuple[torch.nn.Module, Any, dict[str, Any]]:
    run = json.loads((args.r6_run_dir / "run_config.json").read_text())
    source_seed = int(run["run"]["seed"])
    if source_seed != args.seed - 30:
        raise ValueError(f"UFT Seed {args.seed} must inherit R6 Seed {args.seed - 30}")
    stage2_info = run["run"]["parent_load"]["stage2"]
    stage2_state = load_revision3_checkpoint_state(
        Path(stage2_info["path"]), expected_sha256=stage2_info["sha256"]
    )
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    _, model_config = load_config(args.r5_model_config, vocabulary.size)
    bridge, load_audit = build_bridge(
        parent_args(args, run), vocabulary, model_config, stage2_state, device
    )
    r5_info = run["run"]["r5_parent"]
    r5_audit = load_r5_overlay(bridge, Path(r5_info["path"]), r5_info["sha256"])
    r6_path = args.r6_run_dir / "checkpoint_trainable.pt"
    r6_payload = torch.load(r6_path, map_location="cpu", weights_only=False)
    incompatible = bridge.load_state_dict(r6_payload["trainable_model"], strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected R6 tensors: {incompatible.unexpected_keys[:8]}")
    missing_r6 = set(r6_payload["trainable_model"]).difference(bridge.state_dict())
    if missing_r6:
        raise ValueError(f"R6 tensors absent from UFT model: {sorted(missing_r6)[:8]}")
    adapter = build_frozen_revision3_rgb_adapter(stage2_state, bottleneck_dim=128)
    collator = Revision3VisionLanguageCollator(vocabulary, adapter)
    return bridge, collator, {
        "source_r6_seed": source_seed,
        "source_r6_checkpoint": str(r6_path.resolve()),
        "source_r6_checkpoint_sha256": sha256_file(r6_path),
        "stage2_load": load_audit,
        "r5_load": r5_audit,
    }


def configure_phase(model: torch.nn.Module, phase: str) -> dict[str, int]:
    model.requires_grad_(False)
    for name, parameter in model.named_parameters():
        stage2 = name.startswith("stage2_model.") or name.startswith("visual_to_language.")
        lora = ".lora_" in name
        if stage2 or (phase == "U1" and lora):
            parameter.requires_grad_(True)
    counts = {
        "trainable_tensors": sum(parameter.requires_grad for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    }
    if counts["trainable_parameters"] == 0:
        raise RuntimeError(f"{phase} exposes no trainable parameters")
    return counts


def train_epoch(
    model: torch.nn.Module,
    collator: Any,
    samples: list[Any],
    device: torch.device,
    phase: str,
    max_optimizer_steps: int,
) -> dict[str, Any]:
    configuration = configure_phase(model, phase)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    learning_rate = 2e-5 if phase == "U0" else 1e-5
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.01)
    loader = DataLoader(samples, batch_size=2, shuffle=False, collate_fn=collator, num_workers=0)
    accumulation = 8
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    optimizer_steps = 0
    for batch_index, batch in enumerate(loader):
        batch = batch.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(batch)
            loss = output["loss"] / accumulation
        loss.backward()
        losses.append(float(output["loss"].detach().float().cpu()))
        if (batch_index + 1) % accumulation == 0:
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            if optimizer_steps % 100 == 0:
                print(f"{phase} optimizer_step={optimizer_steps} loss={np.mean(losses[-100 * accumulation:]):.6f}", flush=True)
            if max_optimizer_steps and optimizer_steps >= max_optimizer_steps:
                break
    return {
        "phase": phase,
        **configuration,
        "learning_rate": learning_rate,
        "micro_batch": 2,
        "accumulation_steps": accumulation,
        "effective_batch": 16,
        "optimizer_steps": optimizer_steps,
        "mean_loss": float(np.mean(losses)),
        "finite": bool(np.isfinite(losses).all()),
    }


def save_checkpoint(model: torch.nn.Module, output_dir: Path, name: str, metadata: dict[str, Any]) -> dict[str, Any]:
    path = output_dir / f"checkpoint_{name}.pt"
    state = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if any(token in key for token in ("stage2_model.", "visual_to_language.", ".lora_", ".specialists.3.adapter.", ".modality_"))
    }
    atomic_torch_save(path, {"format_version": 1, "phase": name, "trainable_model": state, "metadata": metadata})
    return {"path": str(path.resolve()), "sha256": sha256_file(path), "tensor_count": len(state)}


def main() -> None:
    args = parse_args()
    if args.seed not in REGISTERED_SEEDS:
        raise ValueError("UFT requires one of the three registered Seeds")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite UFT output: {args.output_dir}")
    if sha256_file(args.cache) != args.cache_sha256:
        raise ValueError("UFT cache SHA-256 mismatch")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("UFT protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("formal_training_authorized") is not True or args.seed not in protocol["seeds"]:
        raise ValueError("UFT protocol does not authorize this Seed")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True)
    device = torch.device("cuda")
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    model, collator, initialization = build_model(args, device)
    phase_reports = []
    epoch = 0
    for phase, phase_epochs in (("U0", 1), ("U1", 2)):
        for _ in range(phase_epochs):
            samples = epoch_samples(payload, args.seed, epoch)
            report = train_epoch(model, collator, samples, device, phase, args.max_optimizer_steps)
            report.update({"global_epoch": epoch, "data_order_sha256": order_sha(samples)})
            phase_reports.append(report)
            checkpoint = save_checkpoint(model, args.output_dir, f"{phase.lower()}_epoch_{epoch:02d}", report)
            report["checkpoint"] = checkpoint
            atomic_write_json(args.output_dir / "progress.json", {"seed": args.seed, "initialization": initialization, "epochs": phase_reports})
            epoch += 1
            if args.max_optimizer_steps:
                break
        if args.max_optimizer_steps:
            break
    summary = {
        "format_version": 1,
        "stage": "UFT cached U0/U1",
        "seed": args.seed,
        "cache_sha256": args.cache_sha256,
        "initialization": initialization,
        "epochs": phase_reports,
        "engineering_passed": all(report["finite"] and report["optimizer_steps"] > 0 for report in phase_reports),
        "test_forward_count": 0,
    }
    atomic_write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
