#!/usr/bin/env python3
"""Train and evaluate one preregistered UFT-R2-S C0-C3 factor candidate."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    Stage2Sample,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.query_former import visual_anchor_alignment_loss
from agrimoe.trainers.vision_language_trainer import answer_token_f1
from scripts.evaluate_uft_retained_rgb import normalize, rouge_l
from scripts.train_uft_cached_seed import build_model

CANDIDATES = {
    "C0": {"vision_boundaries": False, "qformer_repair": False},
    "C1": {"vision_boundaries": True, "qformer_repair": False},
    "C2": {"vision_boundaries": False, "qformer_repair": True},
    "C3": {"vision_boundaries": True, "qformer_repair": True},
}
CONDITIONS = ("matched", "same_task_shuffled", "blank", "question_only")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=tuple(CANDIDATES), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-sha256", required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--max-optimizer-steps", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if args.batch_size <= 0 or args.accumulation_steps <= 0:
        raise ValueError("R2-S batch and accumulation must be positive")
    if args.checkpoint_interval <= 0 or args.max_optimizer_steps < 0:
        raise ValueError("R2-S checkpoint interval and step budget are invalid")
    if sha256_file(args.cache) != args.cache_sha256:
        raise ValueError("R2-S shared cache SHA-256 mismatch")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("R2-S factor protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if args.smoke:
        if protocol.get("status") != "SMOKE_ONLY_NO_SELECTION":
            raise ValueError("protocol does not authorize an R2-S smoke run")
        if not args.max_optimizer_steps or "smoke" not in str(args.output_dir):
            raise ValueError("R2-S smoke requires a bounded step count and smoke output")
    else:
        if protocol.get("status") != "CALIBRATION_CANDIDATE_SELECTION_ONLY":
            raise ValueError("protocol does not authorize factor candidate selection")
    registered = protocol["candidates"][args.candidate]
    if registered != CANDIDATES[args.candidate]:
        raise ValueError("R2-S candidate implementation differs from its protocol")
    if args.seed != protocol["seed"]:
        raise ValueError("R2-S Seed differs from the frozen factor-screen Seed")
    if args.cache_sha256 != protocol["inputs"]["shared_cache"]["sha256"]:
        raise ValueError("R2-S cache does not match the protocol")
    locked_inputs = {
        "u2_checkpoint": args.u2_checkpoint,
        "r6_run_config": args.r6_run_dir / "run_config.json",
        "concept_vocabulary": args.concept_vocabulary,
        "query_config": args.query_config,
        "r5_model_config": args.r5_model_config,
    }
    for name, path in locked_inputs.items():
        observed = sha256_file(path)
        expected = protocol["inputs"][name]["sha256"]
        if observed != expected:
            raise ValueError(f"R2-S {name} SHA-256 mismatch: {observed} != {expected}")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        observed = sha256_file(code_root / relative)
        if observed != expected:
            raise ValueError(f"R2-S implementation changed after protocol freeze: {relative}")
    return protocol


def semantics_from_record(record: dict[str, Any]) -> AgriculturalSemantics:
    crop = record["crop"]
    disease = record["disease"]
    return AgriculturalSemantics(
        task_id=int(record["task_id"]),
        task_description=record["task"].replace("_", " "),
        crop=None if crop in {"", "unknown", "nan"} else (crop,),
        disease=None if disease in {"", "unknown", "nan"} else (disease,),
    )


class R2SCacheDataset(Dataset[VisionLanguageSample]):
    """Expose immutable mmap slices as ordinary Stage 2 samples."""

    def __init__(
        self,
        payload: dict[str, Any],
        indices: list[int],
        *,
        visual_donors: dict[int, int] | None = None,
        condition: str = "matched",
    ) -> None:
        if condition not in CONDITIONS:
            raise ValueError(f"unknown R2-S intervention: {condition}")
        self.payload = payload
        self.indices = indices
        self.visual_donors = visual_donors or {}
        self.condition = condition

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> VisionLanguageSample:
        index = self.indices[position]
        donor = self.visual_donors.get(index, index)
        record = self.payload["records"][index]
        if self.condition == "blank":
            blank = self.payload["blank_visual"]
            visual_tokens = blank["visual_tokens"]
            modality_ids = blank["modality_ids"]
            token_type_ids = blank["token_type_ids"]
            wavelengths = blank["token_wavelengths"]
        else:
            valid = self.payload["visual_mask"][donor]
            visual_tokens = self.payload["visual_tokens"][donor][valid]
            if self.condition == "question_only":
                visual_tokens = torch.zeros_like(visual_tokens)
            modality_ids = self.payload["modality_ids"][donor][valid]
            token_type_ids = self.payload["token_type_ids"][donor][valid]
            wavelengths = self.payload["token_wavelengths"][donor][valid]
        sample = Stage2Sample(
            sample_id=f"{self.condition}:{record['sample_id']}",
            visual_tokens=visual_tokens,
            modality_ids=modality_ids,
            semantics=semantics_from_record(record),
            text_embedding=self.payload["text_embeddings"][index],
            pair_id=record["pair_id"],
            token_type_ids=token_type_ids,
            token_wavelengths=wavelengths,
        )
        return VisionLanguageSample(sample, record["question"], record["answer"])


def balanced_indices(
    payload: dict[str, Any], partition: str, per_dataset_task: int
) -> list[int]:
    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index in payload["partitions"][partition]:
        record = payload["records"][index]
        grouped[(record["dataset"], record["task"])].append(index)
    selected = []
    for key in sorted(grouped):
        ordered = sorted(grouped[key], key=lambda index: payload["records"][index]["sample_id"])
        if len(ordered) < per_dataset_task:
            raise ValueError(f"R2-S cache lacks {key} samples")
        selected.extend(ordered[:per_dataset_task])
    return selected


def calibration_indices(payload: dict[str, Any], per_task: int) -> list[int]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index in payload["partitions"]["calibration"]:
        grouped[payload["records"][index]["task"]].append(index)
    selected = []
    for task in sorted(grouped):
        ordered = sorted(grouped[task], key=lambda index: payload["records"][index]["sample_id"])
        if len(ordered) < per_task:
            raise ValueError(f"R2-S Calibration lacks {task} samples")
        selected.extend(ordered[:per_task])
    return selected


def same_task_donors(payload: dict[str, Any], indices: list[int]) -> dict[int, int]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        grouped[payload["records"][index]["task"]].append(index)
    donors = {}
    for task, task_indices in grouped.items():
        ordered = sorted(task_indices, key=lambda index: payload["records"][index]["sample_id"])
        if len(ordered) < 2:
            raise ValueError(f"same-task shuffle requires at least two {task} records")
        for position, index in enumerate(ordered):
            donor = ordered[(position + 1) % len(ordered)]
            if (
                payload["records"][index]["image_sha256"]
                == payload["records"][donor]["image_sha256"]
            ):
                raise ValueError("same-task shuffle retained matched image content")
            donors[index] = donor
    return donors


def load_u2_bridge(bridge: torch.nn.Module, checkpoint: Path) -> dict[str, Any]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {
        name.removeprefix("bridge."): value
        for name, value in payload["trainable_model"].items()
        if name.startswith("bridge.")
    }
    target = bridge.state_dict()
    invalid = [
        name
        for name, value in state.items()
        if name not in target or target[name].shape != value.shape
    ]
    if invalid:
        raise ValueError(f"U2 bridge state mismatch: {invalid[:4]}")
    incompatible = bridge.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected U2 bridge tensors: {incompatible.unexpected_keys[:4]}")
    return {
        "path": str(checkpoint.resolve()),
        "sha256": sha256_file(checkpoint),
        "loaded_tensor_count": len(state),
    }


def build_candidate(
    args: argparse.Namespace, protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    bridge, _, initialization = build_model(args, device)
    u2 = load_u2_bridge(bridge, args.u2_checkpoint)
    candidate = CANDIDATES[args.candidate]
    if candidate["qformer_repair"]:
        bridge.stage2_model.query_model.enable_r2s_repair(
            question_queries=int(protocol["qformer_repair"]["dedicated_question_queries"]),
            visual_anchor=True,
        )
        bridge.to(device)
    bridge.use_vision_boundaries = candidate["vision_boundaries"]
    bridge.requires_grad_(False)
    groups: dict[str, list[torch.nn.Parameter]] = {"bridge": [], "lora": []}
    for name, parameter in bridge.named_parameters():
        if name.startswith("stage2_model.") or name.startswith("visual_to_language."):
            parameter.requires_grad_(True)
            groups["bridge"].append(parameter)
        elif ".lora_" in name:
            parameter.requires_grad_(True)
            groups["lora"].append(parameter)
    if any(not parameters for parameters in groups.values()):
        raise RuntimeError("R2-S candidate exposes an empty optimizer group")
    controller = bridge.moe_controller
    # R5 inherits an older lock helper that assumes a Router projection attribute absent from
    # the accepted R4 Router. Full requires_grad freezing plus zero noise is sufficient here;
    # this runner never calls a progress scheduler that could reopen Router parameters.
    controller.router_locked = True
    for layer in controller.layers:
        layer.requires_grad_(False)
        layer.router.active_noise = 0.0
    return bridge, {
        "initialization": initialization,
        "u2": u2,
        "candidate": candidate,
        "trainable_parameters": {
            name: sum(parameter.numel() for parameter in parameters)
            for name, parameters in groups.items()
        },
        "optimizer_groups": groups,
    }


@contextlib.contextmanager
def shared_dense_only(bridge: torch.nn.Module) -> Iterator[None]:
    """Bypass every sparse residual expert while retaining the pretrained shared FFN."""

    controller = bridge.moe_controller
    specialist_count = controller.layers[0].config.num_specialists
    with controller.zero_specialist_routes(set(range(specialist_count))):
        yield


def save_resume(
    path: Path,
    bridge: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    optimizer_step: int,
    batch_index: int,
    losses: list[float],
) -> None:
    atomic_torch_save(
        path,
        {
            "format_version": 1,
            "trainable_model": {
                name: parameter.detach().cpu()
                for name, parameter in bridge.named_parameters()
                if parameter.requires_grad
            },
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "optimizer_step": optimizer_step,
            "next_batch_index": batch_index + 1,
            "losses": losses,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all(),
        },
    )


def train_candidate(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    payload: dict[str, Any],
    bridge: torch.nn.Module,
    model_audit: dict[str, Any],
    vocabulary: ConceptVocabulary,
    device: torch.device,
) -> dict[str, Any]:
    per_group = int(protocol["training"]["samples_per_dataset_task"])
    if args.smoke:
        per_group = min(per_group, 1)
    indices = balanced_indices(payload, "train", per_group)
    generator = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(indices), generator=generator).tolist()
    indices = [indices[position] for position in order]
    dataset = R2SCacheDataset(payload, indices)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    groups = model_audit.pop("optimizer_groups")
    optimizer = torch.optim.AdamW(
        [
            {
                "params": groups["bridge"],
                "lr": float(protocol["training"]["bridge_learning_rate"]),
                "name": "bridge",
            },
            {
                "params": groups["lora"],
                "lr": float(protocol["training"]["lora_learning_rate"]),
                "name": "lora",
            },
        ],
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    total_steps = args.max_optimizer_steps or math.ceil(len(loader) / args.accumulation_steps)
    warmup = max(1, math.ceil(total_steps * float(protocol["training"]["warmup_ratio"])))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup
        if step < warmup
        else 0.5
        * (
            1
            + math.cos(
                math.pi * min((step - warmup) / max(total_steps - warmup, 1), 1)
            )
        ),
    )
    start_batch = 0
    optimizer_step = 0
    losses: list[float] = []
    if args.resume is not None:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        incompatible = bridge.load_state_dict(state["trainable_model"], strict=False)
        if incompatible.unexpected_keys:
            raise ValueError("R2-S resume contains unexpected trainable tensors")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        optimizer_step = int(state["optimizer_step"])
        start_batch = int(state["next_batch_index"])
        losses = list(state["losses"])
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    bridge.train()
    optimizer.zero_grad(set_to_none=True)
    alignment_weight = (
        float(protocol["qformer_repair"]["alignment_loss_weight"])
        if CANDIDATES[args.candidate]["qformer_repair"]
        else 0.0
    )
    latest = args.output_dir / "checkpoint_resume_latest.pt"
    for batch_index, batch in enumerate(loader):
        if batch_index < start_batch:
            continue
        batch = batch.to(device)
        with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
            output = bridge(batch)
            loss = output["language_loss"] + bridge.auxiliary_weight * output["stage2_loss"]
            visual_anchor = output["stage2_output"]["predictions"]["visual_anchor"]
            if alignment_weight:
                if visual_anchor is None:
                    raise RuntimeError("R2-S repair did not expose its visual anchor")
                alignment = visual_anchor_alignment_loss(
                    output["stage2_output"]["predictions"]["pooled_query"],
                    visual_anchor,
                    batch.stage2.pair_ids,
                )
                loss = loss + alignment_weight * alignment
            (loss / args.accumulation_steps).backward()
        losses.append(float(loss.detach().float().cpu()))
        end_accumulation = (batch_index + 1) % args.accumulation_steps == 0
        end_loader = batch_index + 1 == len(loader)
        if end_accumulation or end_loader:
            parameters = [parameter for parameter in bridge.parameters() if parameter.requires_grad]
            torch.nn.utils.clip_grad_norm_(parameters, float(protocol["training"]["max_grad_norm"]))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            optimizer_step += 1
            if optimizer_step % args.checkpoint_interval == 0:
                save_resume(
                    latest,
                    bridge,
                    optimizer,
                    scheduler,
                    optimizer_step,
                    batch_index,
                    losses,
                )
                print(
                    f"{args.candidate} optimizer_step={optimizer_step}/{total_steps} "
                    f"loss={np.mean(losses[-100:]):.6f}",
                    flush=True,
                )
            if args.max_optimizer_steps and optimizer_step >= args.max_optimizer_steps:
                break
    return {
        "samples": len(indices),
        "sample_order_sha256": hashlib.sha256(
            "\n".join(payload["records"][index]["sample_id"] for index in indices).encode()
        ).hexdigest(),
        "optimizer_steps": optimizer_step,
        "mean_loss": float(np.mean(losses)),
        "finite": bool(np.isfinite(losses).all()),
        "alignment_loss_weight": alignment_weight,
    }


def condition_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    return {
        "exact_match": float(
            np.mean(
                [
                    normalize(prediction) == normalize(reference)
                    for prediction, reference in zip(predictions, references)
                ]
            )
        ),
        "token_f1": float(
            np.mean(
                [
                    answer_token_f1(prediction, reference)
                    for prediction, reference in zip(predictions, references)
                ]
            )
        ),
        "rouge_l": float(
            np.mean(
                [
                    rouge_l(prediction, reference)
                    for prediction, reference in zip(predictions, references)
                ]
            )
        ),
    }


@torch.no_grad()
def evaluate_candidate(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    payload: dict[str, Any],
    bridge: torch.nn.Module,
    vocabulary: ConceptVocabulary,
    device: torch.device,
) -> dict[str, Any]:
    per_task = int(protocol["evaluation"]["samples_per_task"])
    if args.smoke:
        per_task = min(per_task, 2)
    indices = calibration_indices(payload, per_task)
    donors = same_task_donors(payload, indices)
    results = {}
    matched_predictions = None
    bridge.eval()
    for condition in CONDITIONS:
        dataset = R2SCacheDataset(
            payload,
            indices,
            visual_donors=donors if condition == "same_task_shuffled" else None,
            condition=condition,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=VisionLanguageCollator(vocabulary),
        )
        losses, predictions, references, tasks = [], [], [], []
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device)
            with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
                output = bridge(batch)
            with shared_dense_only(bridge):
                generated = bridge.generate(
                    batch,
                    max_new_tokens=int(protocol["evaluation"]["max_new_tokens"]),
                )
            losses.extend(output["per_sample_language_loss"].float().cpu().tolist())
            predictions.extend(generated)
            references.extend(batch.answers)
            tasks.extend(int(value) for value in batch.stage2.task_ids.cpu())
            if (batch_index + 1) % 10 == 0:
                print(
                    f"{args.candidate} condition={condition} "
                    f"batches={batch_index + 1}/{len(loader)}",
                    flush=True,
                )
        per_task_results = {}
        for task_id in sorted(set(tasks)):
            selected = [index for index, value in enumerate(tasks) if value == task_id]
            per_task_results[str(task_id)] = {
                "count": len(selected),
                "mean_language_loss": float(np.mean([losses[index] for index in selected])),
                **condition_metrics(
                    [predictions[index] for index in selected],
                    [references[index] for index in selected],
                ),
            }
        results[condition] = {
            "sample_count": len(predictions),
            "mean_language_loss": float(np.mean(losses)),
            **condition_metrics(predictions, references),
            "per_task": per_task_results,
            "predictions": [
                {
                    "sample_id": payload["records"][index]["sample_id"],
                    "prediction": prediction,
                    "reference": reference,
                    "per_sample_language_loss": loss,
                }
                for index, prediction, reference, loss in zip(
                    indices, predictions, references, losses
                )
            ],
        }
        if condition == "matched":
            matched_predictions = predictions
        else:
            results[condition]["prediction_change_rate_vs_matched"] = float(
                np.mean(
                    [
                        normalize(prediction) != normalize(matched)
                        for prediction, matched in zip(
                            predictions, matched_predictions or []
                        )
                    ]
                )
            )
    matched = results["matched"]
    for condition in CONDITIONS[1:]:
        results[condition]["delta_vs_matched"] = {
            "language_loss_increase": results[condition]["mean_language_loss"]
            - matched["mean_language_loss"],
            "token_f1_drop": matched["token_f1"] - results[condition]["token_f1"],
            "rouge_l_drop": matched["rouge_l"] - results[condition]["rouge_l"],
        }
    return {
        "records": len(indices),
        "task_counts": dict(Counter(payload["records"][index]["task"] for index in indices)),
        "conditions": results,
    }


def save_candidate_checkpoint(
    bridge: torch.nn.Module, path: Path, args: argparse.Namespace
) -> dict[str, Any]:
    state = {
        name: parameter.detach().cpu()
        for name, parameter in bridge.named_parameters()
        if parameter.requires_grad
    }
    atomic_torch_save(
        path,
        {
            "format_version": 1,
            "candidate": args.candidate,
            "seed": args.seed,
            "trainable_model": state,
        },
    )
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "tensor_count": len(state),
    }


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and args.resume is None:
        raise FileExistsError(f"refusing to overwrite R2-S candidate: {args.output_dir}")
    protocol = load_protocol(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)
    payload = load_private_mmap_cache(args.cache)
    if payload.get("protocol_sha256") != protocol["inputs"]["cache_build_protocol_sha256"]:
        raise ValueError("R2-S shared cache provenance differs from the factor protocol")
    device = torch.device("cuda")
    bridge, model_audit = build_candidate(args, protocol, device)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    training = train_candidate(
        args, protocol, payload, bridge, model_audit, vocabulary, device
    )
    checkpoint = save_candidate_checkpoint(
        bridge, args.output_dir / "checkpoint_candidate.pt", args
    )
    evaluation = evaluate_candidate(
        args, protocol, payload, bridge, vocabulary, device
    )
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S C0-C3 factor candidate",
        "status": "SMOKE_ONLY" if args.smoke else "CALIBRATION_CANDIDATE",
        "candidate": args.candidate,
        "seed": args.seed,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "cache": str(args.cache.resolve()),
        "cache_sha256": args.cache_sha256,
        "model": model_audit,
        "training": training,
        "checkpoint": checkpoint,
        "evaluation": evaluation,
        "policy": {
            "formal_test_or_holdout_forwards": 0,
            "calibration_used_for_training": False,
            "moe_sparse_residuals_bypassed": True,
            "dofa_parameter_updates": 0,
        },
    }
    atomic_write_json(args.output_dir / "result.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
