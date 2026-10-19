#!/usr/bin/env python3
"""Train and causally probe Stage 3 specialists with real BigEarthNet MSI tasks."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import random
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import (
    AgriculturalSemantics,
    BigEarthNetMSIPatchDataset,
    BigEarthNetTextDataset,
    ConceptVocabulary,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.evaluation import expert_load_statistics
from agrimoe.models.language import QwenVisionLanguageBridge
from agrimoe.models.moe import SemanticMoEConfig
from agrimoe.models.query_former import Stage2QueryModel, Stage2TrainingModel
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig
from agrimoe.trainers.vision_language_trainer import answer_token_f1

try:
    from scripts.train_stage2_vlm_acceptance import (
        UNIFIED_TASKS,
        build_visual_tokenizer,
        encode_qwen_questions,
        encode_samples,
        load_query_config,
    )
except ModuleNotFoundError:
    from train_stage2_vlm_acceptance import (
        UNIFIED_TASKS,
        build_visual_tokenizer,
        encode_qwen_questions,
        encode_samples,
        load_query_config,
    )

REMOTE_TASKS = (
    "land_cover_description",
    "land_cover_presence",
    "spatial_relation",
    "geographic_context",
)
EXTENDED_TASKS = (*UNIFIED_TASKS, *REMOTE_TASKS)
TASK_TO_ID = {name: index for index, name in enumerate(EXTENDED_TASKS)}


@dataclass(frozen=True)
class RemoteSourceSample:
    """Adapt one BigEarthNet.txt row to the accepted Stage 2 cache encoder."""

    sample_id: str
    image: Any
    semantics: AgriculturalSemantics
    question: str
    answer: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--label-index", type=Path, required=True)
    parser.add_argument("--text-parquet", type=Path, required=True)
    parser.add_argument("--rgb-cache", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage3-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--remote-train", type=int, default=48)
    parser.add_argument("--remote-val", type=int, default=24)
    parser.add_argument("--control-train", type=int, default=48)
    parser.add_argument("--control-val", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--generation-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--paired-counterfactual", action="store_true")
    parser.add_argument("--modality-mi-weight", type=float, default=0.0)
    parser.add_argument("--router-warmup-fraction", type=float, default=0.05)
    parser.add_argument("--router-noise-end-fraction", type=float, default=0.85)
    parser.add_argument("--router-freeze-fraction", type=float, default=1.0)
    return parser.parse_args()


def remote_task(annotation_type: str, category: str | None) -> str:
    if annotation_type == "captioning":
        return "land_cover_description"
    if category == "presence" or annotation_type == "binary":
        return "land_cover_presence"
    if category in {"adjacency", "point", "reference", "relative pos"}:
        return "spatial_relation"
    return "geographic_context"


def select_remote_sources(
    image_manifest: Path,
    label_index: Path,
    text_parquet: Path,
    local_split: str,
    count: int,
    *,
    include_derived_rgb: bool = False,
) -> list[RemoteSourceSample]:
    images = BigEarthNetMSIPatchDataset(
        image_manifest,
        local_split,
        include_derived_rgb=include_derived_rgb,
        label_index_path=label_index,
    )
    text_split = "validation" if local_split == "val" else local_split
    annotations = BigEarthNetTextDataset(
        images,
        text_parquet,
        splits=(text_split,),
        annotation_types=("binary", "mcq", "captioning"),
    )
    buckets: dict[str, list[int]] = {task: [] for task in REMOTE_TASKS}
    for index, (row, _) in enumerate(annotations.records):
        category = None if row["category"] in {None, "None"} else str(row["category"])
        buckets[remote_task(str(row["type"]), category)].append(index)
    selected = []
    used_patches = set()
    cursors = {task: 0 for task in REMOTE_TASKS}
    while len(selected) < count:
        added = False
        for task in REMOTE_TASKS:
            bucket = buckets[task]
            while cursors[task] < len(bucket):
                annotation = annotations[bucket[cursors[task]]]
                cursors[task] += 1
                if annotation.image.sample_id in used_patches:
                    continue
                selected.append(
                    RemoteSourceSample(
                        sample_id=f"bentxt-{annotation.annotation_id}",
                        image=annotation.image,
                        semantics=AgriculturalSemantics(
                            task_id=TASK_TO_ID[task],
                            task_description=task.replace("_", " "),
                            # The accepted unified vocabulary has no reviewed spectral terms.
                            # Mark the field observed but empty instead of injecting pseudo-labels;
                            # physical wavelengths remain attached to the explicit band tokens.
                            spectral=(),
                        ),
                        question=annotation.instruction,
                        answer=annotation.response,
                    )
                )
                used_patches.add(annotation.image.sample_id)
                added = True
                break
            if len(selected) == count:
                break
        if not added:
            break
    if len(selected) != count:
        raise ValueError(f"requested {count} remote samples but selected {len(selected)}")
    return selected


def paired_modality_views(
    sources: list[RemoteSourceSample],
) -> tuple[list[RemoteSourceSample], list[RemoteSourceSample]]:
    """Split paired Sentinel-2 samples into task-identical RGB and MSI views."""

    rgb_sources = []
    msi_sources = []
    for source in sources:
        image = source.image
        if image.rgb is None or image.msi is None or "msi" not in image.wavelengths:
            raise ValueError("paired counterfactual source must contain RGB, MSI and wavelengths")
        pair_id = image.pair_id or f"counterfactual:{image.sample_id}"
        rgb_image = replace(
            image,
            sample_id=f"{image.sample_id}:rgb",
            msi=None,
            wavelengths={},
            pair_id=pair_id,
        )
        msi_image = replace(
            image,
            sample_id=f"{image.sample_id}:msi",
            rgb=None,
            wavelengths={"msi": image.wavelengths["msi"]},
            pair_id=pair_id,
        )
        rgb_sources.append(
            replace(source, sample_id=f"{source.sample_id}:rgb", image=rgb_image)
        )
        msi_sources.append(
            replace(source, sample_id=f"{source.sample_id}:msi", image=msi_image)
        )
    return rgb_sources, msi_sources


class PairedBatchSampler:
    """Shuffle group order while keeping rehearsal/RGB/MSI samples in one batch."""

    def __init__(self, pair_count: int, seed: int, group_size: int = 2) -> None:
        if pair_count <= 0:
            raise ValueError("pair_count must be positive")
        if group_size < 2:
            raise ValueError("group_size must be at least two")
        self.pair_count = pair_count
        self.group_size = group_size
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        for pair_index in torch.randperm(
            self.pair_count, generator=self.generator
        ).tolist():
            start = self.group_size * pair_index
            yield list(range(start, start + self.group_size))

    def __len__(self) -> int:
        return self.pair_count


def build_remote_cache(
    args: argparse.Namespace, device: torch.device
) -> tuple[list[VisionLanguageSample], list[VisionLanguageSample]]:
    cache_path = args.output_dir / "bigearthnet_vlm_cache.pt"
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        return payload["train"], payload["val"]
    train_sources = select_remote_sources(
        args.image_manifest,
        args.label_index,
        args.text_parquet,
        "train",
        args.remote_train,
    )
    val_sources = select_remote_sources(
        args.image_manifest,
        args.label_index,
        args.text_parquet,
        "val",
        args.remote_val,
    )
    sources = train_sources + val_sources
    embeddings = encode_qwen_questions(
        [sample.question for sample in sources], args.qwen_model, device
    )
    visual_tokenizer = build_visual_tokenizer(args, device)
    train = encode_samples(
        train_sources,
        visual_tokenizer,
        embeddings[: len(train_sources)],
        device,
    )
    val = encode_samples(
        val_sources,
        visual_tokenizer,
        embeddings[len(train_sources) :],
        device,
    )
    del visual_tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train": train, "val": val}, cache_path)
    return train, val


def build_paired_remote_cache(
    args: argparse.Namespace, device: torch.device
) -> tuple[
    list[VisionLanguageSample],
    list[VisionLanguageSample],
    list[VisionLanguageSample],
    list[VisionLanguageSample],
]:
    cache_path = args.output_dir / "bigearthnet_paired_vlm_cache.pt"
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        return (
            payload["train_rgb"],
            payload["train_msi"],
            payload["val_rgb"],
            payload["val_msi"],
        )
    train_sources = select_remote_sources(
        args.image_manifest,
        args.label_index,
        args.text_parquet,
        "train",
        args.remote_train,
        include_derived_rgb=True,
    )
    val_sources = select_remote_sources(
        args.image_manifest,
        args.label_index,
        args.text_parquet,
        "val",
        args.remote_val,
        include_derived_rgb=True,
    )
    train_rgb_sources, train_msi_sources = paired_modality_views(train_sources)
    val_rgb_sources, val_msi_sources = paired_modality_views(val_sources)
    sources = train_rgb_sources + train_msi_sources + val_rgb_sources + val_msi_sources
    embeddings = encode_qwen_questions(
        [sample.question for sample in sources], args.qwen_model, device
    )
    visual_tokenizer = build_visual_tokenizer(args, device)
    encoded = encode_samples(sources, visual_tokenizer, embeddings, device)
    boundaries = np.cumsum(
        [len(train_rgb_sources), len(train_msi_sources), len(val_rgb_sources)]
    )
    train_rgb, train_msi, val_rgb, val_msi = np.split(
        np.asarray(encoded, dtype=object), boundaries
    )
    payload = {
        "train_rgb": train_rgb.tolist(),
        "train_msi": train_msi.tolist(),
        "val_rgb": val_rgb.tolist(),
        "val_msi": val_msi.tolist(),
    }
    del visual_tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return tuple(payload[key] for key in ("train_rgb", "train_msi", "val_rgb", "val_msi"))


def load_resized_trainable_state(module: torch.nn.Module, path: Path) -> dict[str, int]:
    """Load old task tensors by prefix while retaining initialized rows for new tasks."""

    payload = torch.load(path, map_location="cpu", weights_only=False)
    source = payload["trainable_model"]
    target = module.state_dict()
    compatible = {}
    exact = 0
    expanded = 0
    obsolete_specialist_dense = 0
    skipped = 0
    for key, value in source.items():
        if key not in target:
            if ".specialists." in key and ".dense_ffn." in key:
                obsolete_specialist_dense += 1
            else:
                skipped += 1
            continue
        destination = target[key]
        if value.shape == destination.shape:
            compatible[key] = value
            exact += 1
        elif (
            value.ndim >= 1
            and value.ndim == destination.ndim
            and value.shape[1:] == destination.shape[1:]
            and value.shape[0] < destination.shape[0]
        ):
            resized = destination.clone()
            resized[: value.shape[0]] = value.to(resized.dtype)
            compatible[key] = resized
            expanded += 1
        else:
            skipped += 1
    incompatible = module.load_state_dict(compatible, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected resized checkpoint keys: {incompatible.unexpected_keys[:4]}")
    return {
        "exact_tensors": exact,
        "expanded_task_tensors": expanded,
        "obsolete_specialist_dense_tensors": obsolete_specialist_dense,
        "other_skipped_tensors": skipped,
    }


def build_bridge(
    args: argparse.Namespace,
    vocabulary: ConceptVocabulary,
    device: torch.device,
    tasks: tuple[str, ...] = EXTENDED_TASKS,
) -> tuple[QwenVisionLanguageBridge, dict[str, dict[str, int]]]:
    _, query_config = load_query_config(args.query_config)
    query_model = Stage2QueryModel(
        visual_dim=256,
        hidden_dim=128,
        output_dim=256,
        num_tasks=len(tasks),
        concept_vocabulary_size=vocabulary.size,
        text_embedding_dim=2048,
        query_config=query_config,
        num_layers=2,
        num_heads=4,
    )
    bridge = QwenVisionLanguageBridge.from_pretrained(
        Stage2TrainingModel(query_model),
        args.qwen_model,
        query_output_dim=256,
        use_lora=True,
        lora_rank=8,
    )
    stage2_load = load_resized_trainable_state(bridge, args.stage2_checkpoint)
    bridge.enable_semantic_moe(
        SemanticMoEConfig(
            hidden_size=2048,
            num_tasks=len(tasks),
            num_concepts=vocabulary.size,
            num_modalities=3,
            condition_dim=128,
            num_specialists=4,
            top_k=2,
            capacity_factor=1.25,
            router_noise=0.01,
            initialization_noise=1e-4,
            balance_weight=0.01,
            z_loss_weight=0.001,
            modality_mi_weight=args.modality_mi_weight,
            train_specialists=False,
            specialist_adapter_rank=16,
            use_task_condition=True,
            use_concept_condition=True,
            use_modality_condition=True,
            use_token_condition=not getattr(args, "condition_only_router", False),
            visual_feature_dim=(
                128 if getattr(args, "visual_condition_router", False) else None
            ),
            router_warmup_fraction=args.router_warmup_fraction,
            router_noise_end_fraction=args.router_noise_end_fraction,
            router_freeze_fraction=args.router_freeze_fraction,
        ),
        layer_fraction=1 / 3,
    )
    stage3_load = load_resized_trainable_state(bridge, args.stage3_checkpoint)
    bridge.SYSTEM_PROMPT = (
        "You are an agricultural and Earth-observation expert. Answer concisely from the "
        "provided visual and spectral evidence."
    )
    return bridge.to(device), {"stage2": stage2_load, "stage3": stage3_load}


def interleave(first: list[Any], second: list[Any]) -> list[Any]:
    output = []
    for index in range(max(len(first), len(second))):
        if index < len(first):
            output.append(first[index])
        if index < len(second):
            output.append(second[index])
    return output


@torch.no_grad()
def evaluate_domain(
    bridge: QwenVisionLanguageBridge,
    samples: list[VisionLanguageSample],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    batch_size: int,
    generation_samples: int,
    intervention: Callable[[], AbstractContextManager[None]],
    seed: int,
) -> dict[str, Any]:
    loader = DataLoader(
        samples,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    bridge.eval()
    loss_sum = 0.0
    batch_count = 0
    predictions = []
    references = []
    routing_loads = []
    dropped_fractions = []
    torch.manual_seed(seed)
    with intervention():
        for batch in loader:
            batch = batch.to(device)
            output = bridge(batch)
            loss_sum += float(output["loss"])
            batch_count += 1
            diagnostics = output["moe_diagnostics"]
            layer_load = torch.tensor(
                [
                    layer.get("per_sample_weighted_load", layer["per_sample_load"])
                    for layer in diagnostics["layers"]
                ]
            ).mean(dim=0)
            routing_loads.append(layer_load)
            dropped_fractions.extend(
                float(layer["dropped_fraction"]) for layer in diagnostics["layers"]
            )
            remaining = generation_samples - len(predictions)
            if remaining > 0:
                generated = bridge.generate(batch, max_new_tokens=32)
                take = min(remaining, len(generated))
                predictions.extend(generated[:take])
                references.extend(batch.answers[:take])
    per_sample_load = torch.cat(routing_loads)
    token_f1 = [
        answer_token_f1(prediction, reference)
        for prediction, reference in zip(predictions, references)
    ]
    return {
        "loss": loss_sum / batch_count,
        "token_f1": float(np.mean(token_f1)),
        "generation_samples": len(predictions),
        "routing": {
            **expert_load_statistics(per_sample_load.mean(dim=0)),
            "mean_dropped_fraction": float(np.mean(dropped_fractions)),
        },
    }


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    rgb_cache = torch.load(args.rgb_cache, map_location="cpu", weights_only=False)
    control_train = rgb_cache["train"][: args.control_train]
    control_val = rgb_cache["val"][: args.control_val]
    if args.paired_counterfactual:
        if args.batch_size != 3:
            raise ValueError("paired counterfactual rehearsal protocol requires --batch-size 3")
        remote_rgb_train, remote_msi_train, remote_rgb_val, remote_msi_val = (
            build_paired_remote_cache(args, device)
        )
        if len(control_train) != len(remote_rgb_train):
            raise ValueError("paired protocol requires equal control and remote train counts")
        # One disease RGB rehearsal plus one task-identical BigEarthNet RGB/MSI pair prevents
        # catastrophic forgetting while preserving the counterfactual modality comparison.
        train_samples = [
            sample
            for group in zip(control_train, remote_rgb_train, remote_msi_train)
            for sample in group
        ]
        val_samples = interleave(remote_rgb_val, remote_msi_val)
        train_loader = DataLoader(
            train_samples,
            batch_sampler=PairedBatchSampler(
                len(remote_rgb_train), args.seed, group_size=3
            ),
            collate_fn=VisionLanguageCollator(vocabulary),
        )
        spectral_control_domain = "bigearthnet_rgb_counterfactual"
        evaluation_domains = {
            "control_rgb": control_val,
            spectral_control_domain: remote_rgb_val,
            "bigearthnet_msi": remote_msi_val,
        }
    else:
        remote_train, remote_val = build_remote_cache(args, device)
        train_samples = interleave(control_train, remote_train)
        val_samples = interleave(control_val, remote_val)
        train_loader = DataLoader(
            train_samples,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=VisionLanguageCollator(vocabulary),
        )
        spectral_control_domain = "control_rgb"
        evaluation_domains = {
            "control_rgb": control_val,
            "bigearthnet_msi": remote_val,
        }

    # Cache construction loads large models and consumes RNG state. Reset immediately before
    # model construction so cached and uncached executions have identical initialization/order.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    bridge, load_report = build_bridge(args, vocabulary, device)
    baseline_factory = contextlib.nullcontext
    pre_training_control = None
    if args.paired_counterfactual:
        pre_training_control = evaluate_domain(
            bridge,
            control_val,
            vocabulary,
            device,
            args.batch_size,
            args.generation_samples,
            baseline_factory,
            args.seed,
        )
    trainable = [parameter for parameter in bridge.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=5e-5)
    trainer = VisionLanguageTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir / "mixed_training"),
            epochs=args.epochs,
            amp=True,
            generation_samples=args.generation_samples,
            max_new_tokens=32,
            evaluate_each_epoch=False,
            evaluate_final=False,
        ),
        device,
        run_config={
            "tasks": EXTENDED_TASKS,
            "control_train": len(control_train),
            "remote_train": args.remote_train,
            "paired_counterfactual": args.paired_counterfactual,
            "modality_mi_weight": args.modality_mi_weight,
            "router_noise_end_fraction": args.router_noise_end_fraction,
            "router_freeze_fraction": args.router_freeze_fraction,
            "checkpoint_load": load_report,
        },
    )
    history = trainer.fit(
        train_loader,
        DataLoader(
            val_samples,
            batch_size=args.batch_size,
            collate_fn=VisionLanguageCollator(vocabulary),
        ),
    )
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("semantic MoE controller was not installed")
    baseline = {
        domain: evaluate_domain(
            bridge,
            samples,
            vocabulary,
            device,
            args.batch_size,
            args.generation_samples,
            baseline_factory,
            args.seed,
        )
        for domain, samples in evaluation_domains.items()
    }
    control_load = np.asarray(
        baseline[spectral_control_domain]["routing"]["expert_load"]
    )
    spectral_load = np.asarray(baseline["bigearthnet_msi"]["routing"]["expert_load"])
    specialization_score = spectral_load - control_load
    router_preferred_expert = int(specialization_score.argmax())

    interventions = {}
    for expert_index in range(4):
        interventions[f"drop_expert_{expert_index}"] = {
            domain: evaluate_domain(
                bridge,
                samples,
                vocabulary,
                device,
                args.batch_size,
                args.generation_samples,
                lambda index=expert_index: controller.drop_specialists({index}),
                args.seed,
            )
            for domain, samples in evaluation_domains.items()
        }
    causal_specificity = []
    for expert_index in range(4):
        dropped = interventions[f"drop_expert_{expert_index}"]
        msi_delta = dropped["bigearthnet_msi"]["loss"] - baseline["bigearthnet_msi"]["loss"]
        rgb_delta = (
            dropped[spectral_control_domain]["loss"]
            - baseline[spectral_control_domain]["loss"]
        )
        causal_specificity.append(msi_delta - rgb_delta)
    # A named MSI/Spectral candidate must both receive more MSI routing and cause domain-specific
    # damage when removed. Among eligible experts, causal specificity determines the identity.
    eligible = np.flatnonzero(specialization_score > 0)
    if not len(eligible):
        eligible = np.arange(len(causal_specificity))
    spectral_expert = int(eligible[np.argmax(np.asarray(causal_specificity)[eligible])])
    comparison_expert = int(np.argmin(causal_specificity))
    interventions["random_routing"] = {
        domain: evaluate_domain(
            bridge,
            samples,
            vocabulary,
            device,
            args.batch_size,
            args.generation_samples,
            controller.random_routing,
            args.seed,
        )
        for domain, samples in evaluation_domains.items()
    }
    interventions[f"swap_{spectral_expert}_{comparison_expert}"] = {
        domain: evaluate_domain(
            bridge,
            samples,
            vocabulary,
            device,
            args.batch_size,
            args.generation_samples,
            lambda: controller.swap_specialists(spectral_expert, comparison_expert),
            args.seed,
        )
        for domain, samples in evaluation_domains.items()
    }
    spectral_drop = interventions[f"drop_expert_{spectral_expert}"]
    report = {
        "format_version": 1,
        "scope": "development causal intervention; not paper-scale evidence",
        "protocol": (
            "paired BigEarthNet RGB/MSI counterfactual"
            if args.paired_counterfactual
            else "unpaired RGB disease/MSI remote-sensing comparison"
        ),
        "spectral_control_domain": spectral_control_domain,
        "tasks": EXTENDED_TASKS,
        "sample_counts": {
            "control_train": len(control_train),
            "remote_train": args.remote_train,
            "control_val": len(control_val),
            "remote_val": args.remote_val,
        },
        "checkpoint_load": load_report,
        "pre_training_control_rgb": pre_training_control,
        "training_last": history[-1]["train"],
        "baseline": baseline,
        "specialization_score_msi_minus_rgb": specialization_score.tolist(),
        "causal_specificity_msi_minus_rgb_loss_delta": causal_specificity,
        "router_preferred_msi_expert": router_preferred_expert,
        "causal_spectral_expert": spectral_expert,
        "comparison_expert": comparison_expert,
        "interventions": interventions,
        "checks": {
            "candidate_has_positive_msi_load_shift": bool(
                specialization_score[spectral_expert] > 0
            ),
            "candidate_drop_increases_msi_loss": bool(
                spectral_drop["bigearthnet_msi"]["loss"]
                > baseline["bigearthnet_msi"]["loss"]
            ),
            "candidate_drop_is_more_msi_specific": bool(
                spectral_drop["bigearthnet_msi"]["loss"]
                - baseline["bigearthnet_msi"]["loss"]
                > spectral_drop[spectral_control_domain]["loss"]
                - baseline[spectral_control_domain]["loss"]
            ),
            "random_routing_increases_msi_loss": bool(
                interventions["random_routing"]["bigearthnet_msi"]["loss"]
                > baseline["bigearthnet_msi"]["loss"]
            ),
            "causal_expert_swap_increases_msi_loss": bool(
                interventions[f"swap_{spectral_expert}_{comparison_expert}"]
                ["bigearthnet_msi"]["loss"]
                > baseline["bigearthnet_msi"]["loss"]
            ),
            "experts_do_not_collapse": bool(
                baseline["bigearthnet_msi"]["routing"]["normalized_entropy"] >= 0.5
            ),
            "control_rgb_retained": bool(
                pre_training_control is None
                or baseline["control_rgb"]["loss"]
                <= 1.10 * pre_training_control["loss"]
            ),
        },
        "diagnostics": {
            "router_preferred_matches_causal_expert": (
                router_preferred_expert == spectral_expert
            )
        },
    }
    report["development_gate_passed"] = all(report["checks"].values())
    report["formal_single_expert_gate_passed"] = bool(
        report["development_gate_passed"]
        and report["diagnostics"]["router_preferred_matches_causal_expert"]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "spectral_intervention_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
