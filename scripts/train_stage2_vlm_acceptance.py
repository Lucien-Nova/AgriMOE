#!/usr/bin/env python3
"""Run controlled CDDM + PlantExpertVQA Contribution 2 acceptance experiments."""

from __future__ import annotations

import argparse
import collections
import gc
import json
import logging
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, Qwen2ForCausalLM

from agrimoe.data import (
    CDDMDataset,
    ConceptVocabulary,
    MultimodalCollator,
    PlantExpertVQADataset,
    Stage2Collator,
    Stage2Sample,
    VisionLanguageCollator,
    VisionLanguageSample,
    classify_cddm_question,
    plant_expert_task_name,
)
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.evaluation import evaluate_stage2
from agrimoe.models.backbones import DOFABackboneAdapter
from agrimoe.models.encoders import WavelengthAwareBandTokenizer
from agrimoe.models.fusion import DOFAStage1VisualTokenizer
from agrimoe.models.language import QwenVisionLanguageBridge
from agrimoe.models.query_former import (
    DynamicQueryConfig,
    Stage2QueryModel,
    Stage2TrainingModel,
)
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig

UNIFIED_TASKS = (
    "visual_description",
    "plant_identification",
    "health_assessment",
    "disease_identification",
    "visual_symptom_analysis",
    "diagnostic_reasoning",
)
TASK_TO_ID = {name: index for index, name in enumerate(UNIFIED_TASKS)}
CDDM_TASK_MAP = {
    "image_description": "visual_description",
    "crop_identification": "plant_identification",
    "disease_presence": "health_assessment",
    "disease_identification": "disease_identification",
    "symptom_description": "visual_symptom_analysis",
    "disease_diagnosis": "diagnostic_reasoning",
}
PLANT_TASK_MAP = {
    "unspecified": "visual_description",
    "comprehensive_description": "visual_description",
    "plant_species_identification": "plant_identification",
    "existence_sanity_check": "health_assessment",
    "general_health_assessment": "health_assessment",
    "specific_disease_identification": "disease_identification",
    "detailed_verification": "visual_symptom_analysis",
    "visual_attribute_grounding": "visual_symptom_analysis",
    "causal_reasoning": "diagnostic_reasoning",
    "counterfactual_reasoning": "diagnostic_reasoning",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cddm-root", type=Path, required=True)
    parser.add_argument("--plant-root", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage1-sha256")
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-configs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--train-per-dataset", type=int, default=48)
    parser.add_argument("--val-per-dataset", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-learning-rate", type=float, default=2e-5)
    parser.add_argument("--generation-samples", type=int, default=12)
    parser.add_argument("--full-development-generation", action="store_true")
    parser.add_argument("--evaluate-final-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    return parser.parse_args()


def _file_provenance(path: Path) -> dict[str, Any]:
    """Record immutable identity for one input file used to build the visual cache."""

    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def _qwen_provenance(model_root: Path) -> dict[str, Any]:
    """Fingerprint the local language model weights and tokenizer inputs."""

    resolved = model_root.resolve()
    required_names = ("config.json", "tokenizer_config.json", "tokenizer.json")
    required = [resolved / name for name in required_names]
    weights = sorted(resolved.glob("*.safetensors"))
    if not weights:
        weights = sorted(resolved.glob("pytorch_model*.bin"))
    if not weights:
        raise FileNotFoundError(f"no Qwen model weights found under {resolved}")
    return {
        "path": str(resolved),
        "files": [_file_provenance(path) for path in [*required, *weights]],
    }


def build_cache_provenance(args: argparse.Namespace) -> dict[str, Any]:
    """Build the exact input identity that a reusable Stage 2 cache must match."""

    stage1 = _file_provenance(args.stage1_checkpoint)
    expected_stage1 = getattr(args, "expected_stage1_sha256", None)
    if expected_stage1 and stage1["sha256"] != expected_stage1:
        raise ValueError(
            "Stage 1 checkpoint SHA-256 mismatch: "
            f"expected={expected_stage1} observed={stage1['sha256']}"
        )
    cddm_annotation = (
        args.cddm_root / "Crop_Disease_train_llava" / "Crop_Disease_train_llava.json"
    )
    plant_data = args.plant_root / "data"
    return {
        "format_version": 1,
        "stage1_checkpoint": stage1,
        "dofa_checkpoint": _file_provenance(args.dofa_checkpoint),
        "qwen_model": _qwen_provenance(args.qwen_model),
        "source_annotations": {
            "cddm_train": _file_provenance(cddm_annotation),
            "plant_train": _file_provenance(plant_data / "train.parquet"),
            "plant_val": _file_provenance(plant_data / "val.parquet"),
        },
        "selection": {
            "train_per_dataset": args.train_per_dataset,
            "val_per_dataset": args.val_per_dataset,
            "task_order": list(UNIFIED_TASKS),
            "eligibility_policy": "nonempty_question_and_answer_v1",
        },
    }


def validate_cache_provenance(
    cached: dict[str, Any] | None, expected: dict[str, Any]
) -> None:
    """Reject legacy or stale caches instead of silently changing visual inputs."""

    if cached is None:
        raise ValueError(
            "Stage 2 cache has no provenance metadata; rebuild it with --rebuild-cache"
        )
    if cached != expected:
        raise ValueError(
            "Stage 2 cache provenance does not match the requested inputs; "
            "use a new cache path or --rebuild-cache"
        )


def balanced_unique_indices(
    records: list[dict[str, Any]],
    count: int,
    task_for_record: Any,
    image_for_record: Any,
    eligible_record: Any = None,
) -> list[int]:
    buckets: dict[str, list[int]] = collections.defaultdict(list)
    for index, record in enumerate(records):
        if eligible_record is not None and not eligible_record(record):
            continue
        buckets[task_for_record(record)].append(index)
    selected = []
    used_images: set[str] = set()
    cursors = {task: 0 for task in UNIFIED_TASKS}
    while len(selected) < count:
        added = False
        for task in UNIFIED_TASKS:
            bucket = buckets.get(task, [])
            cursor = cursors[task]
            while cursor < len(bucket):
                candidate = bucket[cursor]
                cursor += 1
                image_id = image_for_record(records[candidate])
                if image_id in used_images:
                    continue
                selected.append(candidate)
                used_images.add(image_id)
                added = True
                break
            cursors[task] = cursor
            if len(selected) >= count:
                break
        if not added:
            break
    if len(selected) < count:
        raise ValueError(f"requested {count} balanced samples but found {len(selected)}")
    return selected


def select_source_samples(args: argparse.Namespace, split: str, count: int) -> list[Any]:
    cddm = CDDMDataset(
        args.cddm_root / "Crop_Disease_train_llava" / "Crop_Disease_train_llava.json",
        args.cddm_root / "CDDM-images" / "images",
        split,
    )
    cddm_indices = balanced_unique_indices(
        cddm.records,
        count,
        lambda row: CDDM_TASK_MAP[classify_cddm_question(row["question"])],
        lambda row: row["image_relative"],
        lambda row: bool(row["question"].strip() and row["answer"].strip()),
    )
    cddm_samples = []
    for index in cddm_indices:
        sample = cddm[index]
        task = CDDM_TASK_MAP[classify_cddm_question(sample.question)]
        cddm_samples.append(
            replace(
                sample,
                semantics=replace(
                    sample.semantics,
                    task_id=TASK_TO_ID[task],
                    task_description=task.replace("_", " "),
                ),
            )
        )

    plant = PlantExpertVQADataset(args.plant_root, split, require_images=False)
    plant_indices = balanced_unique_indices(
        plant.records,
        count,
        lambda row: PLANT_TASK_MAP[plant_expert_task_name(row["question_category"])],
        lambda row: row["image_id"],
        lambda row: bool(
            str(row["question_text"] or "").strip()
            and str(row["answer"] or "").strip()
        ),
    )
    plant_samples = []
    for index in plant_indices:
        sample = plant[index]
        source_task = plant_expert_task_name(plant.records[index]["question_category"])
        task = PLANT_TASK_MAP[source_task]
        plant_samples.append(
            replace(
                sample,
                semantics=replace(
                    sample.semantics,
                    task_id=TASK_TO_ID[task],
                    task_description=task.replace("_", " "),
                ),
            )
        )
    # Interleave sources so bounded generation evaluation covers both datasets equally.
    return [sample for pair in zip(cddm_samples, plant_samples) for sample in pair]


def build_visual_tokenizer(args: argparse.Namespace, device: torch.device) -> nn.Module:
    visual_encoder = DOFABackboneAdapter(
        str(args.dofa_checkpoint),
        source_root=str(args.dofa_source_root),
        image_size=224,
        frozen=True,
    )
    band_tokenizer = WavelengthAwareBandTokenizer(256)
    alignment_projector = nn.Sequential(
        nn.LayerNorm(visual_encoder.feature_dim),
        nn.Linear(visual_encoder.feature_dim, 256),
    )
    tokenizer = DOFAStage1VisualTokenizer(
        visual_encoder,
        band_tokenizer,
        alignment_projector,
        feature_dim=256,
        freeze=True,
    )
    tokenizer.load_stage1_checkpoint(args.stage1_checkpoint)
    return tokenizer.to(device).eval()


def encode_qwen_questions(
    questions: list[str], model_path: Path, device: torch.device
) -> torch.Tensor:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = Qwen2ForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(questions), 16):
            encoded = tokenizer(
                questions[start : start + 16],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            embeddings = model.get_input_embeddings()(encoded.input_ids)
            mask = encoded.attention_mask.to(embeddings.dtype)[:, :, None]
            outputs.append(
                ((embeddings * mask).sum(1) / mask.sum(1).clamp_min(1)).float().cpu()
            )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(outputs)


def encode_samples(
    source_samples: list[Any],
    visual_tokenizer: nn.Module,
    question_embeddings: torch.Tensor,
    device: torch.device,
) -> list[VisionLanguageSample]:
    collator = MultimodalCollator(variable_bands="pad")
    encoded_samples = []
    with torch.no_grad():
        for start in range(0, len(source_samples), 8):
            source_batch = source_samples[start : start + 8]
            images = collator([sample.image for sample in source_batch]).to(device)
            visual = visual_tokenizer(images)
            for offset, sample in enumerate(source_batch):
                index = start + offset
                valid = visual.mask[offset]
                stage2 = Stage2Sample(
                    sample_id=sample.sample_id,
                    visual_tokens=visual.tokens[offset][valid].cpu(),
                    modality_ids=visual.modality_ids[offset][valid].cpu(),
                    semantics=sample.semantics,
                    text_embedding=question_embeddings[index],
                    pair_id=sample.image.pair_id,
                    token_type_ids=visual.token_type_ids[offset][valid].cpu(),
                    token_wavelengths=visual.wavelengths[offset][valid].cpu(),
                )
                encoded_samples.append(
                    VisionLanguageSample(stage2, sample.question, sample.answer)
                )
    return encoded_samples


def prepare_cache(
    args: argparse.Namespace, device: torch.device
) -> tuple[list[VisionLanguageSample], list[VisionLanguageSample], dict[str, Any]]:
    provenance = build_cache_provenance(args)
    if args.cache_path.is_file() and not args.rebuild_cache:
        payload = torch.load(args.cache_path, map_location="cpu", weights_only=False)
        validate_cache_provenance(payload.get("provenance"), provenance)
        return payload["train"], payload["val"], provenance
    train_sources = select_source_samples(args, "train", args.train_per_dataset)
    val_sources = select_source_samples(args, "val", args.val_per_dataset)
    all_sources = train_sources + val_sources
    question_embeddings = encode_qwen_questions(
        [sample.question for sample in all_sources], args.qwen_model, device
    )
    visual_tokenizer = build_visual_tokenizer(args, device)
    train = encode_samples(
        train_sources,
        visual_tokenizer,
        question_embeddings[: len(train_sources)],
        device,
    )
    val = encode_samples(
        val_sources,
        visual_tokenizer,
        question_embeddings[len(train_sources) :],
        device,
    )
    del visual_tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"format_version": 2, "provenance": provenance, "train": train, "val": val},
        args.cache_path,
    )
    return train, val, provenance


def load_query_config(path: Path) -> tuple[str, DynamicQueryConfig]:
    payload = json.loads(path.read_text())
    return payload["query_mode"], DynamicQueryConfig(
        base_queries=payload.get("base_queries", 16),
        task_queries=payload.get("task_queries", 4),
        concept_queries=payload.get("concept_queries", 8),
        text_queries=payload.get("text_queries", 4),
        use_task=payload.get("use_task", True),
        use_concept=payload.get("use_concept", True),
        use_text=payload.get("use_text", True),
        fuse_text_into_base=payload.get("fuse_text_into_base", False),
    )


def run_variant(
    args: argparse.Namespace,
    config_path: Path,
    train_samples: list[VisionLanguageSample],
    val_samples: list[VisionLanguageSample],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    input_provenance: dict[str, Any],
) -> dict[str, Any]:
    mode, query_config = load_query_config(config_path)
    torch.manual_seed(args.seed)
    query_model = Stage2QueryModel(
        visual_dim=256,
        hidden_dim=128,
        output_dim=256,
        num_tasks=len(UNIFIED_TASKS),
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
    ).to(device)
    language_parameters = []
    other_parameters = []
    for name, parameter in bridge.named_parameters():
        if not parameter.requires_grad:
            continue
        (language_parameters if name.startswith("language_model") else other_parameters).append(
            parameter
        )
    optimizer = torch.optim.AdamW(
        [
            {"params": other_parameters, "lr": args.learning_rate},
            {"params": language_parameters, "lr": args.lora_learning_rate},
        ]
    )
    train_loader = DataLoader(
        train_samples,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    evaluation_samples = val_samples
    evaluation_groups = None
    generation_samples = args.generation_samples
    if args.full_development_generation:
        # Group complete Development batches by dataset and task so macro metrics do not
        # overweight the larger source or a frequent question family.
        evaluation_samples = sorted(
            val_samples,
            key=lambda sample: (
                dataset_name(sample),
                sample.stage2.semantics.task_id,
                sample.stage2.sample_id,
            ),
        )
        evaluation_groups = [
            (dataset_name(sample), sample.stage2.semantics.task_id)
            for sample in evaluation_samples
        ]
        generation_samples = len(evaluation_samples)
    val_loader = DataLoader(
        evaluation_samples,
        batch_size=args.batch_size,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    output_dir = args.output_dir / mode
    trainer = VisionLanguageTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(output_dir),
            epochs=args.epochs,
            amp=True,
            generation_samples=generation_samples,
            max_new_tokens=48,
            evaluate_each_epoch=not args.evaluate_final_only,
            evaluate_final=True,
        ),
        device,
        run_config={
            "query_mode": mode,
            "query_config": str(config_path),
            "cache_path": str(args.cache_path.resolve()),
            "input_provenance": input_provenance,
            "full_development_generation": args.full_development_generation,
            "evaluate_final_only": args.evaluate_final_only,
        },
        evaluation_groups=evaluation_groups,
    )
    history = trainer.fit(train_loader, val_loader)
    stage2_loader = DataLoader(
        [sample.stage2 for sample in evaluation_samples],
        batch_size=args.batch_size,
        collate_fn=Stage2Collator(vocabulary),
    )
    stage2_metrics = evaluate_stage2(bridge.stage2_model, stage2_loader, device)
    (output_dir / "stage2_evaluation.json").write_text(
        json.dumps(stage2_metrics, indent=2) + "\n"
    )
    diagnostic_batch = next(iter(stage2_loader)).to(device)
    with torch.no_grad():
        diagnostics = bridge.stage2_model(diagnostic_batch)["diagnostics"]
    attention_path = output_dir / "attention_validation.pt"
    torch.save(
        {
            key: value.cpu() if isinstance(value, torch.Tensor) else value
            for key, value in diagnostics.items()
        },
        attention_path,
    )
    result = {
        "query_mode": mode,
        "vlm": history[-1]["val"],
        "stage2": stage2_metrics,
        "attention_path": str(attention_path),
    }
    del trainer, optimizer, bridge
    gc.collect()
    torch.cuda.empty_cache()
    return result


def assess_gate(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_mode = {result["query_mode"]: result for result in results}
    required = {"fixed", "full", "no-task", "no-concept"}
    missing = sorted(required.difference(by_mode))
    if missing:
        return {
            "passed": False,
            "evaluated": False,
            "reason": f"missing required acceptance variants: {missing}",
        }
    full = by_mode["full"]
    fixed = by_mode["fixed"]
    full_score = development_primary_score(full)
    checks = {
        "fixed_query_stable": bool(np.isfinite(fixed["vlm"]["loss"])),
        "dynamic_beats_fixed": full_score > development_primary_score(fixed),
        "task_ablation_degrades": full_score > development_primary_score(by_mode["no-task"]),
        "concept_ablation_degrades": full_score
        > development_primary_score(by_mode["no-concept"]),
        "task_queries_differ": abs(full["stage2"]["query_task_separation"]) > 1e-4,
        "attention_export_reproducible": all(
            Path(result["attention_path"]).is_file() for result in results
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def dataset_name(sample: VisionLanguageSample) -> str:
    """Recover the reviewed source label without depending on mutable file paths."""

    sample_id = sample.stage2.sample_id
    if sample_id.startswith("cddm-"):
        return "CDDM"
    if sample_id.startswith("plant-expert-"):
        return "PlantExpertVQA"
    raise ValueError(f"unknown Stage 2 source for sample_id={sample_id}")


def development_primary_score(result: dict[str, Any]) -> float:
    """Prefer the preregistered dataset-task macro score when it is available."""

    metrics = result["vlm"]
    return float(metrics.get("macro_dataset_task_token_f1", metrics["token_f1"]))


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    train_samples, val_samples, input_provenance = prepare_cache(args, device)
    if args.cache_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        cache_report = {
            "format_version": 1,
            "cache_path": str(args.cache_path.resolve()),
            "cache_sha256": sha256_file(args.cache_path),
            "train_sample_count": len(train_samples),
            "development_sample_count": len(val_samples),
            "input_provenance": input_provenance,
        }
        (args.output_dir / "cache_build_report.json").write_text(
            json.dumps(cache_report, indent=2) + "\n"
        )
        logging.info("Stage 2 cache-only build complete: %s", cache_report)
        return
    results = [
        run_variant(
            args,
            path,
            train_samples,
            val_samples,
            vocabulary,
            device,
            input_provenance,
        )
        for path in args.query_configs
    ]
    gate = assess_gate(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "acceptance_summary.json").write_text(
        json.dumps({"results": results, "gate": gate}, indent=2) + "\n"
    )
    logging.info("Contribution 2 gate: %s", gate)


if __name__ == "__main__":
    main()
