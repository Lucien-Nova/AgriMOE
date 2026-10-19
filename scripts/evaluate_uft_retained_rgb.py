#!/usr/bin/env python3
"""Evaluate one frozen UFT Seed on a leakage-audited retained RGB manifest."""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import functional as VF

from agrimoe.data import (AgriculturalSemantics, ConceptVocabulary,
                          OnlineVisionLanguageCollator, OnlineVisionLanguageSample,
                          RetainedEvaluationDataset, UnifiedAgriSample)
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.trainers.vision_language_trainer import answer_token_f1
from scripts.evaluate_uft_spectral_holdout import load_model
from scripts.train_stage2_vlm_acceptance import (
    CDDM_TASK_MAP, PLANT_TASK_MAP, TASK_TO_ID, classify_cddm_question,
    encode_qwen_questions, plant_expert_task_name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def task_name(dataset: str, category: str, question: str) -> str:
    if dataset == "CDDM":
        return CDDM_TASK_MAP[classify_cddm_question(question)]
    if dataset == "PlantExpertVQA":
        return PLANT_TASK_MAP[plant_expert_task_name(category)]
    if dataset in {"AgroMind", "EarthVQA", "AgMMU"}:
        return "diagnostic_reasoning"
    return "visual_description"


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def rouge_l(prediction: str, reference: str) -> float:
    first, second = normalize(prediction).split(), normalize(reference).split()
    if not first or not second:
        return 0.0
    previous = [0] * (len(second) + 1)
    for token in first:
        current = [0]
        for index, target in enumerate(second, start=1):
            current.append(previous[index - 1] + 1 if token == target else max(previous[index], current[-1]))
        previous = current
    lcs = previous[-1]
    precision, recall = lcs / len(first), lcs / len(second)
    return 2 * precision * recall / max(precision + recall, 1e-12)


def build_samples(dataset: RetainedEvaluationDataset, embeddings: torch.Tensor) -> list[OnlineVisionLanguageSample]:
    samples = []
    image_cache: dict[tuple[Path, ...], torch.Tensor] = {}
    for index, (source, embedding) in enumerate(zip(dataset.samples, embeddings)):
        image_paths = source.image_paths
        if not image_paths:
            raise ValueError(f"retained visual evaluation sample has no image: {source.sample_id}")
        if image_paths not in image_cache:
            # A deterministic square contact sheet preserves all images for a single-image model.
            columns = math.ceil(math.sqrt(len(image_paths)))
            rows = math.ceil(len(image_paths) / columns)
            tile_width, tile_height = 224 // columns, 224 // rows
            canvas = Image.new("RGB", (224, 224), color=(0, 0, 0))
            for position, image_path in enumerate(image_paths):
                with Image.open(image_path) as image:
                    tile = VF.resize(image.convert("RGB"), [tile_height, tile_width])
                canvas.paste(tile, ((position % columns) * tile_width, (position // columns) * tile_height))
            image_cache[image_paths] = VF.pil_to_tensor(canvas).float().div_(255)
        name = task_name(source.dataset, source.task_category, source.question)
        pair_id = "retained-images:" + "|".join(str(path) for path in image_paths)
        image = UnifiedAgriSample(source.sample_id, rgb=image_cache[image_paths], sensor_id=f"{source.dataset}-RGB-contact-sheet", pair_id=pair_id)
        samples.append(OnlineVisionLanguageSample(
            image, AgriculturalSemantics(TASK_TO_ID[name], name.replace("_", " ")),
            embedding, source.question, source.answer, source.sample_id, pair_id,
            source.dataset, TASK_TO_ID[name],
        ))
        if (index + 1) % 5000 == 0:
            print(f"resolved retained samples: {index + 1}/{len(dataset)}", flush=True)
    return samples


def metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    return {
        "exact_match": float(np.mean([normalize(p) == normalize(r) for p, r in zip(predictions, references)])),
        "token_f1": float(np.mean([answer_token_f1(p, r) for p, r in zip(predictions, references)])),
        "rouge_l": float(np.mean([rouge_l(p, r) for p, r in zip(predictions, references)])),
        "non_empty_rate": float(np.mean([bool(normalize(p)) for p in predictions])),
    }


@torch.no_grad()
def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite retained result: {args.output}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("retained evaluation protocol SHA mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol["manifests"][args.manifest.name] != args.manifest_sha256:
        raise ValueError("manifest is not authorized")
    if protocol["checkpoints"][str(args.seed)] != sha256_file(args.u2_checkpoint):
        raise ValueError("checkpoint is not authorized")
    dataset = RetainedEvaluationDataset(args.manifest, expected_manifest_sha256=args.manifest_sha256, verify_image_hashes=True)
    device = torch.device("cuda")
    embeddings = encode_qwen_questions([sample.question for sample in dataset.samples], args.qwen_model, device)
    gc.collect(); torch.cuda.empty_cache()
    samples = build_samples(dataset, embeddings)
    model, load_audit = load_model(args, device)
    loader = DataLoader(samples, batch_size=args.batch_size, shuffle=False,
                        collate_fn=OnlineVisionLanguageCollator(ConceptVocabulary.load(args.concept_vocabulary)))
    predictions, references, tasks, losses = [], [], [], []
    model.eval()
    for batch_index, batch in enumerate(loader):
        batch = batch.to(device)
        output = model(batch)
        losses.append(float(output["loss"].detach().float().cpu()))
        generated = model.generate(batch, max_new_tokens=64)
        predictions.extend(generated); references.extend(batch.answers)
        tasks.extend(int(value) for value in batch.semantics.task_ids.cpu())
        if (batch_index + 1) % 50 == 0:
            print(f"evaluated batches: {batch_index + 1}/{len(loader)}", flush=True)
    per_task = {}
    indices = defaultdict(list)
    for index, task_id in enumerate(tasks):
        indices[task_id].append(index)
    for task_id, selected in sorted(indices.items()):
        per_task[str(task_id)] = {"count": len(selected), **metrics([predictions[i] for i in selected], [references[i] for i in selected])}
    report = {
        "format_version": 1,
        "scope": "UFT retained RGB final evaluation",
        "seed": args.seed,
        "dataset": dataset.samples[0].dataset,
        "split": dataset.samples[0].split,
        "sample_count": len(samples),
        "manifest_sha256": args.manifest_sha256,
        "model_load": load_audit,
        "mean_loss": float(np.mean(losses)),
        "metrics": metrics(predictions, references),
        "per_task": per_task,
        "predictions": [{"sample_id": sample.sample_id, "prediction": prediction, "reference": reference}
                        for sample, prediction, reference in zip(dataset.samples, predictions, references)],
        "test_forward_count": len(samples) * 2,
    }
    atomic_write_json(args.output, report)
    print(json.dumps({key: value for key, value in report.items() if key != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
