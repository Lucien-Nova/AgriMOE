#!/usr/bin/env python3
"""Locate visual-path failures in frozen UFT using fresh Plant Calibration only."""

from __future__ import annotations

import argparse
import gc
import hashlib
import html
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision.transforms import functional as VF

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    OnlineVisionLanguageCollator,
    OnlineVisionLanguageSample,
    UnifiedAgriSample,
    VisionLanguageBatch,
)
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.trainers.vision_language_trainer import answer_token_f1
from scripts.evaluate_uft_retained_rgb import normalize, rouge_l
from scripts.evaluate_uft_spectral_holdout import load_model
from scripts.train_stage2_vlm_acceptance import TASK_TO_ID, encode_qwen_questions

CONDITIONS = ("matched", "same_task_shuffled", "blank", "question_only")
INVALID_LABELS = {"", "nan", "none", "unknown", "unspecified"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--plant-parquet", type=Path, required=True)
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
    parser.add_argument("--seed", type=int, default=20260891)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def normalized_text(value: Any) -> str:
    """Match the normalization used when the fresh manifests were frozen."""

    text = unicodedata.normalize("NFKC", html.unescape(str(value or ""))).lower()
    text = re.sub(r"<img>.*?</img>|<image>", " ", text, flags=re.DOTALL)
    return " ".join(text.split())


def text_sha256(value: Any) -> str:
    normalized = normalized_text(value)
    return hashlib.sha256(normalized.encode()).hexdigest() if normalized else ""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_locked_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite visual diagnostic: {args.output}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("visual diagnostic protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "DIAGNOSTIC_ONLY_NO_TEST_NO_SELECTION":
        raise ValueError("protocol does not authorize the diagnostic-only run")
    if args.seed != protocol["seed"]:
        raise ValueError("diagnostic Seed differs from the pre-registered Seed")
    paths = {
        "train_manifest": args.train_manifest,
        "calibration_manifest": args.calibration_manifest,
        "u2_checkpoint": args.u2_checkpoint,
        "stage1_checkpoint": args.stage1_checkpoint,
        "dofa_checkpoint": args.dofa_checkpoint,
        "concept_vocabulary": args.concept_vocabulary,
        "query_config": args.query_config,
        "r5_model_config": args.r5_model_config,
    }
    for name, path in paths.items():
        expected = protocol["inputs"][name]["sha256"]
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"{name} SHA-256 mismatch: {observed} != {expected}")
    return protocol


def load_manifests(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    train = json.loads(args.train_manifest.read_text())
    calibration = json.loads(args.calibration_manifest.read_text())
    if train.get("partition") != "R2-Train-Expansion":
        raise ValueError("probe training input is not the frozen R2 Train Expansion")
    if calibration.get("partition") != "R2-Calibration":
        raise ValueError("diagnostic input is not the frozen R2 Calibration")
    train_hashes = {record["image_sha256"] for record in train["records"]}
    calibration_hashes = {record["image_sha256"] for record in calibration["records"]}
    if train_hashes & calibration_hashes:
        raise ValueError("fresh probe Train and Calibration share image content")
    return train, calibration


def load_source_rows(
    parquet: Path, question_ids: set[str]
) -> dict[str, dict[str, Any]]:
    columns = [
        "qa_id",
        "image_path",
        "crop",
        "disease",
        "question_text",
        "answer",
        "question_category",
    ]
    frame = pd.read_parquet(parquet, columns=columns)
    frame["qa_id"] = frame["qa_id"].astype(str)
    selected = frame[frame["qa_id"].isin(question_ids)]
    rows = {str(row["qa_id"]): row for row in selected.to_dict("records")}
    missing = sorted(question_ids.difference(rows))
    if missing:
        raise ValueError(f"Plant source rows are missing: {missing[:4]}")
    return rows


def verify_record(record: dict[str, Any], row: dict[str, Any]) -> None:
    if record["question_sha256"] != text_sha256(row["question_text"]):
        raise ValueError(f"question hash mismatch: {record['question_id']}")
    if record["answer_sha256"] != text_sha256(row["answer"]):
        raise ValueError(f"answer hash mismatch: {record['question_id']}")
    image_path = Path(record["image_path"])
    if not image_path.is_file() or file_sha256(image_path) != record["image_sha256"]:
        raise ValueError(f"image identity mismatch: {image_path}")


def balanced_generation_records(
    manifest: dict[str, Any], per_task: int
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in manifest["records"]:
        grouped[record["unified_task"]].append(record)
    selected = []
    for task in manifest["selection"]["task_order"]:
        ordered = sorted(
            grouped[task], key=lambda record: (record["selection_rank"], record["question_id"])
        )
        if len(ordered) < per_task:
            raise ValueError(f"insufficient Calibration records for {task}")
        selected.extend(ordered[:per_task])
    return selected


def same_task_derangement(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Use a fixed cyclic shift so every question receives a wrong same-task image."""

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["unified_task"]].append(record)
    donors = {}
    for task, task_records in grouped.items():
        if len(task_records) < 2:
            raise ValueError(f"same-task derangement requires at least two records: {task}")
        ordered = sorted(task_records, key=lambda record: record["question_id"])
        for index, record in enumerate(ordered):
            donor = ordered[(index + 1) % len(ordered)]
            if donor["image_sha256"] == record["image_sha256"]:
                raise ValueError("same-task derangement retained the matched image")
            donors[record["question_id"]] = donor
    return donors


def load_rgb(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        resized = VF.resize(image.convert("RGB"), [224, 224])
    return VF.pil_to_tensor(resized).float().div_(255.0)


def build_online_samples(
    records: list[dict[str, Any]],
    rows: dict[str, dict[str, Any]],
    embeddings: torch.Tensor,
    condition: str,
    donors: dict[str, dict[str, Any]],
) -> list[OnlineVisionLanguageSample]:
    samples = []
    for record, embedding in zip(records, embeddings):
        row = rows[record["question_id"]]
        source = donors[record["question_id"]] if condition == "same_task_shuffled" else record
        rgb = torch.zeros((3, 224, 224), dtype=torch.float32)
        if condition != "blank":
            rgb = load_rgb(Path(source["image_path"]))
        task = record["unified_task"]
        sample_id = f"visual-diagnostic:{condition}:{record['question_id']}"
        image = UnifiedAgriSample(
            sample_id=sample_id,
            rgb=rgb,
            sensor_id="PlantExpertVQA-RGB",
            scale_id="plant-closeup",
            pair_id=f"visual-diagnostic:{source['image_sha256']}",
            metadata={"condition": condition, "image_donor": source["question_id"]},
        )
        samples.append(
            OnlineVisionLanguageSample(
                image=image,
                semantics=AgriculturalSemantics(
                    TASK_TO_ID[task], task.replace("_", " ")
                ),
                text_embedding=embedding,
                question=str(row["question_text"]).strip(),
                answer=str(row["answer"]).strip(),
                sample_id=sample_id,
                pair_id=image.pair_id,
                dataset="PlantExpertVQA-R2-Calibration",
                task_id=TASK_TO_ID[task],
            )
        )
    return samples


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
        "non_empty_rate": float(
            np.mean([bool(normalize(prediction)) for prediction in predictions])
        ),
    }


def zero_visual_batch(batch: VisionLanguageBatch) -> VisionLanguageBatch:
    stage2 = replace(batch.stage2, visual_tokens=torch.zeros_like(batch.stage2.visual_tokens))
    return VisionLanguageBatch(stage2, batch.questions, batch.answers)


@torch.no_grad()
def evaluate_conditions(
    model: torch.nn.Module,
    condition_samples: dict[str, list[OnlineVisionLanguageSample]],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    results = {}
    matched_predictions = None
    for condition in CONDITIONS:
        source_condition = "matched" if condition == "question_only" else condition
        loader = DataLoader(
            condition_samples[source_condition],
            batch_size=batch_size,
            shuffle=False,
            collate_fn=OnlineVisionLanguageCollator(vocabulary),
        )
        losses, predictions, references, tasks, sample_ids = [], [], [], [], []
        for batch_index, online_batch in enumerate(loader):
            online_batch = online_batch.to(device)
            language_batch = model.encode_batch(online_batch)
            if condition == "question_only":
                language_batch = zero_visual_batch(language_batch)
            output = model.bridge(language_batch)
            generated = model.bridge.generate(language_batch, max_new_tokens=64)
            losses.extend(output["per_sample_language_loss"].float().cpu().tolist())
            predictions.extend(generated)
            references.extend(language_batch.answers)
            tasks.extend(int(value) for value in language_batch.stage2.task_ids.cpu())
            sample_ids.extend(online_batch.sample_ids)
            if (batch_index + 1) % 10 == 0:
                print(
                    f"condition={condition} batches={batch_index + 1}/{len(loader)}",
                    flush=True,
                )
        per_task = {}
        for task_id in sorted(set(tasks)):
            indices = [index for index, value in enumerate(tasks) if value == task_id]
            per_task[str(task_id)] = {
                "count": len(indices),
                "mean_language_loss": float(np.mean([losses[index] for index in indices])),
                **condition_metrics(
                    [predictions[index] for index in indices],
                    [references[index] for index in indices],
                ),
            }
        results[condition] = {
            "sample_count": len(predictions),
            "mean_language_loss": float(np.mean(losses)),
            **condition_metrics(predictions, references),
            "per_task": per_task,
            "predictions": [
                {
                    "sample_id": sample_id,
                    "prediction": prediction,
                    "reference": reference,
                    "per_sample_language_loss": loss,
                }
                for sample_id, prediction, reference, loss in zip(
                    sample_ids, predictions, references, losses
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
                        for prediction, matched in zip(predictions, matched_predictions or [])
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
    return results


def normalized_label(value: Any) -> str:
    return normalized_text(value).replace("_", " ")


def select_probe_records(
    train_manifest: dict[str, Any],
    calibration_manifest: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    class_count: int,
    train_per_class: int,
    calibration_per_class: int,
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    by_partition: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for name, manifest in (
        ("train", train_manifest),
        ("calibration", calibration_manifest),
    ):
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in manifest["records"]:
            crop = normalized_label(rows[record["question_id"]]["crop"])
            if crop not in INVALID_LABELS:
                grouped[crop].append(record)
        by_partition[name] = grouped
    eligible = [
        label
        for label, records in by_partition["train"].items()
        if len(records) >= train_per_class
        and len(by_partition["calibration"].get(label, [])) >= calibration_per_class
    ]
    labels = sorted(
        eligible,
        key=lambda label: (
            -min(
                len(by_partition["train"][label]),
                len(by_partition["calibration"][label]),
            ),
            label,
        ),
    )[:class_count]
    if len(labels) != class_count:
        raise ValueError(f"only {len(labels)} crop classes satisfy the frozen probe budget")

    def take(partition: str, count: int) -> list[dict[str, Any]]:
        selected = []
        for label in labels:
            ordered = sorted(
                by_partition[partition][label],
                key=lambda record: (record["selection_rank"], record["question_id"]),
            )
            for record in ordered[:count]:
                selected.append({**record, "probe_label": label})
        return selected

    return labels, take("train", train_per_class), take("calibration", calibration_per_class)


@torch.no_grad()
def extract_probe_features(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    standard_embedding: torch.Tensor,
    vocabulary: ConceptVocabulary,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    samples = []
    for record in records:
        rgb = load_rgb(Path(record["image_path"]))
        sample_id = f"visual-probe:{record['question_id']}"
        image = UnifiedAgriSample(
            sample_id=sample_id,
            rgb=rgb,
            sensor_id="PlantExpertVQA-RGB",
            scale_id="plant-closeup",
            pair_id=f"visual-probe:{record['image_sha256']}",
        )
        samples.append(
            OnlineVisionLanguageSample(
                image=image,
                semantics=AgriculturalSemantics(
                    TASK_TO_ID["plant_identification"], "plant identification"
                ),
                text_embedding=standard_embedding,
                question="What plant species is shown?",
                answer=record["probe_label"],
                sample_id=sample_id,
                pair_id=image.pair_id,
                dataset="PlantExpertVQA-R2-Probe",
                task_id=TASK_TO_ID["plant_identification"],
            )
        )
    loader = DataLoader(
        samples,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=OnlineVisionLanguageCollator(vocabulary),
    )
    features: dict[str, list[torch.Tensor]] = {
        "raw_dofa": [],
        "stage1_aligned": [],
        "qformer_pooled": [],
    }
    labels = []
    raw_capture: list[torch.Tensor] = []

    def capture_raw_dofa(_module: torch.nn.Module, _inputs: Any, output: Any) -> None:
        raw_capture.append(output["pooled"].detach())

    handle = model.visual_tokenizer.visual_encoder.register_forward_hook(capture_raw_dofa)
    try:
        for batch_index, online_batch in enumerate(loader):
            online_batch = online_batch.to(device)
            raw_capture.clear()
            language_batch = model.encode_batch(online_batch)
            if len(raw_capture) != 1:
                raise RuntimeError("raw DOFA hook did not capture exactly one RGB forward")
            stage2 = language_batch.stage2
            aligned = (stage2.visual_tokens * stage2.visual_mask[:, :, None]).sum(dim=1)
            aligned = aligned / stage2.visual_mask.sum(dim=1, keepdim=True).clamp_min(1)
            qformer = model.bridge.stage2_model(stage2)["predictions"]["pooled_query"]
            features["raw_dofa"].append(raw_capture[0].float().cpu())
            features["stage1_aligned"].append(aligned.float().cpu())
            features["qformer_pooled"].append(qformer.float().cpu())
            labels.extend(online_batch.answers)
            if (batch_index + 1) % 25 == 0:
                print(f"probe feature batches={batch_index + 1}/{len(loader)}", flush=True)
    finally:
        handle.remove()
    return {
        "features": {name: torch.cat(parts).numpy() for name, parts in features.items()},
        "labels": np.asarray(labels),
    }


def fit_probe(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    calibration_features: np.ndarray,
    calibration_labels: np.ndarray,
    permutation_repeats: int,
    seed: int,
) -> dict[str, Any]:
    def fit(labels: np.ndarray) -> tuple[float, float, float]:
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2_000, class_weight="balanced", random_state=seed),
        )
        classifier.fit(train_features, labels)
        prediction = classifier.predict(calibration_features)
        return (
            float(accuracy_score(calibration_labels, prediction)),
            float(balanced_accuracy_score(calibration_labels, prediction)),
            float(f1_score(calibration_labels, prediction, average="macro")),
        )

    accuracy, balanced_accuracy, macro_f1 = fit(train_labels)
    generator = np.random.default_rng(seed)
    permutation = []
    for _ in range(permutation_repeats):
        shuffled = train_labels.copy()
        generator.shuffle(shuffled)
        perm_accuracy, perm_balanced, perm_f1 = fit(shuffled)
        permutation.append(
            {
                "accuracy": perm_accuracy,
                "balanced_accuracy": perm_balanced,
                "macro_f1": perm_f1,
            }
        )
    permutation_balanced = [item["balanced_accuracy"] for item in permutation]
    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "permutation_repeats": permutation,
        "permutation_balanced_accuracy_mean": float(np.mean(permutation_balanced)),
        "balanced_accuracy_gain_over_permutation": balanced_accuracy
        - float(np.mean(permutation_balanced)),
    }


def locate_failure(
    generation: dict[str, Any], probes: dict[str, Any], thresholds: dict[str, float]
) -> dict[str, Any]:
    raw_gain = probes["raw_dofa"]["balanced_accuracy_gain_over_permutation"]
    aligned_gain = probes["stage1_aligned"]["balanced_accuracy_gain_over_permutation"]
    qformer_gain = probes["qformer_pooled"]["balanced_accuracy_gain_over_permutation"]
    question_only = generation["question_only"]
    shuffled = generation["same_task_shuffled"]
    question_delta = question_only["delta_vs_matched"]
    shuffled_delta = shuffled["delta_vs_matched"]
    min_probe_gain = thresholds["minimum_probe_gain_over_permutation"]
    max_stage_drop = thresholds["maximum_allowed_probe_gain_drop"]
    visual_change = max(
        question_only["prediction_change_rate_vs_matched"],
        shuffled["prediction_change_rate_vs_matched"],
    )
    visual_effect = (
        abs(question_delta["language_loss_increase"])
        >= thresholds["minimum_absolute_loss_effect"]
        or visual_change >= thresholds["minimum_prediction_change_rate"]
    )
    matched_benefit = (
        question_delta["language_loss_increase"] >= thresholds["minimum_beneficial_loss_delta"]
        or question_delta["token_f1_drop"] >= thresholds["minimum_beneficial_token_f1_drop"]
        or shuffled_delta["language_loss_increase"] >= thresholds["minimum_beneficial_loss_delta"]
        or shuffled_delta["token_f1_drop"] >= thresholds["minimum_beneficial_token_f1_drop"]
    )
    if raw_gain < min_probe_gain:
        primary = "DOFA_RGB_DOMAIN_REPRESENTATION_WEAK"
    elif aligned_gain < min_probe_gain or raw_gain - aligned_gain > max_stage_drop:
        primary = "STAGE1_ALIGNMENT_PROJECTOR_BOTTLENECK"
    elif qformer_gain < min_probe_gain or aligned_gain - qformer_gain > max_stage_drop:
        primary = "QFORMER_VISUAL_BRIDGE_BOTTLENECK"
    elif not visual_effect:
        primary = "LANGUAGE_PROJECTION_OR_LLM_IGNORES_VISUAL_QUERIES"
    elif not matched_benefit:
        primary = "VISUAL_SIGNAL_USED_BUT_MISALIGNED_OR_HARMFUL"
    elif generation["matched"]["token_f1"] < thresholds["minimum_acceptable_matched_token_f1"]:
        primary = "VISUAL_PATH_FUNCTIONAL_SUPERVISION_COVERAGE_AND_ANSWER_SCHEMA_WEAK"
    else:
        primary = "NO_DOMINANT_VISUAL_PATH_FAILURE_DETECTED"
    return {
        "primary_localization": primary,
        "raw_dofa_probe_gain": raw_gain,
        "stage1_aligned_probe_gain": aligned_gain,
        "qformer_probe_gain": qformer_gain,
        "visual_intervention_changes_output": visual_effect,
        "matched_image_has_measurable_benefit": matched_benefit,
        "maximum_prediction_change_rate": visual_change,
        "question_only_loss_increase": question_delta["language_loss_increase"],
        "question_only_token_f1_drop": question_delta["token_f1_drop"],
        "same_task_shuffled_loss_increase": shuffled_delta["language_loss_increase"],
        "same_task_shuffled_token_f1_drop": shuffled_delta["token_f1_drop"],
    }


def main() -> None:
    args = parse_args()
    protocol = load_locked_protocol(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    train_manifest, calibration_manifest = load_manifests(args)
    question_ids = {
        record["question_id"]
        for manifest in (train_manifest, calibration_manifest)
        for record in manifest["records"]
    }
    rows = load_source_rows(args.plant_parquet, question_ids)
    generation_records = balanced_generation_records(
        calibration_manifest, protocol["generation_intervention"]["samples_per_task"]
    )
    labels, probe_train, probe_calibration = select_probe_records(
        train_manifest,
        calibration_manifest,
        rows,
        protocol["feature_probe"]["class_count"],
        protocol["feature_probe"]["train_samples_per_class"],
        protocol["feature_probe"]["calibration_samples_per_class"],
    )
    audited_records = generation_records + probe_train + probe_calibration
    for record in {item["question_id"]: item for item in audited_records}.values():
        verify_record(record, rows[record["question_id"]])
    device = torch.device("cuda")
    generation_questions = [
        str(rows[record["question_id"]]["question_text"]).strip()
        for record in generation_records
    ]
    embeddings = encode_qwen_questions(generation_questions, args.qwen_model, device)
    standard_embedding = encode_qwen_questions(
        ["What plant species is shown?"], args.qwen_model, device
    )[0]
    gc.collect()
    torch.cuda.empty_cache()
    model, load_audit = load_model(args, device)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    donors = same_task_derangement(generation_records)
    condition_samples = {
        condition: build_online_samples(
            generation_records, rows, embeddings, condition, donors
        )
        for condition in CONDITIONS[:3]
    }
    generation_results = evaluate_conditions(
        model, condition_samples, vocabulary, device, args.batch_size
    )
    train_probe = extract_probe_features(
        model,
        probe_train,
        standard_embedding,
        vocabulary,
        device,
        args.batch_size,
    )
    calibration_probe = extract_probe_features(
        model,
        probe_calibration,
        standard_embedding,
        vocabulary,
        device,
        args.batch_size,
    )
    probes = {
        feature_name: fit_probe(
            train_probe["features"][feature_name],
            train_probe["labels"],
            calibration_probe["features"][feature_name],
            calibration_probe["labels"],
            protocol["feature_probe"]["permutation_repeats"],
            args.seed,
        )
        for feature_name in train_probe["features"]
    }
    localization = locate_failure(
        generation_results, probes, protocol["decision_thresholds"]
    )
    report = {
        "format_version": 1,
        "scope": "UFT-R2 fresh Plant Calibration visual-path diagnostic",
        "status": "DIAGNOSTIC_ONLY_NOT_CANDIDATE_SELECTION",
        "seed": args.seed,
        "policy": {
            "formal_test_or_holdout_used": False,
            "training_or_parameter_update": False,
            "candidate_or_seed_selection_allowed": False,
            "same_calibration_may_select_future_r2_candidate": True,
            "this_diagnostic_does_not_consume_independent_holdout": True,
        },
        "protocol": {
            "path": str(args.protocol.resolve()),
            "sha256": args.protocol_sha256,
        },
        "inputs": {
            "train_manifest": str(args.train_manifest.resolve()),
            "calibration_manifest": str(args.calibration_manifest.resolve()),
            "u2_checkpoint": str(args.u2_checkpoint.resolve()),
            "model_load": load_audit,
        },
        "generation_intervention": {
            "records": len(generation_records),
            "task_counts": dict(Counter(record["unified_task"] for record in generation_records)),
            "conditions": generation_results,
        },
        "feature_probe": {
            "target": "crop identity",
            "classes": labels,
            "train_samples": len(probe_train),
            "calibration_samples": len(probe_calibration),
            "standardized_question": "What plant species is shown?",
            "results": probes,
        },
        "localization": localization,
        "forward_accounting": {
            "generation_labeled_forwards": len(generation_records) * len(CONDITIONS),
            "generation_decode_forwards": len(generation_records) * len(CONDITIONS),
            "probe_feature_forwards": len(probe_train) + len(probe_calibration),
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(args.output, report)
    concise = {
        "status": report["status"],
        "generation": {
            condition: {
                key: value
                for key, value in metrics.items()
                if key
                in {
                    "mean_language_loss",
                    "token_f1",
                    "rouge_l",
                    "prediction_change_rate_vs_matched",
                    "delta_vs_matched",
                }
            }
            for condition, metrics in generation_results.items()
        },
        "probes": probes,
        "localization": localization,
    }
    print(json.dumps(concise, indent=2), flush=True)


if __name__ == "__main__":
    main()
