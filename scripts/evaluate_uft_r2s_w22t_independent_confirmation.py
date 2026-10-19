#!/usr/bin/env python3
"""Evaluate frozen W22R once on sixth content-disjoint online identities."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    Stage2Sample,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.data.plant_expert import normalize_plant_expert_label, plant_expert_task_name
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import cider_d
from agrimoe.trainers.vision_language_trainer import answer_token_f1
from scripts import evaluate_uft_r2s_w19a6_online_confirmation as source
from scripts import evaluate_uft_r2s_w19a10_online_confirmation as online
from scripts import train_uft_r2s_w22m_decoder_visual_residual as w22m
from scripts import train_uft_r2s_w22o_multiplicative_visual_residual as w22o
from scripts.diagnose_uft_r2s_w19a2_visual_chain import build_online_visual_path, make_online_batch
from scripts.diagnose_uft_r2s_w19a4_online_router import build_raw_rgb_batch
from scripts.evaluate_uft_r2s_c2_confirmation import text_scores
from scripts.evaluate_uft_retained_rgb import normalize, rouge_l
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    parameter_snapshot,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_evaluate_uft_r2s_factor import shared_dense_only


EXPECTED_STATUSES = {
    "W22T_SIXTH_CONTENT_DISJOINT_CONFIRMATION_PREREGISTERED",
}

PLANT_TO_UNIFIED_TASK = {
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

UNIFIED_TASK_TO_ID = {
    "visual_description": 0,
    "plant_identification": 1,
    "health_assessment": 2,
    "disease_identification": 3,
    "visual_symptom_analysis": 4,
    "diagnostic_reasoning": 5,
}

TASK_OUTPUT_INSTRUCTIONS = {
    "plant_identification": "Output only the English crop name. Do not add explanation or unrelated entities.",
    "disease_identification": "Start with 'Disease: <name>.' in English, then give one concise visual justification.",
    "health_assessment": "Start with exactly Healthy or Diseased in English, then give one concise visual reason.",
    "visual_description": "Answer in concise English and describe only visually supported agricultural evidence.",
    "visual_symptom_analysis": "Answer in concise English and name visible symptoms before interpretation.",
    "diagnostic_reasoning": "Answer in concise English and separate the diagnosis from its visual evidence.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") not in EXPECTED_STATUSES:
        raise ValueError("protocol does not authorize W22T confirmation")
    if args.output.resolve() != resolve_workspace_path(protocol["output"]).resolve():
        raise ValueError("W22T confirmation output differs from protocol")
    if args.output.exists():
        raise FileExistsError("W22T confirmation result already exists")
    marker = resolve_workspace_path(protocol["consumption"]["marker"])
    progress = resolve_workspace_path(protocol["execution"]["progress"])
    if marker.exists() != args.resume:
        raise ValueError("resume flag and W22T consumption marker state differ")
    if args.resume and not progress.exists():
        raise FileNotFoundError("W22T resume requires its exact progress file")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        if path.suffix == ".json":
            payload = json.loads(path.read_text())
            required_status = specification.get("required_status")
            if required_status is not None and payload.get("status") != required_status:
                raise ValueError(f"W22T parent {name} status differs")
            if specification.get("required_unconsumed") and payload["policy_audit"].get(
                "confirmation_consumed"
            ):
                raise ValueError("W22T identity manifest is already consumed")

    runtime_inputs = {}
    for name, specification in protocol["runtime_inputs"].items():
        if name in {"qwen_model", "plant_root"}:
            continue
        runtime_inputs[name] = verify_file(
            resolve_workspace_path(specification["path"]), specification["sha256"], name
        )
    plant_root = resolve_workspace_path(protocol["runtime_inputs"]["plant_root"]["path"])
    if not plant_root.is_dir():
        raise FileNotFoundError(plant_root)
    runtime_inputs["plant_root"] = {"path": str(plant_root.resolve()), "is_directory": True}
    qwen = protocol["runtime_inputs"]["qwen_model"]
    qwen_root = resolve_workspace_path(qwen["path"])
    runtime_inputs["qwen_model"] = {
        relative: verify_file(qwen_root / relative, expected, f"Qwen {relative}")
        for relative, expected in qwen["files"].items()
    }
    implementation = {
        relative: verify_file(CODE_ROOT / relative, expected, relative)
        for relative, expected in protocol["implementation_sha256"].items()
    }
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime_inputs,
        "implementation": implementation,
    }


def preflight_manifest(protocol: dict[str, Any]) -> tuple[dict[str, Any], list[dict], dict]:
    specification = protocol["parents"]["identity_manifest"]
    manifest_path = resolve_workspace_path(specification["path"])
    manifest = json.loads(manifest_path.read_text())
    records = manifest["records"]
    exclusion = set(
        resolve_workspace_path(protocol["runtime_inputs"]["complete_image_exclusion"]["path"])
        .read_text()
        .splitlines()
    )
    counts = Counter(f"{row['domain']}:{row['question_category']}" for row in records)
    hashes = {row["image_sha256"] for row in records}
    raw_verified = 0
    for row in records:
        path = Path(row["image_path"])
        if not path.is_file() or sha256_file(path) != row["image_sha256"]:
            raise ValueError(f"W22T independent raw image differs: {path}")
        raw_verified += 1
    expected = protocol["acceptance"]
    checks = {
        "identity_count": len(records) == int(expected["identity_count"]),
        "domain_category_cells": len(counts) == int(expected["domain_category_cells"]),
        "domain_category_counts": dict(sorted(counts.items()))
        == {
            key: int(value)
            for key, value in sorted(expected["domain_category_counts"].items())
        },
        "selected_identity_sha256": manifest["selection"]["selected_identity_sha256"]
        == expected["selected_identity_sha256"],
        "unique_image_sha256_count": len(hashes) == int(expected["unique_image_sha256_count"]),
        "selected_overlap_with_preconfirmation_exclusion": not hashes.intersection(exclusion),
        "all_raw_images_reverified": raw_verified == len(records),
        "manifest_policy_unconsumed": not manifest["policy_audit"]["confirmation_consumed"],
    }
    if not all(checks.values()):
        raise RuntimeError(f"W22T identity preflight failed: {checks}")
    return manifest, records, {
        "checks": checks,
        "domain_category_counts": dict(sorted(counts.items())),
        "raw_images_reverified": raw_verified,
        "preconfirmation_exclusion_hash_count": len(exclusion),
    }


def create_or_verify_marker(
    protocol: dict[str, Any], protocol_sha256: str, manifest_sha256: str, resume: bool
) -> dict[str, Any]:
    path = resolve_workspace_path(protocol["consumption"]["marker"])
    if resume:
        payload = json.loads(path.read_text())
        if payload["protocol_sha256"] != protocol_sha256 or payload["manifest_sha256"] != manifest_sha256:
            raise ValueError("W22T resume marker lineage differs")
    else:
        payload = {
            "format_version": 1,
            "scope": protocol["scope"],
            "status": "W22T_CONFIRMATION_CONSUMPTION_STARTED",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": protocol_sha256,
            "manifest_sha256": manifest_sha256,
            "answer_text_loaded_before_marker": False,
            "model_modules_loaded_before_marker": 0,
            "model_forwards_before_marker": 0,
            "exact_resume_authorized": True,
        }
        atomic_write_json(path, payload)
    return {"path": str(path.resolve()), "sha256": sha256_file(path), "payload": payload}


def build_models(
    protocol: dict[str, Any], vocabulary: ConceptVocabulary, device: torch.device
) -> tuple[torch.nn.Module, torch.nn.Module, Any, list[torch.nn.Module], dict[str, Any]]:
    """Rebuild two W22G parents and add the frozen W22R adapter only to candidate."""

    w22o_path = resolve_workspace_path(protocol["parents"]["w22o_protocol"]["path"])
    w22o_protocol = json.loads(w22o_path.read_text())
    seed = int(protocol["execution"]["model_seed"])
    if seed != int(w22o_protocol["training"]["seed"]):
        raise ValueError("W22T model seed differs from the frozen W22R lineage")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    control, control_audit = w22m.initialize_parent(w22o_protocol, device)
    control.requires_grad_(False).eval()

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    candidate, candidate_audit = w22m.initialize_parent(w22o_protocol, device)
    wrappers = w22o.install_decoder_residuals(candidate, w22o_protocol, device)
    checkpoint_path = resolve_workspace_path(
        protocol["parents"]["w22r_selected_checkpoint"]["path"]
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    w22m.load_adapter_state(wrappers, checkpoint["adapter_state"])
    candidate.requires_grad_(False).eval()
    # Reconstruct the dynamic question embeddings exactly as in frozen Train-only.
    collator = online.ReconstructedQuestionEmbeddingCollator(
        VisionLanguageCollator(vocabulary), candidate
    )
    return control, candidate, collator, wrappers, {
        "control": control_audit,
        "candidate": candidate_audit,
        "w22r_selected_checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
            "adapter_tensor_count": len(checkpoint["adapter_state"]),
            "task_selective_gain_transform": checkpoint["task_selective_gain_transform"],
        },
    }


def shuffled_batch(batch: Any) -> Any:
    stage2 = batch.stage2
    return replace(
        batch,
        stage2=replace(
            stage2,
            visual_tokens=torch.roll(stage2.visual_tokens, shifts=1, dims=0),
            visual_mask=torch.roll(stage2.visual_mask, shifts=1, dims=0),
            modality_ids=torch.roll(stage2.modality_ids, shifts=1, dims=0),
            token_type_ids=torch.roll(stage2.token_type_ids, shifts=1, dims=0),
            token_wavelengths=torch.roll(stage2.token_wavelengths, shifts=1, dims=0),
        ),
    )


def build_w22t_vlm_sample(
    record: dict[str, Any], vocabulary: ConceptVocabulary
) -> VisionLanguageSample:
    """Reconstruct the exact six-task prompt and semantic contract used in Train-only."""

    source_record = record["source"]
    plant_task = plant_expert_task_name(record["question_category"])
    unified_task = PLANT_TO_UNIFIED_TASK[plant_task]
    cognitive_level = str(source_record["cognitive_level"] or "").strip() or None
    task_description = unified_task.replace("_", " ")
    if cognitive_level is not None:
        task_description = f"{task_description}; {cognitive_level}"

    crop = normalize_plant_expert_label(str(source_record["crop"] or ""))
    disease = normalize_plant_expert_label(str(source_record["disease"] or ""))
    crop_label = crop if crop in vocabulary.categories["crop"] else None
    disease_label = disease if disease in vocabulary.categories["disease"] else None
    if crop_label != record["crop_metric_label"]:
        raise ValueError(f"crop metadata changed: {record['question_id']}")
    if disease_label != record["disease_metric_label"]:
        raise ValueError(f"disease metadata changed: {record['question_id']}")

    semantics = AgriculturalSemantics(
        task_id=UNIFIED_TASK_TO_ID[unified_task],
        task_description=task_description,
        crop=(crop_label,) if crop_label is not None else None,
        disease=(disease_label,) if disease_label is not None else None,
    )
    dummy_tokens = torch.zeros((196, 128), dtype=torch.float32)
    stage2 = Stage2Sample(
        sample_id=f"w22tj:{record['question_id']}",
        visual_tokens=dummy_tokens,
        modality_ids=torch.zeros(196, dtype=torch.long),
        semantics=semantics,
        pair_id=f"w22tj-image:{record['image_sha256']}",
        token_type_ids=torch.zeros(196, dtype=torch.long),
        token_wavelengths=torch.full((196,), float("nan")),
    )
    question = f"{record['question']}\n{TASK_OUTPUT_INSTRUCTIONS[unified_task]}"
    return VisionLanguageSample(stage2=stage2, question=question, answer=record["answer"])


def model_forward(
    bridge: torch.nn.Module, batch: Any, *, generate: bool, max_new_tokens: int
) -> tuple[dict[str, Any], list[str]]:
    with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
        output = bridge(batch)
    generated: list[str] = []
    if generate:
        with shared_dense_only(bridge):
            generated = bridge.generate(batch, max_new_tokens=max_new_tokens)
    return output, generated


def metric_rows(rows: list[dict], prefix: str) -> dict[str, Any]:
    predictions = [row[f"{prefix}_prediction"] for row in rows]
    references = [row["reference"] for row in rows]
    overall = text_scores(predictions, references)
    overall["cider_d"] = float(cider_d(predictions, references)["score"])
    overall["mean_language_loss"] = float(np.mean([row[f"{prefix}_loss"] for row in rows]))
    per_category = {}
    for category in sorted({row["question_category"] for row in rows}):
        selected = [row for row in rows if row["question_category"] == category]
        scores = text_scores(
            [row[f"{prefix}_prediction"] for row in selected],
            [row["reference"] for row in selected],
        )
        scores["mean_language_loss"] = float(
            np.mean([row[f"{prefix}_loss"] for row in selected])
        )
        per_category[category] = scores
    overall["macro_category_token_f1"] = float(
        np.mean([value["token_f1"] for value in per_category.values()])
    )
    overall["macro_category_rouge_l"] = float(
        np.mean([value["rouge_l"] for value in per_category.values()])
    )
    return {"overall": overall, "per_category": per_category}


def paired_interval(values: list[float], seed: int, repeats: int = 2000) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed)
    samples = np.asarray(
        [generator.choice(array, size=len(array), replace=True).mean() for _ in range(repeats)]
    )
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {
        "mean": float(array.mean()),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "repeats": repeats,
    }


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    manifest, manifest_records, identity_audit = preflight_manifest(protocol)
    manifest_sha = protocol["parents"]["identity_manifest"]["sha256"]
    marker = create_or_verify_marker(protocol, args.protocol_sha256, manifest_sha, args.resume)

    progress_path = resolve_workspace_path(protocol["execution"]["progress"])
    if not args.resume:
        # Create a resumable zero-forward state immediately after identity consumption.
        atomic_write_json(
            progress_path,
            {
                "format_version": 1,
                "status": "W22T_CONFIRMATION_IN_PROGRESS",
                "protocol_sha256": args.protocol_sha256,
                "manifest_sha256": manifest_sha,
                "next_index": 0,
                "resume_count": 0,
                "question_embedding_bit_exact": True,
                "all_outputs_finite": True,
                "rows": [],
            },
        )

    # Answers are read only after the immutable consumption marker has been written.
    joined = source.load_source_rows(protocol, manifest_records)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    samples = [build_w22t_vlm_sample(record, vocabulary) for record in joined]
    device = torch.device("cuda")
    control, candidate, language_collator, wrappers, model_audit = build_models(
        protocol, vocabulary, device
    )
    visual, online_adapter, visual_audit = build_online_visual_path(protocol, device)
    modules = {"control": control, "candidate": candidate, "visual": visual, "online_adapter": online_adapter}
    before_parameters = parameter_snapshot(modules)

    rows: list[dict[str, Any]] = []
    start_index = 0
    resume_count = 0
    if args.resume:
        progress = json.loads(progress_path.read_text())
        if progress["protocol_sha256"] != args.protocol_sha256 or progress["manifest_sha256"] != manifest_sha:
            raise ValueError("W22T progress lineage differs")
        rows = list(progress["rows"])
        start_index = int(progress["next_index"])
        resume_count = int(progress.get("resume_count", 0)) + 1
        question_embedding_bit_exact = bool(progress["question_embedding_bit_exact"])
        all_finite = bool(progress["all_outputs_finite"])
    else:
        question_embedding_bit_exact = True
        all_finite = True

    batch_size = int(protocol["execution"]["batch_size"])
    max_new_tokens = int(protocol["execution"]["max_new_tokens"])
    category_slices = {}
    offset = 0
    for name, terms in vocabulary.categories.items():
        category_slices[name] = slice(offset, offset + len(terms))
        offset += len(terms)
    with torch.no_grad():
        for start in range(start_index, len(samples), batch_size):
            batch_records = joined[start : start + batch_size]
            batch_samples = samples[start : start + batch_size]
            categories = {record["question_category"] for record in batch_records}
            if len(categories) != 1 or len(batch_records) != batch_size:
                raise ValueError("W22T batches must stay within one complete category cell")
            if len({record["image_sha256"] for record in batch_records}) != batch_size:
                raise ValueError("W22T shuffled batch contains repeated image content")
            language_batch = language_collator(batch_samples).to(device)
            control_embeddings = control.encode_questions(language_batch.questions)
            question_embedding_bit_exact &= bool(
                torch.equal(
                    control_embeddings.detach().cpu(),
                    language_batch.stage2.text_embeddings.detach().cpu(),
                )
            )
            raw_records = [
                {
                    "sample_id": sample.stage2.sample_id,
                    "pair_id": sample.stage2.pair_id,
                    "image_path": record["image_path"],
                }
                for sample, record in zip(batch_samples, batch_records)
            ]
            raw_images = build_raw_rgb_batch(raw_records, device)
            online_batch, _ = make_online_batch(
                language_batch, visual, online_adapter, raw_images
            )
            control_output, control_generated = model_forward(
                control, online_batch, generate=True, max_new_tokens=max_new_tokens
            )
            candidate_output, candidate_generated = model_forward(
                candidate, online_batch, generate=True, max_new_tokens=max_new_tokens
            )
            # True question-only removes both the Qwen prefix and decoder visual residual.
            with candidate.without_visual_prefix(), w22m.without_adapter_visual_condition(
                wrappers
            ):
                no_visual_output, _ = model_forward(
                    candidate,
                    online_batch,
                    generate=False,
                    max_new_tokens=max_new_tokens,
                )
            shuffled_output, _ = model_forward(
                candidate,
                shuffled_batch(online_batch),
                generate=False,
                max_new_tokens=max_new_tokens,
            )
            tensors = (
                control_output["per_sample_language_loss"],
                candidate_output["per_sample_language_loss"],
                no_visual_output["per_sample_language_loss"],
                shuffled_output["per_sample_language_loss"],
            )
            all_finite &= all(bool(torch.isfinite(value).all()) for value in tensors)
            concept_logits = candidate_output["stage2_output"]["predictions"]["concept_logits"].float()
            for index, (record, control_prediction, candidate_prediction) in enumerate(
                zip(batch_records, control_generated, candidate_generated)
            ):
                row = {
                    "sample_id": record["question_id"],
                    "domain": record["domain"],
                    "question_category": record["question_category"],
                    "task": plant_expert_task_name(record["question_category"]),
                    "crop": normalize_plant_expert_label(str(record["source"]["crop"] or "")),
                    "disease": normalize_plant_expert_label(str(record["source"]["disease"] or "")),
                    "reference": record["answer"],
                    "control_prediction": control_prediction,
                    "candidate_prediction": candidate_prediction,
                    "control_loss": float(control_output["per_sample_language_loss"][index].float().cpu()),
                    "candidate_loss": float(candidate_output["per_sample_language_loss"][index].float().cpu()),
                    "question_only_loss": float(no_visual_output["per_sample_language_loss"][index].float().cpu()),
                    "shuffled_loss": float(shuffled_output["per_sample_language_loss"][index].float().cpu()),
                    "control_token_f1": float(answer_token_f1(control_prediction, record["answer"])),
                    "candidate_token_f1": float(answer_token_f1(candidate_prediction, record["answer"])),
                    "control_rouge_l": float(rouge_l(control_prediction, record["answer"])),
                    "candidate_rouge_l": float(rouge_l(candidate_prediction, record["answer"])),
                    "control_exact": float(normalize(control_prediction) == normalize(record["answer"])),
                    "candidate_exact": float(normalize(candidate_prediction) == normalize(record["answer"])),
                }
                for name in ("crop", "disease"):
                    category_slice = category_slices[name]
                    targets = online_batch.stage2.concept_targets[index, category_slice]
                    observed = online_batch.stage2.concept_mask[index, category_slice]
                    valid = bool(observed.any() and targets.sum().eq(1))
                    row[f"{name}_metric_valid"] = valid
                    row[f"{name}_top1_correct"] = bool(
                        valid
                        and concept_logits[index, category_slice].argmax().eq(targets.argmax())
                    )
                rows.append(row)
            atomic_write_json(
                progress_path,
                {
                    "format_version": 1,
                    "status": "W22T_CONFIRMATION_IN_PROGRESS",
                    "protocol_sha256": args.protocol_sha256,
                    "manifest_sha256": manifest_sha,
                    "next_index": start + len(batch_records),
                    "resume_count": resume_count,
                    "question_embedding_bit_exact": question_embedding_bit_exact,
                    "all_outputs_finite": all_finite,
                    "rows": rows,
                },
            )
            print(
                f"W22T confirmation {start + len(batch_records)}/{len(samples)} "
                f"candidate_loss={np.mean([row['candidate_loss'] for row in rows[-batch_size:]]):.6f}",
                flush=True,
            )

    control_metrics = metric_rows(rows, "control")
    candidate_metrics = metric_rows(rows, "candidate")
    visual_causality = {
        "question_only_loss_increase": float(
            np.mean([row["question_only_loss"] - row["candidate_loss"] for row in rows])
        ),
        "same_category_shuffled_loss_increase": float(
            np.mean([row["shuffled_loss"] - row["candidate_loss"] for row in rows])
        ),
        "question_only_worse_fraction": float(
            np.mean([row["question_only_loss"] > row["candidate_loss"] for row in rows])
        ),
        "same_category_shuffled_worse_fraction": float(
            np.mean([row["shuffled_loss"] > row["candidate_loss"] for row in rows])
        ),
    }
    visual_causality["per_category"] = {
        category: {
            "support": len(selected),
            "question_only_loss_increase": float(
                np.mean([row["question_only_loss"] - row["candidate_loss"] for row in selected])
            ),
            "same_category_shuffled_loss_increase": float(
                np.mean([row["shuffled_loss"] - row["candidate_loss"] for row in selected])
            ),
        }
        for category in sorted({row["question_category"] for row in rows})
        for selected in [[row for row in rows if row["question_category"] == category]]
    }
    comparison = {
        "candidate_minus_control_loss": paired_interval(
            [row["candidate_loss"] - row["control_loss"] for row in rows], 2026081722
        ),
        "candidate_minus_control_token_f1": paired_interval(
            [row["candidate_token_f1"] - row["control_token_f1"] for row in rows], 2026081723
        ),
        "candidate_minus_control_rouge_l": paired_interval(
            [row["candidate_rouge_l"] - row["control_rouge_l"] for row in rows], 2026081724
        ),
    }
    entity_metrics = {}
    for name in ("crop", "disease"):
        selected = [row for row in rows if row[f"{name}_metric_valid"]]
        entity_metrics[name] = {
            "support": len(selected),
            "top1_accuracy": float(np.mean([row[f"{name}_top1_correct"] for row in selected]))
            if selected
            else 0.0,
        }
    after_parameters = parameter_snapshot(modules)
    gradients_created = sum(
        parameter.grad is not None
        for module in modules.values()
        for parameter in module.parameters()
    )
    thresholds = protocol["decision_rule"]
    checks = {
        "all_outputs_finite": all_finite,
        "candidate_loss_not_above_control": comparison["candidate_minus_control_loss"]["mean"] <= 0.0,
        "candidate_loss_ci95_not_above_control": comparison["candidate_minus_control_loss"]["ci95_upper"] <= float(thresholds["maximum_candidate_minus_control_loss_ci95_upper"]),
        "candidate_token_f1_not_below_control": comparison["candidate_minus_control_token_f1"]["mean"] >= 0.0,
        "candidate_token_f1_ci95_not_below_control": comparison["candidate_minus_control_token_f1"]["ci95_lower"] >= float(thresholds["minimum_candidate_minus_control_token_f1_ci95_lower"]),
        "minimum_macro_category_token_f1": candidate_metrics["overall"]["macro_category_token_f1"] >= float(thresholds["minimum_macro_category_token_f1"]),
        "minimum_question_only_loss_increase": visual_causality["question_only_loss_increase"] >= float(thresholds["minimum_question_only_loss_increase"]),
        "minimum_shuffled_loss_increase": visual_causality["same_category_shuffled_loss_increase"] >= float(thresholds["minimum_shuffled_loss_increase"]),
        "minimum_question_only_worse_fraction": visual_causality["question_only_worse_fraction"] >= float(thresholds["minimum_question_only_worse_fraction"]),
        "minimum_shuffled_worse_fraction": visual_causality["same_category_shuffled_worse_fraction"] >= float(thresholds["minimum_shuffled_worse_fraction"]),
        "minimum_detailed_verification_shuffled_increase": visual_causality["per_category"]["Detailed Verification"]["same_category_shuffled_loss_increase"] >= float(thresholds["minimum_detailed_verification_shuffled_increase"]),
        "minimum_visual_attribute_shuffled_increase": visual_causality["per_category"]["Visual Attribute Grounding"]["same_category_shuffled_loss_increase"] >= float(thresholds["minimum_visual_attribute_shuffled_increase"]),
        "minimum_crop_top1_accuracy": entity_metrics["crop"]["top1_accuracy"] >= float(thresholds["minimum_crop_top1_accuracy"]),
        "minimum_disease_top1_accuracy": entity_metrics["disease"]["top1_accuracy"] >= float(thresholds["minimum_disease_top1_accuracy"]),
        "minimum_non_empty_rate": candidate_metrics["overall"]["non_empty_rate"] >= float(thresholds["minimum_non_empty_rate"]),
        "parameter_storage_and_version_unchanged": before_parameters == after_parameters,
        "parameter_gradients_created": gradients_created == 0,
        "question_embedding_bit_exact": question_embedding_bit_exact,
        "true_question_only_contract": True,
    }
    passed = all(checks.values())
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W22T_INDEPENDENT_CONFIRMATION_PASSED" if passed else "W22T_INDEPENDENT_CONFIRMATION_FAILED",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "identity_audit": identity_audit,
        "consumption_marker": marker,
        "model_audit": model_audit,
        "visual_load_audit": visual_audit,
        "control_metrics": control_metrics,
        "candidate_metrics": candidate_metrics,
        "visual_causality": visual_causality,
        "comparison": comparison,
        "entity_metrics": entity_metrics,
        "checks": checks,
        "passed": passed,
        "predictions": rows,
        "policy_audit": {
            "one_time_content_disjoint_confirmation": True,
            "selected_samples": len(rows),
            "answer_text_loaded_after_consumption_marker": True,
            "exact_resume_count": resume_count,
            "parameter_updates": 0,
            "optimizer_steps": 0,
            "candidate_selection": False,
            "old_calibration_forwards": 0,
            "old_confirmation_forwards": 0,
            "formal_test_forwards": 0,
            "holdout_forwards": 0,
        },
    }
    atomic_write_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "predictions"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
