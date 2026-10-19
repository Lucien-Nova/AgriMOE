#!/usr/bin/env python3
"""Evaluate frozen output-side entity decoding candidates on R2-Calibration."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.entity_decoding import (
    CropConditionedDiseaseDecoder,
    closed_set_identification_answer,
)
from scripts.evaluate_uft_r2s_c2_confirmation import semantic_scores, text_scores
from scripts.train_evaluate_uft_r2s_factor import shared_dense_only
from scripts.train_uft_r2s_strong_baseline_seed import (
    StrongBaselineDataset,
    build_strong_baseline,
    category_slices,
    load_potential_state,
)


CANDIDATES = (
    "d0_natural",
    "d1_direct_raw",
    "d2_anchored_raw",
    "d3_anchored_crop_prior",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--v4-protocol", type=Path, required=True)
    parser.add_argument("--v4-selection", type=Path, required=True)
    parser.add_argument("--v0-result", type=Path, required=True)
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
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def verify_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite decoding result: {args.output}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("closed-set decoding protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "FROZEN_CALIBRATION_DECODING_SCREEN":
        raise ValueError("protocol does not authorize frozen decoding evaluation")
    if args.batch_size != int(protocol["evaluation"]["batch_size"]):
        raise ValueError("batch size differs from the frozen decoding protocol")
    if args.seed != int(protocol["seed"]):
        raise ValueError("seed differs from the frozen decoding protocol")
    locked = {
        "v4_protocol": args.v4_protocol,
        "v4_selection": args.v4_selection,
        "v0_result": args.v0_result,
        "v0_checkpoint": args.checkpoint,
        "cache": args.cache,
        "r6_run_config": args.r6_run_dir / "run_config.json",
        "r6_checkpoint": args.r6_run_dir / "checkpoint_trainable.pt",
        "u2_checkpoint": args.u2_checkpoint,
        "concept_vocabulary": args.concept_vocabulary,
        "query_config": args.query_config,
        "r5_model_config": args.r5_model_config,
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the frozen decoding protocol")
    for relative, expected in protocol["inputs"]["qwen_model_files"].items():
        if sha256_file(args.qwen_model / relative) != expected:
            raise ValueError(f"Qwen file differs from decoding protocol: {relative}")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"implementation changed after decoding freeze: {relative}")
    v4_protocol = json.loads(args.v4_protocol.read_text())
    selection = json.loads(args.v4_selection.read_text())
    if selection.get("status") != "FACTOR_SCREENING_FAILED":
        raise ValueError("W decoding requires the audited V4 failure state")
    if selection["policy"]["formal_test_or_holdout_forwards"] != 0:
        raise ValueError("V4 selection reports forbidden Test/Holdout access")
    return protocol, v4_protocol


def build_prior(
    payload: dict[str, Any],
    vocabulary: ConceptVocabulary,
    protocol: dict[str, Any],
) -> CropConditionedDiseaseDecoder:
    pairs = []
    for index in payload["partitions"]["train"]:
        record = payload["records"][index]
        crop, disease = record["crop"], record["disease"]
        if crop in {"", "unknown", "nan"} or disease in {"", "unknown", "nan"}:
            continue
        pairs.append((crop, disease))
    return CropConditionedDiseaseDecoder(
        vocabulary.categories["crop"],
        vocabulary.categories["disease"],
        pairs,
        smoothing=float(protocol["decoding"]["prior_smoothing"]),
        prior_strength=float(protocol["decoding"]["prior_strength"]),
    )


def score_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    per_task = {}
    for task in sorted({row["task"] for row in rows}):
        selected = [row for row in rows if row["task"] == task]
        per_task[task] = {
            "sample_count": len(selected),
            **text_scores(
                [row["prediction"] for row in selected],
                [row["reference"] for row in selected],
            ),
        }
    aggregate = text_scores(
        [row["prediction"] for row in rows],
        [row["reference"] for row in rows],
    )
    return {
        "sample_count": len(rows),
        **aggregate,
        "macro_task_token_f1": float(
            np.mean([metrics["token_f1"] for metrics in per_task.values()])
        ),
        "macro_task_rouge_l": float(
            np.mean([metrics["rouge_l"] for metrics in per_task.values()])
        ),
        "identification_token_f1_mean": 0.5
        * (
            per_task["plant_identification"]["token_f1"]
            + per_task["disease_identification"]["token_f1"]
        ),
        "semantic_diagnostics": semantic_scores(rows),
        "per_task": per_task,
        "predictions": rows,
    }


def select_candidate(
    candidate_scores: dict[str, dict[str, Any]], protocol: dict[str, Any]
) -> dict[str, Any]:
    control = candidate_scores["d0_natural"]
    control_entity = 0.5 * (
        control["semantic_diagnostics"]["plant_expected_label_mention_rate"]
        + control["semantic_diagnostics"]["disease_expected_label_mention_rate"]
    )
    comparisons = {}
    eligible = []
    thresholds = protocol["selection"]
    for candidate in CANDIDATES[1:]:
        observed = candidate_scores[candidate]
        entity = 0.5 * (
            observed["semantic_diagnostics"]["plant_expected_label_mention_rate"]
            + observed["semantic_diagnostics"]["disease_expected_label_mention_rate"]
        )
        checks = {
            "minimum_entity_mention_gain": entity - control_entity
            >= float(thresholds["minimum_entity_mention_gain_vs_d0"]),
            "minimum_identification_f1_gain": observed[
                "identification_token_f1_mean"
            ]
            - control["identification_token_f1_mean"]
            >= float(thresholds["minimum_identification_f1_gain_vs_d0"]),
            "maximum_macro_f1_drop": observed["macro_task_token_f1"]
            >= control["macro_task_token_f1"]
            - float(thresholds["maximum_macro_task_token_f1_drop_vs_d0"]),
            "minimum_non_empty_rate": observed["non_empty_rate"]
            >= float(thresholds["minimum_non_empty_rate"]),
        }
        comparisons[candidate] = {
            "entity_mention_mean": entity,
            "deltas_vs_d0": {
                "entity_mention_mean": entity - control_entity,
                "identification_token_f1_mean": observed[
                    "identification_token_f1_mean"
                ]
                - control["identification_token_f1_mean"],
                "macro_task_token_f1": observed["macro_task_token_f1"]
                - control["macro_task_token_f1"],
            },
            "checks": checks,
        }
        if all(checks.values()):
            eligible.append(candidate)

    def ranking(candidate: str) -> tuple[float, ...]:
        scores = candidate_scores[candidate]
        diagnostics = scores["semantic_diagnostics"]
        entity = 0.5 * (
            diagnostics["plant_expected_label_mention_rate"]
            + diagnostics["disease_expected_label_mention_rate"]
        )
        return (
            -entity,
            -scores["identification_token_f1_mean"],
            -scores["macro_task_token_f1"],
        )

    winner = min(eligible, key=ranking) if eligible else None
    return {
        "status": "DECODING_SCREEN_PASSED" if winner else "DECODING_SCREEN_FAILED",
        "control": "d0_natural",
        "winner": winner,
        "eligible_candidates": eligible,
        "comparisons": comparisons,
        "policy": {
            "parameter_updates": 0,
            "formal_test_or_holdout_forwards": 0,
            "multi_seed_authorized": False,
            "winner_authorized_for_entity_head_training": winner is not None,
        },
    }


def main() -> None:
    args = parse_args()
    protocol, v4_protocol = verify_protocol(args)
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    bridge, model_audit = build_strong_baseline(args, v4_protocol, device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_potential_state(bridge, checkpoint["model_state"])
    bridge.to(device).requires_grad_(False).eval()
    payload = load_private_mmap_cache(args.cache)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    prior = build_prior(payload, vocabulary, protocol)
    slices = category_slices(vocabulary)
    calibration_indices = list(payload["partitions"]["calibration"])
    if len(calibration_indices) != int(protocol["evaluation"]["samples"]):
        raise ValueError("Calibration sample count differs from decoding protocol")
    loader = DataLoader(
        StrongBaselineDataset(payload, calibration_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    candidate_rows: dict[str, list[dict[str, Any]]] = {
        candidate: [] for candidate in CANDIDATES
    }
    raw_entity_counts = defaultdict(int)
    conditional_entity_counts = defaultdict(int)
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predictions = bridge.stage2_model(batch.stage2)["predictions"]
            logits = predictions["concept_logits"].float()
            crop_logits = logits[:, slices["crop"]]
            disease_logits = logits[:, slices["disease"]]
            raw_crop = crop_logits.argmax(dim=-1)
            raw_disease = disease_logits.argmax(dim=-1)
            conditional_disease = prior.predict(crop_logits, disease_logits)
            with shared_dense_only(bridge):
                natural_answers = bridge.generate(
                    batch, max_new_tokens=int(protocol["evaluation"]["max_new_tokens"])
                )
            start = batch_index * args.batch_size
            selected_indices = calibration_indices[start : start + len(natural_answers)]
            for local_index, (record_index, natural_answer) in enumerate(
                zip(selected_indices, natural_answers)
            ):
                record = payload["records"][record_index]
                crop_term = vocabulary.categories["crop"][int(raw_crop[local_index])]
                disease_term = vocabulary.categories["disease"][
                    int(raw_disease[local_index])
                ]
                conditional_term = vocabulary.categories["disease"][
                    int(conditional_disease[local_index])
                ]
                raw_entity_counts[f"crop:{crop_term}"] += 1
                raw_entity_counts[f"disease:{disease_term}"] += 1
                conditional_entity_counts[f"disease:{conditional_term}"] += 1
                base = {
                    "sample_id": record["sample_id"],
                    "dataset": record["dataset"],
                    "task": record["task"],
                    "crop": record["crop"],
                    "disease": record["disease"],
                    "reference": record["answer"],
                }
                candidate_rows["d0_natural"].append(
                    {**base, "prediction": natural_answer}
                )
                candidate_rows["d1_direct_raw"].append(
                    {
                        **base,
                        "prediction": closed_set_identification_answer(
                            record["task"],
                            crop_term,
                            disease_term,
                            natural_answer,
                            preserve_disease_explanation=False,
                        ),
                    }
                )
                candidate_rows["d2_anchored_raw"].append(
                    {
                        **base,
                        "prediction": closed_set_identification_answer(
                            record["task"],
                            crop_term,
                            disease_term,
                            natural_answer,
                            preserve_disease_explanation=True,
                        ),
                    }
                )
                candidate_rows["d3_anchored_crop_prior"].append(
                    {
                        **base,
                        "prediction": closed_set_identification_answer(
                            record["task"],
                            crop_term,
                            conditional_term,
                            natural_answer,
                            preserve_disease_explanation=True,
                        ),
                    }
                )
            if (batch_index + 1) % 25 == 0:
                print(
                    f"frozen decoding batches={batch_index + 1}/{len(loader)}",
                    flush=True,
                )
    scores = {
        candidate: score_rows(rows) for candidate, rows in candidate_rows.items()
    }
    selection = select_candidate(scores, protocol)
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S frozen closed-set entity decoding screen",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "seed": seed,
        "model": model_audit,
        "checkpoint": {
            "path": str(args.checkpoint.resolve()),
            "sha256": sha256_file(args.checkpoint),
            "parameter_updates": 0,
        },
        "decoding_audit": {
            "candidates": list(CANDIDATES),
            "train_only_prior_observations": prior.observed_pairs,
            "prior_smoothing": float(protocol["decoding"]["prior_smoothing"]),
            "prior_strength": float(protocol["decoding"]["prior_strength"]),
            "raw_prediction_histogram": dict(sorted(raw_entity_counts.items())),
            "conditional_prediction_histogram": dict(
                sorted(conditional_entity_counts.items())
            ),
            "target_labels_used_for_decoding": False,
        },
        "candidate_scores": scores,
        "selection": selection,
    }
    atomic_write_json(args.output, report)
    compact = {
        candidate: {
            "macro_task_token_f1": result["macro_task_token_f1"],
            "identification_token_f1_mean": result[
                "identification_token_f1_mean"
            ],
            "non_empty_rate": result["non_empty_rate"],
            **result["semantic_diagnostics"],
        }
        for candidate, result in scores.items()
    }
    print(json.dumps({"scores": compact, "selection": selection}, indent=2))


if __name__ == "__main__":
    main()
