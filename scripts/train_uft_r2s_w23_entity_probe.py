#!/usr/bin/env python3
"""Train a frozen-visual entity probe on W22R Development data.

The W22R language model is never updated.  The probe only replaces the entity
surface form for the two identification tasks; all other generated answers and
all visual-causality measurements remain those of the frozen composite model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.entity_decoding import (
    CropConditionedDiseaseDecoder,
    closed_set_identification_answer,
)
from agrimoe.models.language.entity_probe import EntityProbe
from scripts import run_uft_r2s_w22r_composite_smoke as composite
from scripts.smoke_uft_r2s_w18d_unified_migration import resolve_workspace_path
from scripts.train_evaluate_uft_r2s_factor import same_task_donors

EXPECTED_STATUS = "W23_ENTITY_PROBE_DEVELOPMENT_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "development"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def verify(path: Path, expected: str, label: str) -> dict[str, str]:
    resolved = path.resolve()
    observed = sha256_file(resolved)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected}")
    return {"path": str(resolved), "sha256": observed}


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed_protocol_sha = sha256_file(protocol_path)
    if observed_protocol_sha != args.protocol_sha256:
        raise ValueError("W23 protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W23")
    output_key = "smoke_output_dir" if args.mode == "smoke" else "formal_development_output_dir"
    expected_output = resolve_workspace_path(protocol["execution"][output_key])
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W23 output differs from the preregistered path")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W23 output: {args.output_dir}")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed_protocol_sha},
        "parents": {},
        "runtime_inputs": {},
    }
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        audit["parents"][name] = verify(path, specification["sha256"], name)
    for name, specification in protocol["runtime_inputs"].items():
        path = resolve_workspace_path(specification["path"])
        audit["runtime_inputs"][name] = verify(path, specification["sha256"], name)
    implementation = protocol["implementation_sha256"]
    if any(value == "registered_after_implementation" for value in implementation.values()):
        raise ValueError("W23 implementation SHA must be frozen before execution")
    audit["implementation"] = {
        relative: verify(resolve_workspace_path(relative), expected, relative)
        for relative, expected in implementation.items()
    }
    w22o_path = resolve_workspace_path(protocol["parents"]["w22o_protocol"]["path"])
    w22o_protocol = json.loads(w22o_path.read_text())
    if w22o_protocol.get("status") != "W22O_MULTIPLICATIVE_DECODER_VISUAL_RESIDUAL_PREREGISTERED":
        raise ValueError("W22O parent status differs")
    if (
        w22o_protocol["parents"]["w22g_checkpoint"]["sha256"]
        != protocol["parents"]["w22g_checkpoint"]["sha256"]
    ):
        raise ValueError("W22G checkpoint is not the W22O parent")
    return protocol, {"audit": audit, "w22o_protocol": w22o_protocol}


def visual_statistics(payload: dict[str, Any], indices: list[int]) -> torch.Tensor:
    tokens = payload["visual_tokens"][indices].float()
    masks = payload["visual_mask"][indices].bool()
    count = masks.sum(dim=1, keepdim=True).clamp_min(1).float().unsqueeze(-1)
    weights = masks.unsqueeze(-1).float()
    mean = (tokens * weights).sum(dim=1) / count.squeeze(1)
    centered = (tokens - mean[:, None, :]) * weights
    std = (centered.square().sum(dim=1) / count.squeeze(1)).sqrt()
    maximum = tokens.masked_fill(~masks.unsqueeze(-1), float("-inf")).amax(dim=1)
    maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    return torch.cat((mean, std, maximum), dim=-1)


class DualEntityProbe(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        crop_classes: int,
        disease_classes: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.crop = EntityProbe(feature_dim, crop_classes, hidden_dim=hidden_dim, dropout=dropout)
        self.disease = EntityProbe(
            feature_dim, disease_classes, hidden_dim=hidden_dim, dropout=dropout
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.crop(features), self.disease(features)


def target_tensor(
    payload: dict[str, Any], indices: list[int], vocabulary: ConceptVocabulary, field: str
) -> torch.Tensor:
    lookup = {term: position for position, term in enumerate(vocabulary.categories[field])}
    values = []
    for index in indices:
        value = payload["records"][index][field]
        values.append(lookup.get(value, -1))
    return torch.tensor(values, dtype=torch.long)


def train_probe(
    payload: dict[str, Any], vocabulary: ConceptVocabulary, protocol: dict[str, Any], seed: int
) -> tuple[DualEntityProbe, dict[str, Any]]:
    train_indices = list(payload["partitions"][protocol["data"]["train_partition"]])
    features = visual_statistics(payload, train_indices)
    crop_targets = target_tensor(payload, train_indices, vocabulary, "crop")
    disease_targets = target_tensor(payload, train_indices, vocabulary, "disease")
    settings = protocol["training"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    probe = DualEntityProbe(
        features.shape[1],
        len(vocabulary.categories["crop"]),
        len(vocabulary.categories["disease"]),
        int(settings["hidden_dim"]),
        float(settings["dropout"]),
    )
    optimizer = torch.optim.AdamW(
        probe.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    batch_size = int(settings["batch_size"])
    generator = torch.Generator().manual_seed(seed)
    losses: list[float] = []
    probe.train()
    for epoch in range(int(settings["epochs"])):
        order = torch.randperm(len(features), generator=generator)
        for start in range(0, len(order), batch_size):
            selected = order[start : start + batch_size]
            crop_logits, disease_logits = probe(features[selected])
            crop_valid = crop_targets[selected] >= 0
            disease_valid = disease_targets[selected] >= 0
            loss = crop_logits.sum() * 0.0 + disease_logits.sum() * 0.0
            if crop_valid.any():
                loss = loss + F.cross_entropy(
                    crop_logits[crop_valid], crop_targets[selected][crop_valid]
                )
            if disease_valid.any():
                loss = loss + F.cross_entropy(
                    disease_logits[disease_valid], disease_targets[selected][disease_valid]
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), float(settings["max_grad_norm"]))
            optimizer.step()
            losses.append(float(loss.detach()))
    if not losses or not np.isfinite(losses).all():
        raise RuntimeError("W23 entity probe produced non-finite training losses")
    return probe.eval(), {
        "train_records": len(train_indices),
        "epochs": int(settings["epochs"]),
        "optimizer_steps": len(losses),
        "mean_loss": float(np.mean(losses)),
        "feature_dim": int(features.shape[1]),
        "train_answer_text_used": False,
    }


def metric_report(rows: list[dict[str, Any]], prediction_key: str) -> dict[str, Any]:
    from scripts.evaluate_uft_r2s_c2_confirmation import text_scores

    per_task: dict[str, dict[str, Any]] = {}
    for task in sorted({row["task"] for row in rows}):
        selected = [row for row in rows if row["task"] == task]
        per_task[task] = {
            "sample_count": len(selected),
            **text_scores(
                [row[prediction_key] for row in selected], [row["reference"] for row in selected]
            ),
        }
    overall = text_scores([row[prediction_key] for row in rows], [row["reference"] for row in rows])
    overall["macro_task_token_f1"] = float(
        np.mean([value["token_f1"] for value in per_task.values()])
    )
    overall["macro_task_rouge_l"] = float(
        np.mean([value["rouge_l"] for value in per_task.values()])
    )
    identification = [
        row for row in rows if row["task"] in {"plant_identification", "disease_identification"}
    ]
    overall["identification_token_f1_mean"] = float(
        np.mean(
            [
                per_task[task]["token_f1"]
                for task in ("plant_identification", "disease_identification")
            ]
        )
    )
    overall["semantic_diagnostics"] = {
        "plant_expected_label_mention_rate": float(
            np.mean(
                [
                    row["crop"] in row[prediction_key].lower()
                    for row in rows
                    if row["task"] == "plant_identification"
                ]
            )
        ),
        "disease_expected_label_mention_rate": float(
            np.mean(
                [
                    row["disease"] in row[prediction_key].lower()
                    for row in rows
                    if row["task"] == "disease_identification"
                ]
            )
        ),
    }
    return {"overall": overall, "per_task": per_task, "identification_count": len(identification)}


def evaluate_generation(
    payload: dict[str, Any],
    vocabulary: ConceptVocabulary,
    protocol: dict[str, Any],
    bridge: torch.nn.Module,
    wrappers: list[torch.nn.Module],
    device: torch.device,
    mode: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    partition = protocol["data"]["development_partition"]
    all_indices = list(payload["partitions"][partition])
    if mode == "smoke":
        per_task = int(protocol["execution"]["smoke_records_per_task"])
        grouped: dict[str, list[int]] = {}
        for index in all_indices:
            grouped.setdefault(payload["records"][index]["task"], []).append(index)
        indices = [index for task in sorted(grouped) for index in sorted(grouped[task])[:per_task]]
    else:
        indices = all_indices
    donors = same_task_donors(payload, indices)
    batch_size = 4
    loaders = {
        condition: composite.condition_loader(
            payload, indices, donors, vocabulary, condition, batch_size
        )
        for condition in composite.CONDITIONS
    }
    rows: list[dict[str, Any]] = []
    for batches in zip(*(loaders[condition] for condition in composite.CONDITIONS)):
        outputs = {
            condition: composite.forward_condition(bridge, wrappers, batch, device, condition, 64)
            for condition, batch in zip(composite.CONDITIONS, batches)
        }
        matched_losses, predictions = outputs["matched"]
        for offset, index in enumerate(indices[len(rows) : len(rows) + len(predictions)]):
            record = payload["records"][index]
            rows.append(
                {
                    "sample_id": record["sample_id"],
                    "task": record["task"],
                    "crop": record["crop"],
                    "disease": record["disease"],
                    "prediction": predictions[offset],
                    "reference": record["answer"],
                    "matched_loss": float(matched_losses[offset]),
                    "question_only_loss": float(outputs["question_only"][0][offset]),
                    "same_task_shuffled_loss": float(outputs["same_task_shuffled"][0][offset]),
                    "blank_loss": float(outputs["blank"][0][offset]),
                }
            )
    if len(rows) != len(indices):
        raise RuntimeError("W23 generation lost Development identities")
    return rows, {
        "partition": partition,
        "sample_count": len(rows),
        "baseline_metrics": metric_report(rows, "prediction"),
        "causal": {
            "question_only_loss_increase": float(
                np.mean([row["question_only_loss"] - row["matched_loss"] for row in rows])
            ),
            "same_task_shuffled_loss_increase": float(
                np.mean([row["same_task_shuffled_loss"] - row["matched_loss"] for row in rows])
            ),
            "blank_loss_increase": float(
                np.mean([row["blank_loss"] - row["matched_loss"] for row in rows])
            ),
        },
    }


def main() -> None:
    args = parse_args()
    protocol, lineage = load_protocol(args)
    payload = load_private_mmap_cache(
        resolve_workspace_path(protocol["runtime_inputs"]["expanded_cache"]["path"])
    )
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    probe, training = train_probe(payload, vocabulary, protocol, int(protocol["training"]["seed"]))
    device = torch.device("cuda")
    bridge, wrappers, model_audit = composite.build_composite_model(
        lineage["w22o_protocol"],
        resolve_workspace_path(protocol["parents"]["w22r_checkpoint"]["path"]),
        device,
    )
    rows, generation = evaluate_generation(
        payload, vocabulary, protocol, bridge, wrappers, device, args.mode
    )
    dev_indices = list(payload["partitions"][protocol["data"]["development_partition"]])
    if args.mode == "smoke":
        grouped: dict[str, list[int]] = {}
        for index in dev_indices:
            grouped.setdefault(payload["records"][index]["task"], []).append(index)
        dev_indices = [
            index
            for task in sorted(grouped)
            for index in sorted(grouped[task])[
                : int(protocol["execution"]["smoke_records_per_task"])
            ]
        ]
    features = visual_statistics(payload, dev_indices)
    with torch.no_grad():
        crop_logits, disease_logits = probe(features)
        train_indices = list(payload["partitions"][protocol["data"]["train_partition"]])
        pairs = [
            (payload["records"][index]["crop"], payload["records"][index]["disease"])
            for index in train_indices
            if payload["records"][index]["crop"] in vocabulary.categories["crop"]
            and payload["records"][index]["disease"] in vocabulary.categories["disease"]
        ]
        prior = CropConditionedDiseaseDecoder(
            vocabulary.categories["crop"],
            vocabulary.categories["disease"],
            pairs,
            smoothing=float(protocol["training"]["prior_smoothing"]),
            prior_strength=float(protocol["training"]["prior_strength"]),
        )
        disease_predictions = prior.predict(crop_logits, disease_logits)
        crop_predictions = crop_logits.argmax(dim=-1)
    crop_terms = vocabulary.categories["crop"]
    disease_terms = vocabulary.categories["disease"]
    for row, crop_index, disease_index in zip(
        rows, crop_predictions.tolist(), disease_predictions.tolist()
    ):
        row["probe_crop"] = crop_terms[crop_index]
        row["probe_disease"] = disease_terms[disease_index]
        row["entity_prediction"] = closed_set_identification_answer(
            row["task"],
            row["probe_crop"],
            row["probe_disease"],
            row["prediction"],
            preserve_disease_explanation=bool(protocol["decoding"]["preserve_disease_explanation"]),
        )
    entity_metrics = metric_report(rows, "entity_prediction")
    causal = generation["causal"]
    selection = protocol["selection"]
    checks = {
        "strictly_above_frozen_baseline": entity_metrics["overall"]["macro_task_token_f1"]
        > float(selection["baseline_macro_task_token_f1"]),
        "minimum_identification_token_f1": entity_metrics["overall"]["identification_token_f1_mean"]
        >= float(selection["minimum_identification_token_f1"]),
        "minimum_non_empty_rate": entity_metrics["overall"]["non_empty_rate"]
        >= float(selection["minimum_non_empty_rate"]),
        "minimum_question_only_loss_increase": causal["question_only_loss_increase"]
        >= float(selection["minimum_question_only_loss_increase"]),
        "minimum_same_task_shuffled_loss_increase": causal["same_task_shuffled_loss_increase"]
        >= float(selection["minimum_same_task_shuffled_loss_increase"]),
        "minimum_blank_loss_increase": causal["blank_loss_increase"]
        >= float(selection["minimum_blank_loss_increase"]),
        "all_outputs_finite": all(
            np.isfinite(row[key])
            for row in rows
            for key in (
                "matched_loss",
                "question_only_loss",
                "same_task_shuffled_loss",
                "blank_loss",
            )
        ),
    }
    args.output_dir.mkdir(parents=True)
    checkpoint_path = args.output_dir / "entity_probe.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": protocol["scope"],
            "protocol_sha256": args.protocol_sha256,
            "model_state": probe.state_dict(),
            "feature_formula": protocol["data"]["feature_formula"],
        },
    )
    status = (
        "W23_ENTITY_PROBE_DEVELOPMENT_PASSED"
        if all(checks.values())
        else "W23_ENTITY_PROBE_DEVELOPMENT_FAILED"
    )
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "mode": args.mode,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "lineage_audit": lineage["audit"],
        "model_audit": model_audit,
        "probe_training": training,
        "generation": generation,
        "entity_metrics": entity_metrics,
        "checks": checks,
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "policy_audit": {
            "formal_test_forwards": 0,
            "holdout_forwards": 0,
            "qwen_parameter_updates": 0,
            "vision_parameter_updates": 0,
            "probe_answer_text_used": False,
        },
        "predictions": rows,
    }
    atomic_write_json(args.output_dir / "result.json", report)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "predictions"},
            indent=2,
            ensure_ascii=False,
        )
    )
    if status != "W23_ENTITY_PROBE_DEVELOPMENT_PASSED":
        raise RuntimeError("W23 entity-probe Development gates failed")


if __name__ == "__main__":
    main()
