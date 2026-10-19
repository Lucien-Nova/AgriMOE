#!/usr/bin/env python3
"""Evaluate the frozen W22G/W22R/W23 candidate on one retained manifest.

This evaluator is deliberately separate from the earlier UFT final evaluator:
it loads the frozen composite runner and applies only the W23 closed-set entity
surface on the two identification tasks.  It never trains, selects a seed, or
changes a retained manifest.
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, OnlineVisionLanguageCollator
from agrimoe.data.formal import RetainedEvaluationDataset
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.entity_decoding import (
    CropConditionedDiseaseDecoder,
    closed_set_identification_answer,
)
from agrimoe.models.language.online_bridge import OnlineVisionLanguageBridge
from scripts import evaluate_uft_retained_rgb as retained
from scripts import run_uft_r2s_w22r_composite_smoke as composite
from scripts.build_uft_r2s_factor_cache import load_final_visual_tokenizer
from scripts.smoke_uft_r2s_w18d_unified_migration import resolve_workspace_path
from scripts.train_uft_r2s_strong_baseline_seed import TASK_OUTPUT_INSTRUCTIONS
from scripts.train_uft_r2s_w23_entity_probe import (
    DualEntityProbe,
    visual_statistics,
)

EXPECTED_STATUS = "W23_FORMAL_RETAINED_EVALUATION_PREREGISTERED"
TASK_BY_ID = {index: task for task, index in retained.TASK_TO_ID.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--dataset", choices=("cddm", "plantexpertvqa"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def verify(path: Path, expected: str, label: str) -> dict[str, str]:
    resolved = path.resolve()
    observed = sha256_file(resolved)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected}")
    return {"path": str(resolved), "sha256": observed}


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("W23 formal protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W23 formal evaluation")
    output_path = resolve_workspace_path(protocol["execution"]["outputs"][args.dataset])
    if args.output.resolve() != output_path.resolve():
        raise ValueError("W23 formal output differs from the frozen protocol")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite formal output: {args.output}")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha},
        "parents": {},
        "runtime_inputs": {},
        "implementation": {},
    }
    for name, specification in protocol["parents"].items():
        audit["parents"][name] = verify(
            resolve_workspace_path(specification["path"]), specification["sha256"], name
        )
    for name, specification in protocol["runtime_inputs"].items():
        if name == "qwen_model":
            root = resolve_workspace_path(specification["path"])
            audit["runtime_inputs"][name] = {
                relative: verify(root / relative, expected, f"Qwen {relative}")
                for relative, expected in specification["files"].items()
            }
        else:
            audit["runtime_inputs"][name] = verify(
                resolve_workspace_path(specification["path"]), specification["sha256"], name
            )
    for relative, expected in protocol["implementation_sha256"].items():
        audit["implementation"][relative] = verify(
            resolve_workspace_path(relative), expected, relative
        )
    manifest = protocol["manifests"][args.dataset]
    if manifest["path"] != protocol["execution"]["manifest_paths"][args.dataset]:
        raise ValueError("manifest path is not the frozen dataset path")
    return protocol, audit


def build_probe(
    checkpoint: Path, protocol: dict[str, Any], vocabulary: ConceptVocabulary, device: torch.device
) -> tuple[DualEntityProbe, CropConditionedDiseaseDecoder]:
    settings = protocol["probe"]
    probe = DualEntityProbe(
        feature_dim=int(settings["feature_dim"]),
        crop_classes=len(vocabulary.categories["crop"]),
        disease_classes=len(vocabulary.categories["disease"]),
        hidden_dim=int(settings["hidden_dim"]),
        dropout=0.0,
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("protocol_sha256") != protocol["parents"]["w23_protocol"]["sha256"]:
        raise ValueError("W23 probe checkpoint does not descend from the frozen protocol")
    probe.load_state_dict(payload["model_state"], strict=True)
    probe.to(device).eval()

    cache = torch.load(
        resolve_workspace_path(protocol["runtime_inputs"]["expanded_cache"]["path"]),
        map_location="cpu",
        weights_only=False,
    )
    pairs = [
        (cache["records"][index]["crop"], cache["records"][index]["disease"])
        for index in cache["partitions"]["train"]
        if cache["records"][index]["crop"] in vocabulary.categories["crop"]
        and cache["records"][index]["disease"] in vocabulary.categories["disease"]
    ]
    prior = CropConditionedDiseaseDecoder(
        vocabulary.categories["crop"],
        vocabulary.categories["disease"],
        pairs,
        smoothing=float(settings["prior_smoothing"]),
        prior_strength=float(settings["prior_strength"]),
    )
    return probe, prior


def prepare_samples(dataset: RetainedEvaluationDataset, embeddings: torch.Tensor) -> list[Any]:
    samples = retained.build_samples(dataset, embeddings)
    return [
        replace(
            sample,
            question=(
                f"{sample.question}\n"
                f"{TASK_OUTPUT_INSTRUCTIONS[TASK_BY_ID[int(sample.semantics.task_id)]]}"
            ),
        )
        for sample in samples
    ]


def score(predictions: list[str], references: list[str]) -> dict[str, float]:
    return retained.metrics(predictions, references)


def task_metrics(rows: list[dict[str, Any]], prediction_key: str) -> dict[str, dict[str, float]]:
    result = {}
    for task in sorted({row["task"] for row in rows}):
        selected = [row for row in rows if row["task"] == task]
        result[task] = {
            "sample_count": len(selected),
            **score(
                [row[prediction_key] for row in selected],
                [row["reference"] for row in selected],
            ),
        }
    return result


def run_evaluation(
    samples: list[Any],
    online: OnlineVisionLanguageBridge,
    probe: DualEntityProbe,
    prior: CropConditionedDiseaseDecoder,
    vocabulary: ConceptVocabulary,
    device: torch.device,
    batch_size: int,
) -> list[dict[str, Any]]:
    loader = DataLoader(
        samples,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=OnlineVisionLanguageCollator(vocabulary),
    )
    rows = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            stage2_batch = online.encode_batch(batch)
            with (
                composite.shared_dense_only(online.bridge),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                output = online.bridge(stage2_batch)
                natural = online.bridge.generate(stage2_batch, max_new_tokens=64)
            features = visual_statistics(
                {
                    "visual_tokens": stage2_batch.stage2.visual_tokens,
                    "visual_mask": stage2_batch.stage2.visual_mask,
                },
                list(range(len(natural))),
            )
            crop_logits, disease_logits = probe(features)
            disease_indices = prior.predict(crop_logits, disease_logits).tolist()
            crop_indices = crop_logits.argmax(dim=-1).tolist()
            for offset, natural_answer in enumerate(natural):
                task = TASK_BY_ID[int(batch.semantics.task_ids[offset])]
                entity_answer = closed_set_identification_answer(
                    task,
                    vocabulary.categories["crop"][crop_indices[offset]],
                    vocabulary.categories["disease"][disease_indices[offset]],
                    natural_answer,
                    preserve_disease_explanation=True,
                )
                rows.append(
                    {
                        "sample_id": batch.sample_ids[offset],
                        "dataset": samples[len(rows)].dataset,
                        "task": task,
                        "prediction": natural_answer,
                        "entity_prediction": entity_answer,
                        "reference": batch.answers[offset],
                        "matched_loss": float(output["per_sample_language_loss"][offset].cpu()),
                        "probe_crop": vocabulary.categories["crop"][crop_indices[offset]],
                        "probe_disease": vocabulary.categories["disease"][disease_indices[offset]],
                    }
                )
    if len(rows) != len(samples):
        raise RuntimeError("formal evaluation lost retained sample identities")
    return rows


def main() -> None:
    args = parse_args()
    protocol, audit = load_protocol(args)
    manifest_spec = protocol["manifests"][args.dataset]
    dataset = RetainedEvaluationDataset(
        resolve_workspace_path(manifest_spec["path"]),
        expected_manifest_sha256=manifest_spec["sha256"],
        verify_image_hashes=True,
    )
    device = torch.device("cuda")
    qwen_root = resolve_workspace_path(protocol["runtime_inputs"]["qwen_model"]["path"])
    embeddings = retained.encode_qwen_questions(
        [sample.question for sample in dataset.samples], qwen_root, device
    )
    gc.collect()
    torch.cuda.empty_cache()
    samples = prepare_samples(dataset, embeddings)
    w22o_protocol = json.loads(
        resolve_workspace_path(protocol["parents"]["w22o_protocol"]["path"]).read_text()
    )
    inner, wrappers, model_audit = composite.build_composite_model(
        w22o_protocol,
        resolve_workspace_path(protocol["parents"]["w22r_checkpoint"]["path"]),
        device,
    )
    visual_args = SimpleNamespace(
        stage1_checkpoint=resolve_workspace_path(
            protocol["runtime_inputs"]["stage1_checkpoint"]["path"]
        ),
        dofa_checkpoint=resolve_workspace_path(
            protocol["runtime_inputs"]["dofa_checkpoint"]["path"]
        ),
        dofa_source_root=resolve_workspace_path("DOFA"),
        u2_checkpoint=resolve_workspace_path(protocol["runtime_inputs"]["u2_checkpoint"]["path"]),
        r6_run_dir=resolve_workspace_path(
            protocol["runtime_inputs"]["r6_run_config"]["path"]
        ).parent,
    )
    visual, adapter, visual_audit = load_final_visual_tokenizer(visual_args, device)
    online = (
        OnlineVisionLanguageBridge(visual, inner, unfrozen_visual_blocks=0, rgb_adapter=adapter)
        .to(device)
        .eval()
    )
    probe, prior = build_probe(
        resolve_workspace_path(protocol["parents"]["w23_checkpoint"]["path"]),
        protocol,
        ConceptVocabulary.load(
            resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
        ),
        device,
    )
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    rows = run_evaluation(
        samples, online, probe, prior, vocabulary, device, int(protocol["execution"]["batch_size"])
    )
    natural_tasks = task_metrics(rows, "prediction")
    entity_tasks = task_metrics(rows, "entity_prediction")
    natural = score([row["prediction"] for row in rows], [row["reference"] for row in rows])
    entity = score([row["entity_prediction"] for row in rows], [row["reference"] for row in rows])
    natural["macro_task_token_f1"] = float(
        np.mean([value["token_f1"] for value in natural_tasks.values()])
    )
    entity["macro_task_token_f1"] = float(
        np.mean([value["token_f1"] for value in entity_tasks.values()])
    )
    report = {
        "format_version": 1,
        "scope": "W23 frozen W22G+W22R+entity-probe retained formal evaluation",
        "status": "W23_FORMAL_RETAINED_COMPLETED",
        "dataset": dataset.samples[0].dataset,
        "split": dataset.samples[0].split,
        "sample_count": len(rows),
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "manifest": manifest_spec,
        "audit": audit,
        "model_audit": model_audit,
        "visual_audit": visual_audit,
        "metrics": {
            "natural": {**natural, "per_task": natural_tasks},
            "entity": {**entity, "per_task": entity_tasks},
        },
        "policy_audit": {
            "optimizer_steps": 0,
            "qwen_parameter_updates": 0,
            "vision_parameter_updates": 0,
            "formal_test_forwards": len(rows) * 2,
            "holdout_forwards": 0,
        },
        "predictions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(
        json.dumps({key: value for key, value in report.items() if key != "predictions"}, indent=2)
    )


if __name__ == "__main__":
    main()
