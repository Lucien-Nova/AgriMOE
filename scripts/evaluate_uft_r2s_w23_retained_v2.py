#!/usr/bin/env python3
"""Answer-mode-correct W23 retained evaluator.

This is a new protocol path.  The earlier W23 evaluator remains immutable as a
historical engineering forward, while this runner uses the source-resolved
answer mode for both prompting and scoring.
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
from agrimoe.evaluation.formal_vlm import build_formal_prompt, score_prediction_rows
from agrimoe.models.language.entity_decoding import (
    CropConditionedDiseaseDecoder,
    closed_set_identification_answer,
)
from agrimoe.models.language.online_bridge import OnlineVisionLanguageBridge
from scripts import evaluate_uft_retained_rgb as retained
from scripts import run_uft_r2s_w22r_composite_smoke as composite
from scripts.build_uft_r2s_factor_cache import load_final_visual_tokenizer
from scripts.evaluate_uft_r2s_w23_retained import (
    TASK_BY_ID,
    build_probe,
    verify,
)
from scripts.smoke_uft_r2s_w18d_unified_migration import resolve_workspace_path
from scripts.train_uft_r2s_w23_entity_probe import DualEntityProbe, visual_statistics

EXPECTED_STATUS = "W23_FORMAL_RETAINED_ANSWER_MODE_V2_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument(
        "--dataset",
        choices=(
            "cddm",
            "plantexpertvqa",
            "earthvqa",
            "agmmu",
            "agmmu_decodable",
            "agromind_ar",
            "agromind_as",
            "agromind_bd",
            "agromind_co",
            "agromind_ctr",
            "agromind_gsr",
            "agromind_oc",
            "agromind_pdd",
            "agromind_pl",
            "agromind_sc_visual",
            "agromind_sl",
            "agromind_sr",
            "agromind_vpr",
        ),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("W23 answer-mode protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize answer-mode-correct evaluation")
    base_spec = protocol["base_protocol"]
    base_path = resolve_workspace_path(base_spec["path"])
    if sha256_file(base_path) != base_spec["sha256"]:
        raise ValueError("base W23 protocol SHA-256 mismatch")
    base_protocol = json.loads(base_path.read_text())
    # The model lineage and runtime inputs are inherited from the already
    # frozen W23 composition protocol; only the answer contract and outputs are
    # revised here.
    protocol["parents"] = base_protocol["parents"]
    protocol["runtime_inputs"] = base_protocol["runtime_inputs"]
    if args.dataset not in protocol["manifests"]:
        raise ValueError(f"dataset is absent from the frozen protocol: {args.dataset}")
    output_path = resolve_workspace_path(protocol["execution"]["outputs"][args.dataset])
    if args.output.resolve() != output_path.resolve():
        raise ValueError("formal output differs from the frozen protocol")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite formal output: {args.output}")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha},
        "base_protocol": {"path": str(base_path.resolve()), "sha256": base_spec["sha256"]},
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
    audit_spec = protocol["answer_protocol_audit"]
    audit["answer_protocol_audit"] = verify(
        resolve_workspace_path(audit_spec["path"]), audit_spec["sha256"], "answer protocol audit"
    )
    manifest = protocol["manifests"][args.dataset]
    if manifest["path"] != protocol["execution"]["manifest_paths"][args.dataset]:
        raise ValueError("manifest path is not the frozen dataset path")
    return protocol, audit


def formal_samples(
    dataset: RetainedEvaluationDataset, embeddings: torch.Tensor
) -> list[Any]:
    """Apply the registered answer contract without using the reference answer."""

    samples = retained.build_samples(dataset, embeddings)
    adjusted = []
    for sample, source in zip(samples, dataset.samples):
        layout = None
        if len(source.image_paths) > 1:
            if len(source.image_labels) != len(source.image_paths):
                raise ValueError(f"retained image labels are missing: {source.sample_id}")
            layout = "Images are provided in this order: " + ", ".join(source.image_labels) + "."
        prompt = build_formal_prompt(
            source.question,
            answer_mode=source.answer_mode,
            options=source.options,
            valid_letters=source.valid_letters,
            image_layout=layout,
        )
        adjusted.append(replace(sample, question=prompt.user))
    return adjusted


def _mode_rows(
    rows: list[dict[str, Any]], key: str
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["answer_mode"], []).append({**row, "prediction": row[key]})
    return {
        mode: score_prediction_rows(selected)
        for mode, selected in sorted(grouped.items())
    }


def run_evaluation(
    samples: list[Any],
    sources: list[Any],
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
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            stage2_batch = online.encode_batch(batch)
            with (
                composite.shared_dense_only(online.bridge),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                output = online.bridge(stage2_batch)
                natural = online.bridge.generate(stage2_batch, max_new_tokens=96)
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
                source = sources[len(rows)]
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
                        "sample_id": source.sample_id,
                        "question_id": source.question_id,
                        "dataset": source.dataset,
                        "split": source.split,
                        "task_category": source.task_category,
                        "task": task,
                        "question": source.question,
                        "prediction": natural_answer,
                        "entity_prediction": entity_answer,
                        "reference": source.answer,
                        "answer_mode": source.answer_mode,
                        "options": list(source.options),
                        "valid_letters": list(source.valid_letters),
                        "image_labels": list(source.image_labels),
                        "matched_loss": float(output["per_sample_language_loss"][offset].cpu()),
                        "probe_crop": vocabulary.categories["crop"][crop_indices[offset]],
                        "probe_disease": vocabulary.categories["disease"][disease_indices[offset]],
                    }
                )
    if len(rows) != len(sources):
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
    if len(dataset) != int(manifest_spec["sample_count"]):
        raise ValueError("retained sample count differs from the frozen protocol")
    device = torch.device("cuda")
    qwen_root = resolve_workspace_path(protocol["runtime_inputs"]["qwen_model"]["path"])
    embeddings = retained.encode_qwen_questions(
        [sample.question for sample in dataset.samples], qwen_root, device
    )
    gc.collect()
    torch.cuda.empty_cache()
    samples = formal_samples(dataset, embeddings)
    w22o_protocol = json.loads(
        resolve_workspace_path(protocol["parents"]["w22o_protocol"]["path"]).read_text()
    )
    inner, _, model_audit = composite.build_composite_model(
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
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    probe, prior = build_probe(
        resolve_workspace_path(protocol["parents"]["w23_checkpoint"]["path"]),
        protocol,
        vocabulary,
        device,
    )
    rows = run_evaluation(
        samples,
        dataset.samples,
        online,
        probe,
        prior,
        vocabulary,
        device,
        int(protocol["execution"]["batch_size"]),
    )
    natural = score_prediction_rows(rows)
    entity_rows = [{**row, "prediction": row["entity_prediction"]} for row in rows]
    entity = score_prediction_rows(entity_rows)
    report = {
        "format_version": 2,
        "scope": "W23 frozen composite answer-mode-correct retained formal evaluation",
        "status": "W23_FORMAL_ANSWER_MODE_V2_COMPLETED",
        "evaluation_role": protocol["evaluation_contract"][args.dataset],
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
            "natural": {**natural, "by_answer_mode": _mode_rows(rows, "prediction")},
            "entity": {**entity, "by_answer_mode": _mode_rows(rows, "entity_prediction")},
        },
        "mean_matched_loss": float(np.mean([row["matched_loss"] for row in rows])),
        "policy_audit": {
            "optimizer_steps": 0,
            "qwen_parameter_updates": 0,
            "vision_parameter_updates": 0,
            "formal_test_forwards": len(rows) * 2,
            "holdout_forwards": 0,
        },
        "predictions": rows,
    }
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "predictions"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
