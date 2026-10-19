#!/usr/bin/env python3
"""Run the frozen W23 retained evaluator on the AgMMU filtered manifest."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import ImageFile

from agrimoe.data import ConceptVocabulary
from scripts import evaluate_uft_r2s_w23_retained as base
from scripts import run_uft_r2s_w22r_composite_smoke as composite
from scripts.build_uft_r2s_factor_cache import load_final_visual_tokenizer
from scripts.smoke_uft_r2s_w18d_unified_migration import resolve_workspace_path

ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol, audit = base.load_protocol(
        argparse.Namespace(
            protocol=args.protocol,
            protocol_sha256=args.protocol_sha256,
            dataset="agmmu",
            output=args.output,
        )
    )
    manifest_spec = protocol["manifests"]["agmmu"]
    dataset = base.RetainedEvaluationDataset(
        resolve_workspace_path(manifest_spec["path"]),
        expected_manifest_sha256=manifest_spec["sha256"],
        verify_image_hashes=True,
    )
    device = torch.device("cuda")
    qwen_root = resolve_workspace_path(protocol["runtime_inputs"]["qwen_model"]["path"])
    embeddings = base.retained.encode_qwen_questions(
        [sample.question for sample in dataset.samples], qwen_root, device
    )
    gc.collect()
    torch.cuda.empty_cache()
    samples = base.prepare_samples(dataset, embeddings)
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
        base.OnlineVisionLanguageBridge(
            visual, inner, unfrozen_visual_blocks=0, rgb_adapter=adapter
        )
        .to(device)
        .eval()
    )
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    probe, prior = base.build_probe(
        resolve_workspace_path(protocol["parents"]["w23_checkpoint"]["path"]),
        protocol,
        vocabulary,
        device,
    )
    rows = base.run_evaluation(
        samples,
        online,
        probe,
        prior,
        vocabulary,
        device,
        int(protocol["execution"]["batch_size"]),
    )
    natural_tasks = base.task_metrics(rows, "prediction")
    entity_tasks = base.task_metrics(rows, "entity_prediction")
    natural = base.score([row["prediction"] for row in rows], [row["reference"] for row in rows])
    entity = base.score(
        [row["entity_prediction"] for row in rows], [row["reference"] for row in rows]
    )
    natural["macro_task_token_f1"] = float(
        sum(value["token_f1"] for value in natural_tasks.values()) / len(natural_tasks)
    )
    entity["macro_task_token_f1"] = float(
        sum(value["token_f1"] for value in entity_tasks.values()) / len(entity_tasks)
    )
    report = {
        "format_version": 1,
        "scope": "W23 frozen W22G+W22R+entity-probe AgMMU retained formal evaluation",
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
    base.atomic_write_json(args.output, report)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "predictions"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
