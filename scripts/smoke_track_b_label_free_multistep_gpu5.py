#!/usr/bin/env python3
"""Bounded multi-step Train-fit-only smoke for the label-free Query fork."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from agrimoe.data.stage4_cache import sha256_file
from scripts.audit_track_b_train_only_factors import (
    GPU5_UUID,
    ROOT,
    build_visual_samples,
    checked,
    write_json,
)
from scripts.smoke_track_b_label_free_query_gpu5 import fork_query

STATUS = "TRACK_B_LABEL_FREE_MULTISTEP_SMOKE_REGISTERED"


def select_fit_rows(rows: list[dict], count: int) -> list[dict]:
    """Round-robin public categories without consulting answers."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("split") != "train":
            raise ValueError("Non-Train record in fit manifest")
        groups[row["source_category"]].append(row)
    if len(groups) != 9 or count <= 0:
        raise ValueError("Expected nine categories and a positive smoke size")
    selected = []
    while len(selected) < count:
        for category in sorted(groups):
            if len(selected) == count:
                break
            if not groups[category]:
                raise ValueError("Insufficient fit images for round-robin selection")
            selected.append(groups[category].pop(0))
    if len({row["image_sha256"] for row in selected}) != count:
        raise ValueError("Duplicate image content in smoke selection")
    return selected


def trainable_parameters(model):
    """Return the only parameters admitted to the proposed pilot optimizer."""
    generator = model.stage2_model.query_model.dynamic_generator
    gate = generator.condition_scales["text"]
    projection = generator.condition_projections["text"]
    allowed = {id(gate), id(projection.weight), id(projection.bias)}
    model.requires_grad_(False)
    for parameter in (gate, projection.weight, projection.bias):
        parameter.requires_grad_(True)
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if len(names) != 3 or {id(p) for p in model.parameters() if p.requires_grad} != allowed:
        raise RuntimeError(f"Unexpected trainable parameter set: {names}")
    return gate, projection, names


def smoke(config: dict) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU5_UUID:
        raise PermissionError("Only registered physical GPU5 may run this smoke")

    from argparse import Namespace

    import torch

    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from agrimoe.evaluation.formal_vlm import build_formal_prompt
    from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss
    from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
    from scripts.evaluate_agrimoe_track_b_calibration import _load_frozen_model

    output = ROOT / config["output"]
    if output.exists():
        raise FileExistsError(output)
    split = ROOT / config["split_dir"]
    manifest = json.loads(checked(config["split_manifest"]).read_text())
    if (
        manifest.get("status") != "TRAIN_ONLY_FIT_VALIDATION_FROZEN"
        or manifest.get("selected_prior_image_overlap") != 0
        or manifest.get("test_forwards") != 0
    ):
        raise PermissionError("Train-only split identity is not valid")
    public_path = split / "fit_public.json"
    references_path = split / "fit_references.json"
    validation_path = split / "validation_public.json"
    for path, key in (
        (public_path, "fit_public_sha256"),
        (references_path, "fit_references_sha256"),
        (validation_path, "validation_public_sha256"),
    ):
        if sha256_file(path) != manifest[key]:
            raise ValueError(f"Frozen split file changed: {path}")
    public = json.loads(public_path.read_text())["records"]
    val_hashes = {r["image_sha256"] for r in json.loads(validation_path.read_text())["records"]}
    rows = select_fit_rows(public, config["sample_count"])
    if val_hashes.intersection(r["image_sha256"] for r in rows):
        raise ValueError("Smoke selection overlaps Train-validation")
    references = {
        row["sample_id"]: row["answer"]
        for row in json.loads(references_path.read_text())["records"]
    }
    if len(references) != manifest["fit_count"] or any(
        r["sample_id"] not in references for r in rows
    ):
        raise ValueError("Fit references are not aligned")
    free_mib = torch.cuda.mem_get_info(device="cuda:0")[0] / 2**20
    if free_mib < config["minimum_free_mib"]:
        raise RuntimeError(f"GPU5 has only {free_mib:.0f} MiB free; smoke not started")
    torch.cuda.set_per_process_memory_fraction(config["max_gpu_memory_fraction"], device="cuda:0")
    parent = json.loads(checked(config["parent_protocol"]).read_text())
    seed = config["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    # The legacy tokenizer helper accepts oracle fields. Supply empty fields only;
    # no crop/disease labels are read from the fit references.
    visual_rows = [dict(row, oracle_crop=[], oracle_disease=[]) for row in rows]
    samples = build_visual_samples(parent, visual_rows)
    vocabulary = ConceptVocabulary.load(checked(parent["concept_vocabulary"]))
    runtime = Namespace(
        qwen_model=Path(parent["qwen_model"]),
        concept_vocabulary=checked(parent["concept_vocabulary"]),
        query_config=checked(parent["query_config"]),
        moe_config=checked(parent["moe_config"]),
        checkpoint=checked(parent["checkpoints"][str(seed)]),
    )
    model = _load_frozen_model(runtime, vocabulary).eval()
    install_generation_repair(model)
    fork_query(model)
    model.moe_controller.set_training_progress(1.0)
    gate, projection, names = trainable_parameters(model)
    candidates = []
    for row, sample in zip(rows, samples):
        blind = sanitize_sample(
            replace(sample, answer=references[row["sample_id"]]), format_question=False
        )
        prompt = build_formal_prompt(blind.question, answer_mode=blind.answer_mode).user
        candidates.append(replace(blind, question=prompt))
    embeddings = model.encode_questions(
        tuple(
            "Task: " + s.stage2.semantics.task_description + "\nQuestion: " + s.question
            for s in candidates
        )
    )
    candidates = [
        replace(s, stage2=replace(s.stage2, text_embedding=embeddings[i]))
        for i, s in enumerate(candidates)
    ]
    collator = VisionLanguageCollator(vocabulary)
    optimizer = torch.optim.AdamW(
        [
            {"params": [gate], "lr": config["gate_lr"], "weight_decay": 0.0},
            {
                "params": list(projection.parameters()),
                "lr": config["projection_lr"],
                "weight_decay": 0.0,
            },
        ]
    )
    micro = config["micro_batch"]
    accumulation = config["accumulation_steps"]
    steps = config["optimizer_steps"]
    if len(candidates) != micro * accumulation * steps:
        raise ValueError("Smoke sample count does not match optimizer budget")
    losses = []
    projection_grad_l1 = []
    initial_versions = {name: p._version for name, p in model.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    for step in range(steps):
        for part in range(accumulation):
            offset = (step * accumulation + part) * micro
            batch = collator(candidates[offset : offset + micro]).to("cuda:0")
            if batch.stage2.concept_mask.any() or not batch.stage2.text_mask.all():
                raise RuntimeError("Concept leakage or missing text condition")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(batch)
                loss, _ = objective_aligned_loss(
                    result,
                    objective="sample-balanced",
                    auxiliary_weight=float(model.auxiliary_weight),
                )
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite Train-fit smoke loss")
            (loss / accumulation).backward()
            losses.append(float(loss.detach()))
        if (
            gate.grad is None
            or not torch.isfinite(gate.grad).all()
            or float(gate.grad.abs().sum()) <= 0
        ):
            raise RuntimeError("Text gate has no finite gradient")
        grad = projection.weight.grad
        projection_grad_l1.append(float(grad.detach().abs().sum()) if grad is not None else 0.0)
        torch.nn.utils.clip_grad_norm_([gate, *projection.parameters()], 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    changed = [
        name
        for name, parameter in model.named_parameters()
        if parameter._version != initial_versions[name]
    ]
    if set(changed) != set(names) or projection_grad_l1[-1] <= 0:
        raise RuntimeError(f"Unexpected updates or no projection gradient: {changed}")
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "TRAIN_ONLY_MULTISTEP_RESOURCE_GATE_PASS",
        "seed": seed,
        "sample_count": len(candidates),
        "optimizer_steps": steps,
        "micro_batch": micro,
        "accumulation_steps": accumulation,
        "trainable_parameter_names": names,
        "losses": losses,
        "projection_grad_l1_by_step": projection_grad_l1,
        "final_gate": float(gate.detach()),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "split_manifest_sha256": config["split_manifest"]["sha256"],
        "parent_checkpoint_sha256": parent["checkpoints"][str(seed)]["sha256"],
        "development_forwards": 0,
        "test_forwards": 0,
        "validation_references_read": False,
        "checkpoint_written": False,
    }
    write_json(output / "smoke_report.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if sha256_file(args.protocol) != args.sha256:
        raise ValueError("Registered multi-step smoke protocol changed")
    config = json.loads(args.protocol.read_text())
    if (
        config.get("status") != STATUS
        or config.get("test_allowed") is not False
        or config.get("holdout_allowed") is not False
        or config.get("seed") != 20260911
        or config.get("gpu_uuid") != GPU5_UUID
        or config.get("sample_count") != 32
        or config.get("micro_batch") != 2
        or config.get("accumulation_steps") != 8
        or config.get("optimizer_steps") != 2
        or config.get("gate_lr") != 1e-4
        or config.get("projection_lr") != 1e-5
        or not 0 < config.get("max_gpu_memory_fraction", 0) <= 0.35
        or config.get("minimum_free_mib", 0) < 18000
    ):
        raise PermissionError("Multi-step Train-only resource contract differs")
    for entry in config["implementation"]:
        checked(entry)
    smoke(config)


if __name__ == "__main__":
    main()
