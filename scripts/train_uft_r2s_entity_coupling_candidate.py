#!/usr/bin/env python3
"""Train one preregistered V3 entity-to-language coupling candidate."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.train_uft_r2s_strong_baseline_seed import (
    build_strong_baseline,
    category_slices,
    evaluate_condition,
    load_potential_state,
    save_epoch_checkpoint,
    train_epoch,
)


CANDIDATES = {
    "e0_continued_control": {
        "visual_concept_residual": False,
        "predicted_concept_language_residual": False,
    },
    "e1_visual_concept": {
        "visual_concept_residual": True,
        "predicted_concept_language_residual": False,
    },
    "e2_language_residual": {
        "visual_concept_residual": False,
        "predicted_concept_language_residual": True,
    },
    "e3_combined": {
        "visual_concept_residual": True,
        "predicted_concept_language_residual": True,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-sha256", required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--v2-checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate", choices=tuple(CANDIDATES), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--max-optimizer-steps", type=int, default=0)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("V3 entity-coupling protocol SHA-256 mismatch")
    if sha256_file(args.cache) != args.cache_sha256:
        raise ValueError("V3 entity-coupling cache SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    expected_status = "SMOKE_ONLY" if args.max_optimizer_steps else "FACTOR_SCREENING"
    if protocol.get("status") != expected_status:
        raise ValueError("protocol status does not authorize this execution budget")
    if args.candidate not in protocol["candidates"]:
        raise ValueError("candidate is not preregistered")
    if args.seed not in protocol["seeds"]:
        raise ValueError("seed is not preregistered")
    training = protocol["training"]
    locked = {
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "checkpoint_interval": args.checkpoint_interval,
    }
    for name, observed in locked.items():
        protocol_name = "micro_batch_size" if name == "batch_size" else name
        if observed != int(training[protocol_name]):
            raise ValueError(f"{name} differs from the frozen V3 protocol")
    if args.cache_sha256 != protocol["inputs"]["cache"]["sha256"]:
        raise ValueError("cache differs from the V3 protocol")
    paths = {
        "r6_run_config": args.r6_run_dir / "run_config.json",
        "r6_checkpoint": args.r6_run_dir / "checkpoint_trainable.pt",
        "u2_checkpoint": args.u2_checkpoint,
        "v2_checkpoint": args.v2_checkpoint,
        "concept_vocabulary": args.concept_vocabulary,
        "query_config": args.query_config,
        "r5_model_config": args.r5_model_config,
    }
    for name, path in paths.items():
        if sha256_file(path) != protocol["inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the V3 protocol")
    for relative, expected in protocol["inputs"]["qwen_model_files"].items():
        if sha256_file(args.qwen_model / relative) != expected:
            raise ValueError(f"Qwen file differs from V3 protocol: {relative}")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"implementation changed after V3 freeze: {relative}")
    return protocol


def category_metadata(
    vocabulary: ConceptVocabulary,
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[int, int]]]:
    slices = category_slices(vocabulary)
    names = ("crop", "disease")
    terms = {name: tuple(vocabulary.categories[name]) for name in names}
    offsets = {
        name: (int(slices[name].start), int(slices[name].stop)) for name in names
    }
    return terms, offsets


def enable_candidate(
    bridge: torch.nn.Module,
    candidate: str,
    vocabulary: ConceptVocabulary,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    settings = CANDIDATES[candidate]
    query_model = bridge.stage2_model.query_model
    if settings["visual_concept_residual"]:
        query_model.enable_visual_concept_residual()
    if settings["predicted_concept_language_residual"]:
        terms, slices = category_metadata(vocabulary)
        bridge.enable_predicted_concept_residual(
            terms,
            slices,
            top_k=int(protocol["coupling"]["top_k"]),
            temperature=float(protocol["coupling"]["temperature"]),
        )
    return {"candidate": candidate, **settings}


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite V3 candidate: {args.output_dir}")
    protocol = load_protocol(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True)
    device = torch.device("cuda")
    bridge, model_audit = build_strong_baseline(args, protocol, device)
    parent = torch.load(args.v2_checkpoint, map_location="cpu", weights_only=False)
    load_potential_state(bridge, parent["model_state"])
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    candidate_audit = enable_candidate(
        bridge,
        args.candidate,
        vocabulary,
        protocol,
    )
    bridge.to(device)
    payload = load_private_mmap_cache(args.cache)
    if payload.get("protocol_sha256") != protocol["inputs"]["cache_build_protocol_sha256"]:
        raise ValueError("cache provenance differs from the V3 protocol")
    phase = dict(protocol["training"]["phase"])
    if args.max_optimizer_steps:
        phase["epochs"] = 1
    train_report, _, _, _, _ = train_epoch(
        args,
        protocol,
        payload,
        bridge,
        vocabulary,
        device,
        epoch=0,
        phase=phase,
        resume_state=None,
        epoch_reports=[],
        best=None,
        global_optimizer_step=0,
        optimizer_state=None,
        scheduler_state=None,
        optimizer_step_in_phase=0,
    )
    calibration_indices = list(payload["partitions"]["calibration"])
    if args.max_optimizer_steps:
        per_task = int(protocol["evaluation"]["smoke_samples_per_task"])
        grouped: dict[str, list[int]] = {}
        for index in calibration_indices:
            task = payload["records"][index]["task"]
            grouped.setdefault(task, []).append(index)
        calibration_indices = [
            index
            for task in sorted(grouped)
            for index in sorted(
                grouped[task], key=lambda item: payload["records"][item]["sample_id"]
            )[:per_task]
        ]
    matched = evaluate_condition(
        bridge,
        payload,
        calibration_indices,
        vocabulary,
        device,
        condition="matched",
        batch_size=args.batch_size,
        max_new_tokens=int(protocol["evaluation"]["max_new_tokens"]),
    )
    checkpoint = save_epoch_checkpoint(
        bridge,
        args.output_dir / "checkpoint_candidate.pt",
        args.seed,
        0,
        {"training": train_report, "calibration": matched},
    )
    result = {
        "format_version": 1,
        "scope": "UFT-R2-S V3 entity-coupling factor candidate",
        "status": "SMOKE_COMPLETE" if args.max_optimizer_steps else "CANDIDATE_COMPLETE",
        "candidate": candidate_audit,
        "seed": args.seed,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "parent_v2": {
            "path": str(args.v2_checkpoint.resolve()),
            "sha256": sha256_file(args.v2_checkpoint),
            "epoch": int(parent["epoch"]),
        },
        "model": model_audit,
        "training": train_report,
        "calibration": matched,
        "checkpoint": checkpoint,
        "policy": {
            "concept_labels_used_as_query_input": False,
            "predicted_concepts_only_enter_language_prefix": bool(
                candidate_audit["predicted_concept_language_residual"]
            ),
            "formal_test_or_holdout_forwards": 0,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "candidate": args.candidate,
                "training": train_report,
                "calibration": {
                    key: value
                    for key, value in matched.items()
                    if key not in {"predictions", "per_task"}
                },
                "checkpoint": checkpoint,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
