#!/usr/bin/env python3
"""Exercise the v7 formal decoders on three frozen Development samples."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator, VisionLanguageSample
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import build_formal_prompt, score_prediction_rows
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v4 as answer_v4
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v5 as answer_v5
from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidate_v7
from scripts import evaluate_uft_r2s_w24_v7_formal as formal_v7
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1

EXPECTED_STATUS = "W24_V7_FORMAL_DEVELOPMENT_PREFLIGHT_PREREGISTERED"
RESULT_STATUS = "W24_V7_FORMAL_DEVELOPMENT_PREFLIGHT_COMPLETED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-batches", type=int)
    return parser.parse_args()


def _verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return {"path": str(path), "sha256": observed}


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed_sha = sha256_file(protocol_path)
    if observed_sha != args.protocol_sha256:
        raise ValueError("W24 v7 formal preflight protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize the W24 v7 formal preflight")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or boundary.get("retained_or_test_forwards") != 0
        or boundary.get("formal_test_forwards") != 0
        or boundary.get("parameter_updates") != 0
        or boundary.get("formal_consumption_markers") != 0
    ):
        raise ValueError("v7 formal preflight crossed its Development-only boundary")

    output = v1.resolve_workspace_path(protocol["execution"]["output"])
    progress = v1.resolve_workspace_path(protocol["execution"]["progress"])
    if args.output.resolve() != output.resolve():
        raise ValueError("v7 formal preflight output differs from the registered path")
    if progress.resolve() != output.parent / f"{output.stem}.progress.pt":
        raise ValueError("v7 formal preflight progress path is not fixed to its output")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite v7 formal preflight: {output}")
    if args.max_batches is not None and args.max_batches <= 0:
        raise ValueError("max-batches must be positive")
    if args.resume:
        if not progress.is_file():
            raise FileNotFoundError("--resume requires the registered progress file")
    elif progress.exists():
        raise FileExistsError("existing progress requires --resume")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed_sha},
        "artifacts": {},
        "implementation": {},
        "training_inputs": {},
        "output": str(output),
        "progress": str(progress),
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = _verify(specification, name)
    for relative, expected in protocol["implementation_sha256"].items():
        audit["implementation"][relative] = _verify(
            {"path": str(v1.CODE_ROOT / relative), "sha256": expected}, relative
        )

    training_protocol = json.loads(
        Path(audit["artifacts"]["training_protocol"]["path"]).read_text()
    )
    if training_protocol.get("status") != answer_v5.EXPECTED_TRAINING_STATUS:
        raise ValueError("preflight has the wrong frozen training lineage")
    v1.validate_non_test_boundary(training_protocol)
    for name, specification in training_protocol["training_inputs"].items():
        audit["training_inputs"][name] = _verify(
            specification, f"training_input.{name}"
        )
    training_result = json.loads(
        Path(audit["artifacts"]["training_result"]["path"]).read_text()
    )
    answer_v5.validate_training_result(
        training_result, audit["artifacts"]["checkpoint"]
    )
    development_result = json.loads(
        Path(audit["artifacts"]["development_result"]["path"]).read_text()
    )
    formal_v7.validate_development_gate(development_result)
    candidate_result = json.loads(
        Path(audit["artifacts"]["candidate_audit"]["path"]).read_text()
    )
    candidate_v7.validate_candidate_audit(candidate_result)
    choice_result = json.loads(
        Path(audit["artifacts"]["v6_choice_result"]["path"]).read_text()
    )
    candidate_v7.validate_v6_choice_result(choice_result)
    return protocol, audit, training_protocol, candidate_result


def select_registered_positions(
    sample_ids: Sequence[str], selection: Sequence[dict[str, Any]]
) -> list[int]:
    position_by_id = {sample_id: position for position, sample_id in enumerate(sample_ids)}
    if len(position_by_id) != len(sample_ids):
        raise ValueError("Development preflight input contains duplicate sample IDs")
    registered = [str(row["sample_id"]) for row in selection]
    if len(set(registered)) != len(registered):
        raise ValueError("preflight selection contains duplicate sample IDs")
    missing = [sample_id for sample_id in registered if sample_id not in position_by_id]
    if missing:
        raise ValueError(f"registered Development sample is missing: {missing[0]}")
    return [position_by_id[sample_id] for sample_id in registered]


def formal_source(
    sample: VisionLanguageSample,
    item: dict[str, Any],
    contract: common.AnswerContract,
    registered: dict[str, Any],
) -> SimpleNamespace:
    if (
        str(item["dataset"]) != registered["dataset"]
        or int(item["task_id"]) != int(registered["task_id"])
        or contract.answer_mode != registered["answer_mode"]
    ):
        raise ValueError(f"registered preflight contract changed: {sample.stage2.sample_id}")
    return SimpleNamespace(
        sample_id=sample.stage2.sample_id,
        question_id=sample.stage2.sample_id,
        dataset=str(item["dataset"]),
        split="development",
        task_category=str(registered["formal_task_category"]),
        question=contract.question,
        answer=sample.answer,
        answer_mode=contract.answer_mode,
        options=contract.options,
        valid_letters=contract.valid_letters,
        image_labels=(),
        image_paths=(),
    )


def progress_identity(
    *,
    protocol_sha256: str,
    checkpoint_sha256: str,
    development_result_sha256: str,
    candidate_audit_sha256: str,
    sources: Sequence[Any],
    plans: Sequence[tuple[str, str | None]],
    batch_size: int,
) -> dict[str, Any]:
    rows = [
        "\t".join(
            (
                source.sample_id,
                decoder,
                group or "",
                str(
                    build_formal_prompt(
                        source.question,
                        answer_mode=source.answer_mode,
                        options=source.options,
                        valid_letters=source.valid_letters,
                    ).max_new_tokens
                    if decoder == "greedy_generation"
                    else ""
                ),
            )
        )
        for source, (decoder, group) in zip(sources, plans)
    ]
    return {
        "format_version": 1,
        "scope": "W24 v7 formal Development-only preflight",
        "protocol_sha256": protocol_sha256,
        "dataset": "development_preflight",
        "checkpoint_sha256": checkpoint_sha256,
        "development_result_sha256": development_result_sha256,
        "candidate_audit_sha256": candidate_audit_sha256,
        "sample_count": len(sources),
        "sample_order_sha256": hashlib.sha256("\n".join(rows).encode()).hexdigest(),
        "batch_size": batch_size,
    }


def main() -> None:
    args = parse_args()
    protocol, audit, training_protocol, candidate_result = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    spectral_audit = common.verify_spectral_sources(
        Path(audit["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, loader_audit = common.load_development_data(
        training_protocol, spectral_audit
    )
    contracts, source_audit = common.resolve_contracts(
        samples,
        metadata,
        Path(audit["artifacts"]["resolved_index"]["path"]),
    )
    all_ids = [sample.stage2.sample_id for sample in samples]
    positions = select_registered_positions(all_ids, protocol["selection"])
    selected_samples = [samples[position] for position in positions]
    selected_metadata = [metadata[position] for position in positions]
    selected_contracts = [contracts[position] for position in positions]
    sources = [
        formal_source(sample, item, contract, registered)
        for sample, item, contract, registered in zip(
            selected_samples,
            selected_metadata,
            selected_contracts,
            protocol["selection"],
        )
    ]
    groups = candidate_v7.eligible_candidate_groups(candidate_result)
    plans = [formal_v7.decoder_plan(source, groups) for source in sources]
    expected_plans = [
        (str(row["decoder"]), row.get("candidate_group"))
        for row in protocol["selection"]
    ]
    if plans != expected_plans:
        raise ValueError("registered preflight decoder plan changed")

    prompted_samples = []
    for sample, source in zip(selected_samples, sources):
        prompt = build_formal_prompt(
            source.question,
            answer_mode=source.answer_mode,
            options=source.options,
            valid_letters=source.valid_letters,
        )
        prompted_samples.append(
            VisionLanguageSample(sample.stage2, prompt.user, sample.answer)
        )

    vocabulary = ConceptVocabulary.load(
        Path(audit["training_inputs"]["concept_vocabulary"]["path"])
    )
    device = torch.device("cuda")
    model, model_audit = answer_v4.build_candidate(training_protocol, device)
    checkpoint_audit = tri.load_frozen_checkpoint(
        model,
        label="structured_v5",
        checkpoint_path=Path(audit["artifacts"]["checkpoint"]["path"]),
        checkpoint_sha256=audit["artifacts"]["checkpoint"]["sha256"],
        training_protocol_sha256=audit["artifacts"]["training_protocol"]["sha256"],
        training_protocol=training_protocol,
    )
    semantic_audit = answer_v4.enable_frozen_full_semantics(model)
    model.requires_grad_(False).eval()
    identity = progress_identity(
        protocol_sha256=audit["protocol"]["sha256"],
        checkpoint_sha256=audit["artifacts"]["checkpoint"]["sha256"],
        development_result_sha256=audit["artifacts"]["development_result"]["sha256"],
        candidate_audit_sha256=audit["artifacts"]["candidate_audit"]["sha256"],
        sources=sources,
        plans=plans,
        batch_size=int(protocol["execution"]["batch_size"]),
    )
    try:
        rows, routing, progress_audit = formal_v7.resumable_evaluate(
            samples=prompted_samples,
            sources=sources,
            online=SimpleNamespace(bridge=model),
            vocabulary=vocabulary,
            candidate_groups=groups,
            device=device,
            batch_size=int(protocol["execution"]["batch_size"]),
            progress_path=Path(audit["progress"]),
            identity=identity,
            checkpoint_interval_batches=int(
                protocol["execution"]["checkpoint_interval_batches"]
            ),
            seed=seed,
            collate_fn=VisionLanguageCollator(vocabulary),
            encode_batch=lambda batch: batch,
            max_batches=args.max_batches,
        )
    except formal_v7.PlannedInterruption as error:
        print(
            json.dumps(
                {
                    "status": "W24_V7_FORMAL_DEVELOPMENT_PREFLIGHT_INTERRUPTED",
                    "reason": str(error),
                    "progress": audit["progress"],
                    "formal_test_forwards": 0,
                },
                indent=2,
            )
        )
        return

    decoder_counts = dict(sorted(Counter(row["decoder"] for row in rows).items()))
    expected_counts = {
        str(key): int(value)
        for key, value in protocol["acceptance"][
            "required_decoder_counts"
        ].items()
    }
    if (
        len(rows) != int(protocol["acceptance"]["sample_count"])
        or decoder_counts != expected_counts
        or int(progress_audit["resume_count"])
        != int(protocol["acceptance"]["required_resume_count"])
    ):
        raise RuntimeError("v7 formal preflight did not complete the registered resume path")
    report = {
        "format_version": 1,
        "scope": "W24 v7 formal Runner Development-only preflight",
        "status": RESULT_STATUS,
        "preflight_passed": True,
        "sample_count": len(rows),
        "audit": audit,
        "development_loader_audit": loader_audit,
        "source_audit": source_audit,
        "model_audit": model_audit,
        "checkpoint_audit": checkpoint_audit,
        "semantic_inference_audit": semantic_audit,
        "progress_audit": progress_audit,
        "decoder_counts": decoder_counts,
        "metrics": score_prediction_rows(rows),
        "routing": routing,
        "policy_audit": {
            "partition": "development",
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_consumption_markers": 0,
            "planned_interruptions": 1,
            "exact_resume_count": int(progress_audit["resume_count"]),
            "result_use": "runner_validation_only",
        },
        "predictions": rows,
    }
    output = Path(audit["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, report)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "predictions"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
