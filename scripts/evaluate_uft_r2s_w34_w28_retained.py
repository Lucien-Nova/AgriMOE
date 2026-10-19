#!/usr/bin/env python3
"""Run the frozen W28 Runner on one unconsumed retained manifest.

This evaluator is deliberately dataset-scoped: every invocation has one frozen
manifest, one output, and one consumption marker.  It supports exact
checkpoint/resume and has an audit-only path that performs no model forward.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, OnlineVisionLanguageCollator
from agrimoe.data.formal import FormalEvaluationSample, RetainedEvaluationDataset
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.evaluation import expert_load_statistics, group_expert_mutual_information
from agrimoe.evaluation.formal_vlm import build_formal_prompt, score_prediction_rows
from agrimoe.models.language.online_bridge import OnlineVisionLanguageBridge
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v4 as answer_v4
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v5 as answer_v5
from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidate_v7
from scripts import evaluate_uft_r2s_w25_development_train_candidates_v7 as w25_v7
from scripts import evaluate_uft_r2s_w28_formal as formal_w28
from scripts import evaluate_uft_retained_rgb as retained
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts import train_uft_r2s_w25_expert_summary_adapter as w25_train
from scripts.build_uft_r2s_factor_cache import load_final_visual_tokenizer

EXPECTED_STATUS = "W34_W28_RETAINED_FORMAL_PREREGISTERED"
RESULT_STATUS = "W34_W28_RETAINED_FORMAL_COMPLETED"


class PlannedInterruption(RuntimeError):
    """A caller-requested checkpointed stop before the final result is written."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"W34 {label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def verify_qwen(specification: dict[str, Any]) -> dict[str, Any]:
    root = v1.resolve_workspace_path(specification["path"])
    return {
        "path": str(root.resolve()),
        "files": {
            relative: verify(
                {"path": str(root / relative), "sha256": expected},
                f"qwen_model.{relative}",
            )
            for relative, expected in specification["files"].items()
        },
    }


def fixed_paths(protocol: dict[str, Any], dataset_key: str) -> tuple[Path, Path, Path]:
    execution = protocol["execution"]
    return tuple(
        v1.resolve_workspace_path(execution[name][dataset_key])
        for name in ("outputs", "progress", "consumption_markers")
    )


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed_protocol_sha = sha256_file(protocol_path)
    if observed_protocol_sha != args.protocol_sha256:
        raise ValueError("W34 protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W34 retained evaluation")
    if args.dataset not in protocol.get("manifests", {}):
        raise ValueError("dataset is not in the W34 unconsumed manifest set")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["retained"]
        or int(boundary.get("parameter_updates", -1)) != 0
        or boundary.get("retained_result_use") != "report_only"
        or boundary.get("post_result_selection") is not False
        or boundary.get("formal_consumption_markers_required") is not True
    ):
        raise PermissionError("W34 protocol has an invalid retained/result boundary")

    output, progress, marker = fixed_paths(protocol, args.dataset)
    if args.output.resolve() != output.resolve():
        raise ValueError("W34 output differs from its frozen path")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite W34 formal output: {output}")
    if progress.resolve() != output.parent / f"{output.stem}.progress.pt":
        raise ValueError("W34 progress path differs from its fixed filename")
    if marker.resolve() != output.parent / f"{output.stem}.consumed.json":
        raise ValueError("W34 marker path differs from its fixed filename")
    if args.max_batches is not None and args.max_batches <= 0:
        raise ValueError("--max-batches must be positive")
    if args.resume and not progress.is_file():
        raise FileNotFoundError("--resume requires the registered progress checkpoint")
    if not args.resume and progress.exists():
        raise FileExistsError("registered progress exists; pass --resume to continue")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed_protocol_sha},
        "artifacts": {},
        "runtime_inputs": {},
        "implementation": {},
        "output": str(output.resolve()),
        "progress": str(progress.resolve()),
        "consumption_marker": str(marker.resolve()),
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = verify(specification, name)
    for name, specification in protocol["runtime_inputs"].items():
        audit["runtime_inputs"][name] = (
            verify_qwen(specification)
            if name == "qwen_model"
            else verify(specification, name)
        )
    for relative, expected in protocol["implementation_sha256"].items():
        audit["implementation"][relative] = verify(
            {"path": str(v1.CODE_ROOT / relative), "sha256": expected}, relative
        )

    preflight = json.loads(
        Path(audit["artifacts"]["w28_preflight_result"]["path"]).read_text()
    )
    if (
        preflight.get("status") != "W28_FORMAL_DEVELOPMENT_PREFLIGHT_COMPLETED"
        or preflight.get("preflight_passed") is not True
        or not preflight.get("checks")
        or not all(preflight["checks"].values())
    ):
        raise ValueError("W28 formal Development preflight is not frozen-passing")
    parent_protocol = json.loads(
        Path(audit["artifacts"]["parent_training_protocol"]["path"]).read_text()
    )
    v1.validate_non_test_boundary(parent_protocol)
    parent_result = json.loads(
        Path(audit["artifacts"]["parent_training_result"]["path"]).read_text()
    )
    answer_v5.validate_training_result(
        parent_result, audit["artifacts"]["parent_checkpoint"]
    )
    w25_protocol = json.loads(
        Path(audit["artifacts"]["w25_training_protocol"]["path"]).read_text()
    )
    w25_result = json.loads(
        Path(audit["artifacts"]["w25_training_result"]["path"]).read_text()
    )
    if (
        w25_protocol.get("status") != w25_train.EXPECTED_STATUS
        or w25_result.get("status") != w25_train.RESULT_STATUS["development"]
        or not w25_result.get("checks")
        or not all(w25_result["checks"].values())
        or w25_result.get("checkpoint", {}).get("sha256")
        != audit["artifacts"]["w25_checkpoint"]["sha256"]
    ):
        raise ValueError("W25 frozen adapter lineage is not passing")
    candidate_audit = json.loads(
        Path(audit["artifacts"]["candidate_audit"]["path"]).read_text()
    )
    candidate_v7.validate_candidate_audit(candidate_audit)
    w28_result = json.loads(
        Path(audit["artifacts"]["w28_development_result"]["path"]).read_text()
    )
    groups = candidate_v7.eligible_candidate_groups(candidate_audit)
    selector = formal_w28.validate_development_gate(w28_result, groups)
    return protocol, audit, parent_protocol, {
        "w25_protocol": w25_protocol,
        "candidate_audit": candidate_audit,
        "groups": groups,
        "selector": selector,
        "w28_result": w28_result,
    }


def source_prompt(source: FormalEvaluationSample):
    layout = (
        "Images are provided in this order: " + ", ".join(source.image_labels) + "."
        if len(source.image_paths) > 1
        else None
    )
    return build_formal_prompt(
        source.question,
        answer_mode=source.answer_mode,
        options=source.options,
        valid_letters=source.valid_letters,
        image_layout=layout,
    )


def formal_samples(
    dataset: RetainedEvaluationDataset, embeddings: torch.Tensor
) -> list[Any]:
    base = retained.build_samples(dataset, embeddings)
    return [replace(sample, question=source_prompt(source).user) for sample, source in zip(base, dataset.samples)]


def decoder_plan(
    source: FormalEvaluationSample, groups: dict[str, dict[str, Any]]
) -> tuple[str, str | None]:
    if source.answer_mode == "choice":
        if not source.valid_letters:
            raise ValueError(f"choice row lacks valid letters: {source.sample_id}")
        return "constrained_first_token", None
    # The W34 set intentionally contains no EarthVQA or PlantExpertVQA rows;
    # retaining this branch makes the frozen dispatch explicit if the protocol
    # is extended later without silently using a Development answer.
    if source.dataset in {"EarthVQA", "PlantExpertVQA"}:
        raise ValueError("W34 protocol must register a task-aware candidate mapping before adding this dataset")
    return "greedy_generation", None


def decoder_segments(
    sources: Sequence[FormalEvaluationSample], groups: dict[str, dict[str, Any]]
) -> list[tuple[tuple[str, str | None, int | None], list[int]]]:
    positions: dict[tuple[str, str | None, int | None], list[int]] = defaultdict(list)
    for position, source in enumerate(sources):
        decoder, group = decoder_plan(source, groups)
        budget = source_prompt(source).max_new_tokens if decoder == "greedy_generation" else None
        positions[(decoder, group, budget)].append(position)
    return [
        (key, positions[key])
        for key in sorted(positions, key=lambda value: (value[0], value[1] or "", value[2] or -1))
    ]


def ensure_consumption_marker(path: Path, identity: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(identity, indent=2, sort_keys=True) + "\n").encode()
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        existing = json.loads(path.read_text())
        if existing != identity:
            raise ValueError("W34 consumption marker identity mismatch")
        return {"path": str(path.resolve()), "sha256": sha256_file(path), "resumed": True}
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    return {"path": str(path.resolve()), "sha256": sha256_file(path), "resumed": False}


def progress_identity(
    *, protocol_sha256: str, dataset_key: str, manifest_sha256: str,
    checkpoint_sha256: str, w28_result_sha256: str, sample_ids: Sequence[str],
    decoder_rows: Sequence[str], batch_size: int, marker_sha256: str,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "protocol_sha256": protocol_sha256,
        "dataset_key": dataset_key,
        "manifest_sha256": manifest_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "w28_result_sha256": w28_result_sha256,
        "sample_count": len(sample_ids),
        "sample_order_sha256": hashlib.sha256("\n".join(sample_ids).encode()).hexdigest(),
        "decoder_sequence_sha256": hashlib.sha256("\n".join(decoder_rows).encode()).hexdigest(),
        "batch_size": batch_size,
        "consumption_marker_sha256": marker_sha256,
    }


def empty_progress(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "format_version": 1,
        "identity": identity,
        "next_sequence_index": 0,
        "processed_batch_count": 0,
        "resume_count": 0,
        "rows": {},
        "per_sample_loads": [],
        "task_ids": [],
        "modality_ids": [],
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),
    }


def validate_progress(state: dict[str, Any], identity: dict[str, Any]) -> None:
    if state.get("format_version") != 1 or state.get("identity") != identity:
        raise ValueError("W34 progress identity mismatch")
    index = int(state.get("next_sequence_index", -1))
    if not 0 <= index <= int(identity["sample_count"]):
        raise ValueError("W34 progress sequence index is invalid")
    if len(state.get("rows", {})) != index:
        raise ValueError("W34 progress rows are misaligned")


def parameter_versions(model: torch.nn.Module) -> dict[str, int]:
    return {name: int(parameter._version) for name, parameter in model.named_parameters()}


def model_forwards(
    *, samples: list[Any], sources: list[FormalEvaluationSample], online: OnlineVisionLanguageBridge,
    adapter: torch.nn.Module,
    vocabulary: ConceptVocabulary, groups: dict[str, dict[str, Any]], selector: dict[str, str],
    device: torch.device, batch_size: int, progress_path: Path, identity: dict[str, Any],
    checkpoint_interval_batches: int, seed: int, max_batches: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    segments = decoder_segments(sources, groups)
    if progress_path.exists():
        state = torch.load(progress_path, map_location="cpu", weights_only=False)
        validate_progress(state, identity)
        state["resume_count"] = int(state["resume_count"]) + 1
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    else:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        state = empty_progress(identity)

    sequence_index = int(state["next_sequence_index"])
    segment_start = 0
    for (decoder, group_key, budget), positions in segments:
        segment_end = segment_start + len(positions)
        if sequence_index >= segment_end:
            segment_start = segment_end
            continue
        local_start = max(0, sequence_index - segment_start)
        selected_positions = positions[local_start:]
        prompts = [source_prompt(sources[position]) for position in selected_positions]
        if budget is not None and {prompt.max_new_tokens for prompt in prompts} != {budget}:
            raise RuntimeError("W34 generation budget changed within a segment")
        loader = DataLoader(
            [samples[position] for position in selected_positions],
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=OnlineVisionLanguageCollator(vocabulary),
        )
        offset = 0
        for batch in loader:
            batch_positions = selected_positions[offset : offset + len(batch.answers)]
            batch_sources = [sources[position] for position in batch_positions]
            batch_prompts = prompts[offset : offset + len(batch.answers)]
            batch = batch.to(device)
            stage2_batch = online.encode_batch(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output, predictions, raw_rows, adjusted_rows, weight_label, adapter_enabled = formal_w28.decode_stage2_batch(
                    bridge=online.bridge,
                    adapter=adapter,
                    stage2_batch=stage2_batch,
                    sources=batch_sources,
                    prompts=batch_prompts,
                    decoder=decoder,
                    group_key=group_key,
                    candidate_groups=groups,
                    selector=selector,
                )
            diagnostics = output.get("moe_diagnostics")
            if diagnostics is None or not diagnostics.get("layers"):
                raise RuntimeError("W34 formal evaluation lacks routing diagnostics")
            loads = torch.tensor([layer["per_sample_load"] for layer in diagnostics["layers"]]).mean(dim=0)
            state["per_sample_loads"].append(loads.cpu())
            state["task_ids"].append(stage2_batch.stage2.task_ids.masked_fill(~stage2_batch.stage2.task_mask, -1).cpu())
            # dominant_modality is defined in the training module and works on the online batch.
            state["modality_ids"].append(v1.dominant_modality(stage2_batch).cpu())
            for local, prediction in enumerate(predictions):
                source = batch_sources[local]
                state["rows"][str(batch_positions[local])] = {
                    "sample_id": source.sample_id,
                    "question_id": source.question_id,
                    "dataset": source.dataset,
                    "split": source.split,
                    "task_category": source.task_category,
                    "question": source.question,
                    "prediction": prediction,
                    "reference": source.answer,
                    "answer_mode": source.answer_mode,
                    "options": list(source.options),
                    "valid_letters": list(source.valid_letters),
                    "image_labels": list(source.image_labels),
                    "matched_language_loss": float(output["per_sample_language_loss"][local].float().cpu()),
                    "max_new_tokens": batch_prompts[local].max_new_tokens,
                    "decoder": decoder,
                    "candidate_group": group_key,
                    "prior_weight_label": weight_label,
                    "candidate_raw_scores": [float(value) for value in raw_rows[local]] if raw_rows is not None else None,
                    "candidate_adjusted_scores": (
                        [float(value) for value in adjusted_rows[local]]
                        if adjusted_rows is not None and adjusted_rows[local] is not None
                        else None
                    ),
                    "w25_adapter_enabled": adapter_enabled,
                }
            offset += len(predictions)
            state["next_sequence_index"] = int(state["next_sequence_index"]) + len(predictions)
            state["processed_batch_count"] = int(state["processed_batch_count"]) + 1
            state["torch_rng_state"] = torch.get_rng_state()
            state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
            checkpoint_due = (
                int(state["processed_batch_count"]) % checkpoint_interval_batches == 0
                or int(state["next_sequence_index"]) == len(sources)
                or (max_batches is not None and int(state["processed_batch_count"]) >= max_batches)
            )
            if checkpoint_due:
                atomic_torch_save(progress_path, state)
                print(
                    f"W34-formal dataset={identity['dataset_key']} samples={state['next_sequence_index']}/{len(sources)} batches={state['processed_batch_count']}",
                    flush=True,
                )
            if max_batches is not None and int(state["processed_batch_count"]) >= max_batches and int(state["next_sequence_index"]) < len(sources):
                raise PlannedInterruption("planned W34 checkpointed stop")
        if offset != len(selected_positions):
            raise RuntimeError(f"W34 evaluation lost {decoder} rows")
        sequence_index = int(state["next_sequence_index"])
        segment_start = segment_end

    validate_progress(state, identity)
    if int(state["next_sequence_index"]) != len(sources):
        raise RuntimeError("W34 evaluation did not reach every retained row")
    rows = [state["rows"][str(position)] for position in range(len(sources))]
    per_sample_load = torch.cat(state["per_sample_loads"])
    routing = expert_load_statistics(per_sample_load.mean(dim=0))
    routing.update(
        {
            "task_expert_mutual_information": group_expert_mutual_information(torch.cat(state["task_ids"]), per_sample_load),
            "modality_expert_mutual_information": group_expert_mutual_information(torch.cat(state["modality_ids"]), per_sample_load),
        }
    )
    return rows, routing, {
        "path": str(progress_path.resolve()),
        "sha256": sha256_file(progress_path),
        "processed_batch_count": int(state["processed_batch_count"]),
        "resume_count": int(state["resume_count"]),
        "sample_count": len(rows),
    }


def audit_only(
    dataset: RetainedEvaluationDataset, groups: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    segments = decoder_segments(dataset.samples, groups)
    counts = Counter(decoder for (decoder, _, _), positions in segments for _ in positions)
    budgets = Counter(budget for (_, _, budget), positions in segments for _ in positions if budget is not None)
    return {
        "sample_count": len(dataset),
        "dataset": dataset.samples[0].dataset,
        "split": dataset.samples[0].split,
        "answer_mode_counts": dict(sorted(Counter(source.answer_mode for source in dataset.samples).items())),
        "decoder_counts": dict(sorted(counts.items())),
        "generation_budget_counts": dict(sorted((str(key), value) for key, value in budgets.items())),
        "first_sample_id": dataset.samples[0].sample_id,
        "last_sample_id": dataset.samples[-1].sample_id,
        "model_forwards": 0,
        "parameter_updates": 0,
        "consumption_marker_created": False,
    }


def main() -> None:
    args = parse_args()
    protocol, audit, parent_protocol, frozen = load_protocol(args)
    manifest_spec = protocol["manifests"][args.dataset]
    dataset = RetainedEvaluationDataset(
        Path(audit["manifest"]["path"]) if "manifest" in audit else v1.resolve_workspace_path(manifest_spec["path"]),
        expected_manifest_sha256=manifest_spec["sha256"],
        verify_image_hashes=True,
    )
    if len(dataset) != int(manifest_spec["sample_count"]):
        raise ValueError("W34 retained sample count changed")
    if args.audit_only:
        print(json.dumps(audit_only(dataset, frozen["groups"]), indent=2))
        return
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W34 formal evaluation requires CUDA")
    output, progress, marker = fixed_paths(protocol, args.dataset)
    marker_identity = {
        "format_version": 1,
        "scope": "one-time W34 W28 retained dataset consumption",
        "protocol_sha256": audit["protocol"]["sha256"],
        "dataset": args.dataset,
        "manifest_sha256": manifest_spec["sha256"],
        "checkpoint_sha256": audit["artifacts"]["parent_checkpoint"]["sha256"],
        "w25_checkpoint_sha256": audit["artifacts"]["w25_checkpoint"]["sha256"],
        "w28_result_sha256": audit["artifacts"]["w28_development_result"]["sha256"],
        "output": str(output.resolve()),
        "progress": str(progress.resolve()),
        "parameter_or_prompt_selection_from_result": False,
        "consumed": True,
    }
    marker_audit = ensure_consumption_marker(marker, marker_identity)
    qwen_root = v1.resolve_workspace_path(protocol["runtime_inputs"]["qwen_model"]["path"])
    embeddings = retained.encode_qwen_questions([sample.question for sample in dataset.samples], qwen_root, device)
    gc.collect()
    torch.cuda.empty_cache()
    samples = formal_samples(dataset, embeddings)

    model, model_audit = w25_v7.build_frozen_w25(
        protocol,
        audit,
        parent_protocol,
        frozen["w25_protocol"],
        device,
    )
    adapter = model.decoder_visual_summary_adapter
    if not isinstance(adapter, torch.nn.Module):
        raise RuntimeError("W34 frozen W25 adapter was not installed")
    visual_args = SimpleNamespace(
        stage1_checkpoint=Path(audit["runtime_inputs"]["stage1_checkpoint"]["path"]),
        dofa_checkpoint=Path(audit["runtime_inputs"]["dofa_checkpoint"]["path"]),
        dofa_source_root=v1.resolve_workspace_path("DOFA"),
        u2_checkpoint=Path(audit["runtime_inputs"]["u2_checkpoint"]["path"]),
        r6_run_dir=Path(audit["runtime_inputs"]["r6_run_config"]["path"]).parent,
    )
    visual, rgb_adapter, visual_audit = load_final_visual_tokenizer(visual_args, device)
    online = OnlineVisionLanguageBridge(visual, model, unfrozen_visual_blocks=0, rgb_adapter=rgb_adapter).to(device).requires_grad_(False).eval()
    vocabulary = ConceptVocabulary.load(Path(audit["runtime_inputs"]["concept_vocabulary"]["path"]))
    decoder_rows = []
    for source in dataset.samples:
        decoder, group = decoder_plan(source, frozen["groups"])
        decoder_rows.append("\t".join((source.sample_id, decoder, group or "", str(source_prompt(source).max_new_tokens))))
    identity = progress_identity(
        protocol_sha256=audit["protocol"]["sha256"],
        dataset_key=args.dataset,
        manifest_sha256=manifest_spec["sha256"],
        checkpoint_sha256=audit["artifacts"]["parent_checkpoint"]["sha256"],
        w28_result_sha256=audit["artifacts"]["w28_development_result"]["sha256"],
        sample_ids=[source.sample_id for source in dataset.samples],
        decoder_rows=decoder_rows,
        batch_size=int(protocol["execution"]["batch_size"]),
        marker_sha256=marker_audit["sha256"],
    )
    versions = parameter_versions(model)
    try:
        rows, routing, progress_audit = model_forwards(
            samples=samples,
            sources=dataset.samples,
            online=online,
            adapter=adapter,
            vocabulary=vocabulary,
            groups=frozen["groups"],
            selector=frozen["selector"],
            device=device,
            batch_size=int(protocol["execution"]["batch_size"]),
            progress_path=progress,
            identity=identity,
            checkpoint_interval_batches=int(protocol["execution"]["checkpoint_interval_batches"][args.dataset]),
            seed=int(protocol["execution"]["seed"][args.dataset]),
            max_batches=args.max_batches,
        )
    except PlannedInterruption:
        print(json.dumps({"status": "W34_W28_RETAINED_FORMAL_INTERRUPTED", "progress": str(progress.resolve()), "consumed_marker": str(marker.resolve())}, indent=2))
        return
    if parameter_versions(model) != versions:
        raise RuntimeError("W34 formal evaluation changed a frozen parameter")
    metrics = score_prediction_rows(rows)
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS,
        "dataset_key": args.dataset,
        "evaluation_role": {"dataset": manifest_spec["dataset"], "split": manifest_spec["split"], "role": manifest_spec["role"], "selection_use": "report_only"},
        "dataset": dataset.samples[0].dataset,
        "split": dataset.samples[0].split,
        "sample_count": len(rows),
        "protocol": audit["protocol"],
        "manifest": manifest_spec,
        "audit": audit,
        "consumption_marker_audit": marker_audit,
        "progress_audit": progress_audit,
        "model_audit": model_audit,
        "visual_audit": visual_audit,
        "selector": frozen["selector"],
        "metrics": {**metrics, "by_answer_mode": {mode: score_prediction_rows([row for row in rows if row["answer_mode"] == mode]) for mode in sorted({row["answer_mode"] for row in rows})}},
        "mean_matched_language_loss": float(np.mean([row["matched_language_loss"] for row in rows])),
        "routing": routing,
        "answer_mode_counts": dict(sorted(Counter(row["answer_mode"] for row in rows).items())),
        "decoder_counts": dict(sorted(Counter(row["decoder"] for row in rows).items())),
        "policy_audit": {
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "formal_teacher_forced_sample_forwards": len(rows),
            "formal_decoding_sample_forwards": len(rows),
            "candidate_likelihood_sequence_forwards": sum(len(row["candidate_raw_scores"] or ()) for row in rows if row["decoder"] == "train_candidate_likelihood"),
            "parameter_prompt_scorer_checkpoint_selection_from_result": False,
            "result_use": "report_only",
        },
        "predictions": rows,
    }
    atomic_write_json(output, report)
    print(json.dumps({key: value for key, value in report.items() if key != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
