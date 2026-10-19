#!/usr/bin/env python3
"""One-time v7 formal evaluation with frozen Train-only structured decoders."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import (
    ConceptVocabulary,
    OnlineVisionLanguageCollator,
    earthvqa_task_name,
)
from agrimoe.data.earthvqa import EARTHVQA_TASK_TO_STAGE4_ID
from agrimoe.data.formal import FormalEvaluationSample, RetainedEvaluationDataset
from agrimoe.data.plant_expert import plant_expert_task_name
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.evaluation import expert_load_statistics, group_expert_mutual_information
from agrimoe.evaluation.formal_vlm import build_formal_prompt, score_prediction_rows
from agrimoe.models.language.online_bridge import OnlineVisionLanguageBridge
from scripts import audit_uft_r2s_w24_train_only_candidates_v7 as candidate_audit_v7
from scripts import evaluate_uft_r2s_w23_retained_v2 as retained_answer
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v4 as answer_v4
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v5 as answer_v5
from scripts import evaluate_uft_r2s_w24_development_choice_v6 as choice_v6
from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidate_v7
from scripts import evaluate_uft_r2s_w24_full_semantic_formal as formal_v4
from scripts import evaluate_uft_retained_rgb as retained
from scripts import train_stage2_vlm_acceptance as unified
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts.build_uft_r2s_factor_cache import load_final_visual_tokenizer

EXPECTED_STATUS = "W24_V7_FORMAL_DATASET_PREREGISTERED"
RESULT_STATUS = "W24_V7_FORMAL_DATASET_COMPLETED"
DATASETS = formal_v4.DATASETS


class PlannedInterruption(RuntimeError):
    """Signal a checkpointed preflight stop without finalizing a result."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def source_task_id(source: FormalEvaluationSample) -> int | None:
    if source.dataset == "EarthVQA":
        return EARTHVQA_TASK_TO_STAGE4_ID[earthvqa_task_name(source.task_category)]
    if source.dataset == "PlantExpertVQA":
        unified_name = unified.PLANT_TASK_MAP[
            plant_expert_task_name(source.task_category)
        ]
        return unified.TASK_TO_ID[unified_name]
    return None


def candidate_group_key(source: FormalEvaluationSample) -> str | None:
    task_id = source_task_id(source)
    return (
        candidate_v7.group_key(source.dataset, task_id, source.answer_mode)
        if task_id is not None
        else None
    )


def decoder_plan(
    source: FormalEvaluationSample,
    candidate_groups: dict[str, dict[str, Any]],
) -> tuple[str, str | None]:
    if source.answer_mode == "choice":
        if not source.valid_letters:
            raise ValueError("formal choice row lacks valid letters")
        return "constrained_first_token", None
    group = candidate_group_key(source)
    if group is not None and group in candidate_groups:
        return "train_candidate_likelihood", group
    return "greedy_generation", None


def validate_development_gate(result: dict[str, Any]) -> None:
    if (
        result.get("format_version") != 1
        or result.get("status") != candidate_v7.EXPECTED_RESULT_STATUS
        or result.get("structured_gate_passed") is not True
        or int(result.get("sample_count", -1)) != 1018
        or not result.get("decision_checks")
        or not all(result["decision_checks"].values())
    ):
        raise ValueError("v7 Development structured gate is not frozen-passing")
    policy = result.get("policy_audit", {})
    if (
        policy.get("formal_test_forwards") != 0
        or policy.get("retained_or_test_forwards") != 0
        or policy.get("parameter_updates") != 0
    ):
        raise ValueError("v7 Development selection crossed the formal/Test boundary")


def _verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return {"path": str(path), "sha256": observed}


def _verify_qwen(specification: dict[str, Any]) -> dict[str, Any]:
    root = v1.resolve_workspace_path(specification["path"])
    return {
        "path": str(root),
        "files": {
            relative: _verify(
                {"path": str(root / relative), "sha256": expected},
                f"qwen_model.{relative}",
            )
            for relative, expected in specification["files"].items()
        },
    }


def fixed_paths(protocol: dict[str, Any]) -> tuple[Path, Path, Path]:
    execution = protocol["execution"]
    return tuple(
        v1.resolve_workspace_path(execution[name])
        for name in ("output", "progress", "consumption_marker")
    )


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("W24 v7 formal protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W24 v7 formal evaluation")
    if protocol.get("dataset_key") != args.dataset:
        raise ValueError("v7 formal protocol is bound to another dataset")
    if protocol.get("dataset_role", {}).get("selection_use") != "report_only":
        raise ValueError("v7 formal result must be report-only")
    output, progress, marker = fixed_paths(protocol)
    if args.output.resolve() != output.resolve():
        raise ValueError("v7 formal output differs from the registered path")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite v7 formal output: {output}")
    if progress.resolve() != output.parent / f"{output.stem}.progress.pt":
        raise ValueError("v7 formal progress path differs from its fixed filename")
    if marker.resolve() != output.parent / f"{output.stem}.consumed.json":
        raise ValueError("v7 formal marker path differs from its fixed filename")
    if int(protocol["execution"]["checkpoint_interval_batches"]) <= 0:
        raise ValueError("v7 formal checkpoint interval must be positive")

    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("result_use") != "report_only"
        or boundary.get("parameter_updates") != 0
        or boundary.get("post_result_selection") is not False
    ):
        raise ValueError("v7 formal protocol has an invalid result/update boundary")
    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha},
        "artifacts": {},
        "runtime_inputs": {},
        "implementation": {},
        "output": str(output),
        "progress": str(progress),
        "consumption_marker": str(marker),
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = _verify(specification, name)
    for name, specification in protocol["runtime_inputs"].items():
        audit["runtime_inputs"][name] = (
            _verify_qwen(specification)
            if name == "qwen_model"
            else _verify(specification, name)
        )
    for relative, expected in protocol["implementation_sha256"].items():
        audit["implementation"][relative] = _verify(
            {"path": str(v1.CODE_ROOT / relative), "sha256": expected}, relative
        )
    audit["manifest"] = _verify(protocol["manifest"], "manifest")

    training_protocol = json.loads(
        Path(audit["artifacts"]["training_protocol"]["path"]).read_text()
    )
    if training_protocol.get("status") != answer_v5.EXPECTED_TRAINING_STATUS:
        raise ValueError("v7 formal candidate has the wrong training lineage")
    v1.validate_non_test_boundary(training_protocol)
    training_result = json.loads(
        Path(audit["artifacts"]["training_result"]["path"]).read_text()
    )
    answer_v5.validate_training_result(
        training_result, audit["artifacts"]["checkpoint"]
    )
    development = json.loads(
        Path(audit["artifacts"]["development_result"]["path"]).read_text()
    )
    validate_development_gate(development)
    candidate_result = json.loads(
        Path(audit["artifacts"]["candidate_audit"]["path"]).read_text()
    )
    candidate_v7.validate_candidate_audit(candidate_result)
    choice_result = json.loads(
        Path(audit["artifacts"]["v6_choice_result"]["path"]).read_text()
    )
    candidate_v7.validate_v6_choice_result(choice_result)
    return protocol, audit, training_protocol, candidate_result


def consumption_identity(
    *, protocol_sha256: str, dataset: str, manifest_sha256: str,
    checkpoint_sha256: str, development_result_sha256: str,
    candidate_audit_sha256: str, output: Path, progress: Path
) -> dict[str, Any]:
    identity = formal_v4.consumption_identity(
        protocol_sha256=protocol_sha256,
        dataset=dataset,
        manifest_sha256=manifest_sha256,
        checkpoint_sha256=checkpoint_sha256,
        output=output,
        progress=progress,
    )
    identity.update(
        {
            "development_result_sha256": development_result_sha256,
            "candidate_audit_sha256": candidate_audit_sha256,
            "decoder_contract": "v7 choice-first-token plus Train-only candidates",
        }
    )
    return identity


def formal_identity(
    *, protocol_sha256: str, dataset: str, manifest_sha256: str,
    checkpoint_sha256: str, development_result_sha256: str,
    candidate_audit_sha256: str, sample_ids: list[str], decoder_rows: list[str],
    batch_size: int, marker_sha256: str
) -> dict[str, Any]:
    identity = formal_v4.formal_identity(
        protocol_sha256=protocol_sha256,
        dataset=dataset,
        manifest_sha256=manifest_sha256,
        checkpoint_sha256=checkpoint_sha256,
        sample_ids=sample_ids,
        batch_size=batch_size,
        marker_sha256=marker_sha256,
    )
    identity.update(
        {
            "development_result_sha256": development_result_sha256,
            "candidate_audit_sha256": candidate_audit_sha256,
            "decoder_sequence_sha256": hashlib.sha256(
                "\n".join(decoder_rows).encode()
            ).hexdigest(),
        }
    )
    return identity


def formal_samples(
    dataset: RetainedEvaluationDataset, embeddings: torch.Tensor
) -> list[Any]:
    return retained_answer.formal_samples(dataset, embeddings)


def decoder_segments(
    sources: Sequence[FormalEvaluationSample],
    groups: dict[str, dict[str, Any]],
) -> list[tuple[tuple[str, str | None, int | None], list[int]]]:
    positions: dict[tuple[str, str | None, int | None], list[int]] = defaultdict(list)
    for position, source in enumerate(sources):
        decoder, group = decoder_plan(source, groups)
        budget = None
        if decoder == "greedy_generation":
            budget = build_formal_prompt(
                source.question,
                answer_mode=source.answer_mode,
                options=source.options,
                valid_letters=source.valid_letters,
                image_layout=(
                    "Images are provided in this order: "
                    + ", ".join(source.image_labels)
                    + "."
                    if len(source.image_paths) > 1
                    else None
                ),
            ).max_new_tokens
        positions[(decoder, group, budget)].append(position)
    return [
        (key, positions[key])
        for key in sorted(
            positions,
            key=lambda value: (value[0], value[1] or "", value[2] or -1),
        )
    ]


def decode_stage2_batch(
    *,
    bridge: torch.nn.Module,
    stage2_batch: Any,
    sources: Sequence[FormalEvaluationSample],
    prompts: Sequence[Any],
    decoder: str,
    group_key: str | None,
    candidate_groups: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[str], list[list[float]] | None]:
    """Run the exact frozen decoder selected by the formal v7 contract."""

    output = bridge(stage2_batch)
    score_rows: list[list[float]] | None = None
    if decoder == "constrained_first_token":
        candidates = tuple(source.valid_letters for source in sources)
        score_rows = bridge.score_candidate_first_tokens(stage2_batch, candidates)
        predictions = [
            choice_v6.select_candidate(candidate, scores)
            for candidate, scores in zip(candidates, score_rows)
        ]
    elif decoder == "train_candidate_likelihood":
        if group_key is None:
            raise RuntimeError("candidate decoder lacks a frozen group")
        candidates_one = tuple(
            str(entry["answer"])
            for entry in candidate_groups[group_key]["train_candidates"]
        )
        candidates = tuple(candidates_one for _ in sources)
        score_rows = bridge.score_candidate_answers(stage2_batch, candidates)
        predictions = [
            choice_v6.select_candidate(candidate, scores)
            for candidate, scores in zip(candidates, score_rows)
        ]
    elif decoder == "greedy_generation":
        budgets = {int(prompt.max_new_tokens) for prompt in prompts}
        if len(budgets) != 1:
            raise RuntimeError("formal generation budget changed within segment")
        predictions = bridge.generate(stage2_batch, max_new_tokens=budgets.pop())
    else:
        raise ValueError(f"unknown v7 formal decoder: {decoder}")
    return output, predictions, score_rows


@torch.no_grad()
def resumable_evaluate(
    *, samples: list[Any], sources: list[FormalEvaluationSample],
    online: OnlineVisionLanguageBridge, vocabulary: ConceptVocabulary,
    candidate_groups: dict[str, dict[str, Any]], device: torch.device,
    batch_size: int, progress_path: Path, identity: dict[str, Any],
    checkpoint_interval_batches: int, seed: int, collate_fn: Any | None = None,
    encode_batch: Any | None = None, max_batches: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    if max_batches is not None and max_batches <= 0:
        raise ValueError("max_batches must be positive when provided")
    segments = decoder_segments(sources, candidate_groups)
    if progress_path.exists():
        state = torch.load(progress_path, map_location="cpu", weights_only=False)
        formal_v4.validate_progress(state, identity)
        state["resume_count"] = int(state["resume_count"]) + 1
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    else:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        state = formal_v4.empty_progress(identity)

    sequence_index = int(state["next_sequence_index"])
    segment_start = 0
    for (decoder, group_key, registered_budget), positions in segments:
        segment_end = segment_start + len(positions)
        if sequence_index >= segment_end:
            segment_start = segment_end
            continue
        local_start = max(0, sequence_index - segment_start)
        selected_positions = positions[local_start:]
        prompts = [
            build_formal_prompt(
                sources[position].question,
                answer_mode=sources[position].answer_mode,
                options=sources[position].options,
                valid_letters=sources[position].valid_letters,
                image_layout=(
                    "Images are provided in this order: "
                    + ", ".join(sources[position].image_labels)
                    + "."
                    if len(sources[position].image_paths) > 1
                    else None
                ),
            )
            for position in selected_positions
        ]
        if registered_budget is not None and {
            prompt.max_new_tokens for prompt in prompts
        } != {registered_budget}:
            raise RuntimeError("formal generation segment budget changed")
        loader = DataLoader(
            [samples[position] for position in selected_positions],
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn or OnlineVisionLanguageCollator(vocabulary),
        )
        offset = 0
        for batch in loader:
            batch_positions = selected_positions[offset : offset + len(batch.answers)]
            batch_sources = [sources[position] for position in batch_positions]
            batch_prompts = prompts[offset : offset + len(batch.answers)]
            batch = batch.to(device)
            stage2_batch = encode_batch(batch) if encode_batch is not None else online.encode_batch(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output, predictions, score_rows = decode_stage2_batch(
                    bridge=online.bridge,
                    stage2_batch=stage2_batch,
                    sources=batch_sources,
                    prompts=batch_prompts,
                    decoder=decoder,
                    group_key=group_key,
                    candidate_groups=candidate_groups,
                )
            diagnostics = output.get("moe_diagnostics")
            if diagnostics is None or not diagnostics.get("layers"):
                raise RuntimeError("v7 formal evaluation lacks routing diagnostics")
            loads = torch.tensor(
                [layer["per_sample_load"] for layer in diagnostics["layers"]]
            ).mean(dim=0)
            state["per_sample_loads"].append(loads)
            state["task_ids"].append(
                stage2_batch.stage2.task_ids.masked_fill(
                    ~stage2_batch.stage2.task_mask, -1
                ).cpu()
            )
            state["modality_ids"].append(v1.dominant_modality(stage2_batch))
            for local, prediction in enumerate(predictions):
                position = batch_positions[local]
                source = sources[position]
                state["rows"][str(position)] = {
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
                    "matched_language_loss": float(
                        output["per_sample_language_loss"][local].float().cpu()
                    ),
                    "max_new_tokens": batch_prompts[local].max_new_tokens,
                    "decoder": decoder,
                    "candidate_group": group_key,
                    "candidate_scores": (
                        [float(value) for value in score_rows[local]]
                        if score_rows is not None
                        else None
                    ),
                }
            offset += len(predictions)
            state["next_sequence_index"] = int(state["next_sequence_index"]) + len(
                predictions
            )
            state["processed_batch_count"] = int(state["processed_batch_count"]) + 1
            state["torch_rng_state"] = torch.get_rng_state()
            state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
            checkpoint_due = (
                int(state["processed_batch_count"]) % checkpoint_interval_batches == 0
                or int(state["next_sequence_index"]) == len(sources)
                or max_batches is not None
                and int(state["processed_batch_count"]) >= max_batches
            )
            if checkpoint_due:
                atomic_torch_save(progress_path, state)
                print(
                    f"W24-v7-formal dataset={identity['dataset']} "
                    f"samples={state['next_sequence_index']}/{len(sources)} "
                    f"batches={state['processed_batch_count']}",
                    flush=True,
                )
            if (
                max_batches is not None
                and int(state["processed_batch_count"]) >= max_batches
                and int(state["next_sequence_index"]) < len(sources)
            ):
                raise PlannedInterruption(
                    f"planned stop after {state['processed_batch_count']} batches"
                )
        if offset != len(selected_positions):
            raise RuntimeError(f"v7 formal evaluation lost {decoder} rows")
        sequence_index = int(state["next_sequence_index"])
        segment_start = segment_end

    formal_v4.validate_progress(state, identity)
    if int(state["next_sequence_index"]) != len(sources):
        raise RuntimeError("v7 formal evaluation did not reach every row")
    rows = [state["rows"][str(position)] for position in range(len(sources))]
    per_sample_load = torch.cat(list(state["per_sample_loads"]))
    routing = expert_load_statistics(per_sample_load.mean(dim=0))
    routing.update(
        {
            "task_expert_mutual_information": group_expert_mutual_information(
                torch.cat(list(state["task_ids"])), per_sample_load
            ),
            "modality_expert_mutual_information": group_expert_mutual_information(
                torch.cat(list(state["modality_ids"])), per_sample_load
            ),
        }
    )
    return rows, routing, {
        "path": str(progress_path.resolve()),
        "sha256": sha256_file(progress_path),
        "processed_batch_count": int(state["processed_batch_count"]),
        "resume_count": int(state["resume_count"]),
        "sample_count": len(rows),
    }


def mode_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        mode: score_prediction_rows(selected)
        for mode, selected in sorted(
            (mode, [row for row in rows if row["answer_mode"] == mode])
            for mode in {str(row["answer_mode"]) for row in rows}
        )
    }


def main() -> None:
    args = parse_args()
    protocol, audit, training_protocol, candidate_result = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    manifest_spec = protocol["manifest"]
    manifest_payload = json.loads(Path(audit["manifest"]["path"]).read_text())
    if int(manifest_payload.get("retained_question_count", -1)) != int(
        manifest_spec["sample_count"]
    ):
        raise ValueError("v7 formal manifest count changed before consumption")
    output, progress, marker_path = fixed_paths(protocol)
    marker_identity = consumption_identity(
        protocol_sha256=audit["protocol"]["sha256"],
        dataset=args.dataset,
        manifest_sha256=manifest_spec["sha256"],
        checkpoint_sha256=audit["artifacts"]["checkpoint"]["sha256"],
        development_result_sha256=audit["artifacts"]["development_result"]["sha256"],
        candidate_audit_sha256=audit["artifacts"]["candidate_audit"]["sha256"],
        output=output,
        progress=progress,
    )
    marker_audit = formal_v4.ensure_consumption_marker(marker_path, marker_identity)

    dataset = RetainedEvaluationDataset(
        Path(audit["manifest"]["path"]),
        expected_manifest_sha256=manifest_spec["sha256"],
        verify_image_hashes=True,
    )
    if len(dataset) != int(manifest_spec["sample_count"]):
        raise ValueError("v7 formal retained sample count changed")
    device = torch.device("cuda")
    qwen_root = v1.resolve_workspace_path(protocol["runtime_inputs"]["qwen_model"]["path"])
    embeddings = retained.encode_qwen_questions(
        [sample.question for sample in dataset.samples], qwen_root, device
    )
    gc.collect()
    torch.cuda.empty_cache()
    samples = formal_samples(dataset, embeddings)
    groups = candidate_v7.eligible_candidate_groups(candidate_result)
    plans = [decoder_plan(source, groups) for source in dataset.samples]
    segment_keys = {
        position: key
        for key, positions in decoder_segments(dataset.samples, groups)
        for position in positions
    }
    decoder_rows = [
        "\t".join(
            (
                source.sample_id,
                decoder,
                group or "",
                str(segment_keys[position][2] or ""),
                hashlib.sha256(
                    "\n".join(
                        entry["answer"] for entry in groups[group]["train_candidates"]
                    ).encode()
                ).hexdigest()
                if group is not None
                else "",
            )
        )
        for position, (source, (decoder, group)) in enumerate(
            zip(dataset.samples, plans)
        )
    ]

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
    visual_args = SimpleNamespace(
        stage1_checkpoint=Path(audit["runtime_inputs"]["stage1_checkpoint"]["path"]),
        dofa_checkpoint=Path(audit["runtime_inputs"]["dofa_checkpoint"]["path"]),
        dofa_source_root=v1.resolve_workspace_path("DOFA"),
        u2_checkpoint=Path(audit["runtime_inputs"]["u2_checkpoint"]["path"]),
        r6_run_dir=Path(audit["runtime_inputs"]["r6_run_config"]["path"]).parent,
    )
    visual, adapter, visual_audit = load_final_visual_tokenizer(visual_args, device)
    online = (
        OnlineVisionLanguageBridge(
            visual, model, unfrozen_visual_blocks=0, rgb_adapter=adapter
        )
        .to(device)
        .requires_grad_(False)
        .eval()
    )
    vocabulary = ConceptVocabulary.load(
        Path(audit["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    identity = formal_identity(
        protocol_sha256=audit["protocol"]["sha256"],
        dataset=args.dataset,
        manifest_sha256=manifest_spec["sha256"],
        checkpoint_sha256=audit["artifacts"]["checkpoint"]["sha256"],
        development_result_sha256=audit["artifacts"]["development_result"]["sha256"],
        candidate_audit_sha256=audit["artifacts"]["candidate_audit"]["sha256"],
        sample_ids=[str(sample.sample_id) for sample in dataset.samples],
        decoder_rows=decoder_rows,
        batch_size=int(protocol["execution"]["batch_size"]),
        marker_sha256=marker_audit["sha256"],
    )
    rows, routing, progress_audit = resumable_evaluate(
        samples=samples,
        sources=dataset.samples,
        online=online,
        vocabulary=vocabulary,
        candidate_groups=groups,
        device=device,
        batch_size=int(protocol["execution"]["batch_size"]),
        progress_path=progress,
        identity=identity,
        checkpoint_interval_batches=int(
            protocol["execution"]["checkpoint_interval_batches"]
        ),
        seed=seed,
    )
    metrics = score_prediction_rows(rows)
    decoder_counts = dict(sorted(Counter(row["decoder"] for row in rows).items()))
    candidate_sequence_forwards = sum(
        len(row["candidate_scores"] or [])
        for row in rows
        if row["decoder"] == "train_candidate_likelihood"
    )
    report = {
        "format_version": 1,
        "scope": "W24 v7 frozen one-time formal dataset evaluation",
        "status": RESULT_STATUS,
        "dataset_key": args.dataset,
        "evaluation_role": protocol["dataset_role"],
        "dataset": dataset.samples[0].dataset,
        "split": dataset.samples[0].split,
        "sample_count": len(rows),
        "protocol": audit["protocol"],
        "manifest": manifest_spec,
        "audit": audit,
        "consumption_marker_audit": marker_audit,
        "progress_audit": progress_audit,
        "model_audit": model_audit,
        "checkpoint_audit": checkpoint_audit,
        "semantic_inference_audit": semantic_audit,
        "visual_audit": visual_audit,
        "metrics": {**metrics, "by_answer_mode": mode_metrics(rows)},
        "mean_matched_language_loss": float(
            np.mean([row["matched_language_loss"] for row in rows])
        ),
        "routing": routing,
        "answer_mode_counts": dict(
            sorted(Counter(row["answer_mode"] for row in rows).items())
        ),
        "decoder_counts": decoder_counts,
        "policy_audit": {
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "formal_teacher_forced_sample_forwards": len(rows),
            "formal_decoding_sample_forwards": len(rows),
            "candidate_likelihood_sequence_forwards": candidate_sequence_forwards,
            "parameter_prompt_scorer_checkpoint_selection_from_result": False,
            "result_use": "report_only",
        },
        "predictions": rows,
    }
    atomic_write_json(output, report)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "predictions"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
