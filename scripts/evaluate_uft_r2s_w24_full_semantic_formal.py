#!/usr/bin/env python3
"""One-time, resumable W24 full-semantic formal evaluation.

The runner accepts only SHA-frozen manifests registered after the W24
Development answer-mode gate.  It creates a dataset-specific consumption
marker before the first retained forward, supports exact row/routing resume,
and never exposes a parameter, prompt, scorer, or checkpoint selection path.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, OnlineVisionLanguageCollator
from agrimoe.data.formal import RetainedEvaluationDataset
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.evaluation import expert_load_statistics, group_expert_mutual_information
from agrimoe.evaluation.formal_vlm import build_formal_prompt, score_prediction_rows
from agrimoe.models.language.online_bridge import OnlineVisionLanguageBridge
from scripts import evaluate_uft_r2s_w23_retained_v2 as retained_answer
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v4 as answer_v4
from scripts import evaluate_uft_retained_rgb as retained
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts.build_uft_r2s_factor_cache import load_final_visual_tokenizer

EXPECTED_STATUS = "W24_V4_FULL_SEMANTIC_FORMAL_ONE_TIME_PREREGISTERED"
RESULT_STATUS = "W24_V4_FULL_SEMANTIC_FORMAL_COMPLETED"
DATASETS = (
    "cddm",
    "plantexpertvqa",
    "earthvqa_val",
    "agmmu",
    "agromind_as",
    "agromind_co",
    "agromind_gsr",
    "agromind_oc",
    "agromind_pdd",
    "agromind_pl",
    "agromind_vpr",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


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


def _fixed_dataset_paths(
    protocol: dict[str, Any], dataset: str
) -> tuple[Path, Path, Path]:
    execution = protocol["execution"]
    return tuple(
        v1.resolve_workspace_path(execution[name][dataset])
        for name in ("outputs", "progress", "consumption_markers")
    )


def validate_development_gate(result: dict[str, Any]) -> None:
    if (
        result.get("status") != "W24_V4_DEVELOPMENT_ANSWER_MODE_COMPARISON_COMPLETED"
        or result.get("answer_mode_gate_passed") is not True
        or int(result.get("sample_count", -1)) != 4867
        or not result.get("decision_checks")
        or not all(result["decision_checks"].values())
    ):
        raise ValueError("W24 v4 Development answer-mode gate is not frozen-passing")
    policy = result.get("policy_audit", {})
    if (
        policy.get("formal_test_forwards") != 0
        or policy.get("retained_or_test_forwards") != 0
        or policy.get("parameter_updates") != 0
    ):
        raise ValueError("Development selection crossed the formal/Test boundary")


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("W24 formal protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W24 v4 formal evaluation")
    if args.dataset not in protocol.get("manifests", {}):
        raise ValueError("dataset is absent from the frozen formal protocol")
    output, progress, marker = _fixed_dataset_paths(protocol, args.dataset)
    if args.output.resolve() != output.resolve():
        raise ValueError("formal output differs from the registered path")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite formal output: {output}")
    expected_progress = output.parent / f"{output.stem}.progress.pt"
    expected_marker = output.parent / f"{output.stem}.consumed.json"
    if progress.resolve() != expected_progress.resolve():
        raise ValueError("formal progress path differs from its fixed filename")
    if marker.resolve() != expected_marker.resolve():
        raise ValueError("formal consumption marker differs from its fixed filename")
    if int(protocol["execution"]["checkpoint_interval_batches"][args.dataset]) <= 0:
        raise ValueError("formal checkpoint interval must be positive")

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
    manifest = _verify(protocol["manifests"][args.dataset], f"manifest.{args.dataset}")
    audit["manifest"] = manifest

    training_protocol = json.loads(Path(audit["artifacts"]["training_protocol"]["path"]).read_text())
    if training_protocol.get("status") != answer_v4.EXPECTED_TRAINING_STATUS:
        raise ValueError("formal candidate has the wrong W24 training lineage")
    v1.validate_non_test_boundary(training_protocol)
    development = json.loads(Path(audit["artifacts"]["development_answer_result"]["path"]).read_text())
    validate_development_gate(development)
    training_result = json.loads(Path(audit["artifacts"]["training_result"]["path"]).read_text())
    answer_v4.validate_training_result(training_result, audit["artifacts"]["checkpoint"])
    if protocol["dataset_roles"][args.dataset]["selection_use"] != "report_only":
        raise ValueError("formal result must be report-only")
    return protocol, audit, training_protocol


def consumption_identity(
    *, protocol_sha256: str, dataset: str, manifest_sha256: str, checkpoint_sha256: str,
    output: Path, progress: Path
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "scope": "one-time W24 formal dataset consumption",
        "protocol_sha256": protocol_sha256,
        "dataset": dataset,
        "manifest_sha256": manifest_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "output": str(output.resolve()),
        "progress": str(progress.resolve()),
        "parameter_or_prompt_selection_from_result": False,
        "consumed": True,
    }


def ensure_consumption_marker(path: Path, identity: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(identity, indent=2, sort_keys=True) + "\n").encode()
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        existing = json.loads(path.read_text())
        if existing != identity:
            raise ValueError("formal consumption marker identity mismatch")
        return {"path": str(path.resolve()), "sha256": sha256_file(path), "resumed": True}
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    return {"path": str(path.resolve()), "sha256": sha256_file(path), "resumed": False}


def formal_identity(
    *, protocol_sha256: str, dataset: str, manifest_sha256: str,
    checkpoint_sha256: str, sample_ids: list[str], batch_size: int,
    marker_sha256: str
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "protocol_sha256": protocol_sha256,
        "dataset": dataset,
        "manifest_sha256": manifest_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "sample_count": len(sample_ids),
        "sample_order_sha256": hashlib.sha256("\n".join(sample_ids).encode()).hexdigest(),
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
        raise ValueError("formal resume identity mismatch")
    next_index = int(state.get("next_sequence_index", -1))
    if not 0 <= next_index <= int(identity["sample_count"]):
        raise ValueError("formal resume sequence index is invalid")
    if len(state.get("rows", {})) != next_index:
        raise ValueError("formal resume rows are misaligned")
    for name in ("per_sample_loads", "task_ids", "modality_ids"):
        observed = sum(int(value.shape[0]) for value in state.get(name, []))
        if observed != next_index:
            raise ValueError(f"formal resume {name} is misaligned")


def _formal_samples(dataset: RetainedEvaluationDataset, embeddings: torch.Tensor) -> list[Any]:
    return retained_answer.formal_samples(dataset, embeddings)


@torch.no_grad()
def resumable_evaluate(
    *, samples: list[Any], sources: list[Any], online: OnlineVisionLanguageBridge,
    vocabulary: ConceptVocabulary, device: torch.device, batch_size: int,
    progress_path: Path, identity: dict[str, Any], checkpoint_interval_batches: int,
    seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    positions_by_mode: dict[str, list[int]] = defaultdict(list)
    max_tokens: dict[str, int] = {}
    for position, source in enumerate(sources):
        prompt = build_formal_prompt(
            source.question,
            answer_mode=source.answer_mode,
            options=source.options,
            valid_letters=source.valid_letters,
            image_layout=(
                "Images are provided in this order: " + ", ".join(source.image_labels) + "."
                if len(source.image_paths) > 1
                else None
            ),
        )
        positions_by_mode[source.answer_mode].append(position)
        if source.answer_mode in max_tokens and max_tokens[source.answer_mode] != prompt.max_new_tokens:
            raise ValueError("answer-mode generation budget is not deterministic")
        max_tokens[source.answer_mode] = prompt.max_new_tokens
    segments = [(mode, positions) for mode, positions in sorted(positions_by_mode.items())]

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
    for mode, positions in segments:
        segment_end = segment_start + len(positions)
        if sequence_index >= segment_end:
            segment_start = segment_end
            continue
        local_start = max(0, sequence_index - segment_start)
        selected_positions = positions[local_start:]
        loader = DataLoader(
            [samples[position] for position in selected_positions],
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=OnlineVisionLanguageCollator(vocabulary),
        )
        offset = 0
        for batch in loader:
            batch = batch.to(device)
            stage2_batch = online.encode_batch(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = online.bridge(stage2_batch)
            predictions = online.bridge.generate(
                stage2_batch, max_new_tokens=max_tokens[mode]
            )
            diagnostics = output.get("moe_diagnostics")
            if diagnostics is None or not diagnostics.get("layers"):
                raise RuntimeError("formal full-semantic evaluation lacks routing diagnostics")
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
                position = selected_positions[offset + local]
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
                    "max_new_tokens": max_tokens[mode],
                }
            offset += len(predictions)
            state["next_sequence_index"] = int(state["next_sequence_index"]) + len(predictions)
            state["processed_batch_count"] = int(state["processed_batch_count"]) + 1
            state["torch_rng_state"] = torch.get_rng_state()
            state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
            if (
                int(state["processed_batch_count"]) % checkpoint_interval_batches == 0
                or int(state["next_sequence_index"]) == len(sources)
            ):
                atomic_torch_save(progress_path, state)
                print(
                    f"W24-formal dataset={identity['dataset']} "
                    f"samples={state['next_sequence_index']}/{len(sources)} "
                    f"batches={state['processed_batch_count']}",
                    flush=True,
                )
        if offset != len(selected_positions):
            raise RuntimeError(f"formal evaluation lost {mode} samples")
        sequence_index = int(state["next_sequence_index"])
        segment_start = segment_end

    validate_progress(state, identity)
    if int(state["next_sequence_index"]) != len(sources):
        raise RuntimeError("formal evaluation did not reach every retained row")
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


def _mode_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        mode: score_prediction_rows(selected)
        for mode, selected in sorted(
            (mode, [row for row in rows if row["answer_mode"] == mode])
            for mode in {str(row["answer_mode"]) for row in rows}
        )
    }


def main() -> None:
    args = parse_args()
    protocol, audit, training_protocol = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    manifest_spec = protocol["manifests"][args.dataset]
    dataset = RetainedEvaluationDataset(
        v1.resolve_workspace_path(manifest_spec["path"]),
        expected_manifest_sha256=manifest_spec["sha256"],
        verify_image_hashes=True,
    )
    if len(dataset) != int(manifest_spec["sample_count"]):
        raise ValueError("formal sample count differs from the frozen protocol")
    output, progress, marker_path = _fixed_dataset_paths(protocol, args.dataset)
    marker_identity = consumption_identity(
        protocol_sha256=audit["protocol"]["sha256"],
        dataset=args.dataset,
        manifest_sha256=manifest_spec["sha256"],
        checkpoint_sha256=audit["artifacts"]["checkpoint"]["sha256"],
        output=output,
        progress=progress,
    )
    marker_audit = ensure_consumption_marker(marker_path, marker_identity)

    device = torch.device("cuda")
    qwen_root = v1.resolve_workspace_path(protocol["runtime_inputs"]["qwen_model"]["path"])
    embeddings = retained.encode_qwen_questions(
        [sample.question for sample in dataset.samples], qwen_root, device
    )
    gc.collect()
    torch.cuda.empty_cache()
    samples = _formal_samples(dataset, embeddings)

    model, model_audit = answer_v4.build_candidate(training_protocol, device)
    checkpoint_audit = tri.load_frozen_checkpoint(
        model,
        label=answer_v4.CANDIDATE_LABEL,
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
        OnlineVisionLanguageBridge(visual, model, unfrozen_visual_blocks=0, rgb_adapter=adapter)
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
        sample_ids=[str(sample.sample_id) for sample in dataset.samples],
        batch_size=int(protocol["execution"]["batch_size"]),
        marker_sha256=marker_audit["sha256"],
    )
    rows, routing, progress_audit = resumable_evaluate(
        samples=samples,
        sources=dataset.samples,
        online=online,
        vocabulary=vocabulary,
        device=device,
        batch_size=int(protocol["execution"]["batch_size"]),
        progress_path=progress,
        identity=identity,
        checkpoint_interval_batches=int(
            protocol["execution"]["checkpoint_interval_batches"][args.dataset]
        ),
        seed=seed,
    )
    metrics = score_prediction_rows(rows)
    report = {
        "format_version": 1,
        "scope": "W24 frozen full-semantic one-time formal evaluation",
        "status": RESULT_STATUS,
        "dataset_key": args.dataset,
        "evaluation_role": protocol["dataset_roles"][args.dataset],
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
        "metrics": {**metrics, "by_answer_mode": _mode_metrics(rows)},
        "mean_matched_language_loss": float(
            np.mean([row["matched_language_loss"] for row in rows])
        ),
        "routing": routing,
        "answer_mode_counts": dict(
            sorted(Counter(row["answer_mode"] for row in rows).items())
        ),
        "policy_audit": {
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "formal_teacher_forced_sample_forwards": len(rows),
            "formal_generation_sample_forwards": len(rows),
            "formal_test_forwards": len(rows) * 2,
            "parameter_prompt_scorer_checkpoint_selection_from_result": False,
            "result_use": "report_only",
        },
        "predictions": rows,
    }
    atomic_write_json(output, report)
    print(json.dumps({key: value for key, value in report.items() if key != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
