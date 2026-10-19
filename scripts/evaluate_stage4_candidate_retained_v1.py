#!/usr/bin/env python3
"""Evaluate one frozen Stage-4 seed with source-resolved answer contracts."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    RetainedEvaluationDataset,
    VisionLanguageCollator,
)
from agrimoe.data.earthvqa import earthvqa_task_name
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import score_prediction_rows
from scripts.evaluate_stage3_spectral_interventions import (
    build_bridge,
    load_resized_trainable_state,
)
from scripts.evaluate_uft_r2s_w23_retained_v2 import formal_samples
from scripts.train_stage2_vlm_acceptance import build_visual_tokenizer, encode_samples

EXPECTED_STATUS = "STAGE4_ANSWER_MODE_FORMAL_PREREGISTERED"
EARTH_TASK_IDS = {
    "land_cover_description": 6,
    "land_cover_presence": 7,
    "spatial_relation": 8,
    "geographic_context": 9,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def verify(path: Path, expected_sha256: str, label: str) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected_sha256}")
    return {"path": str(path.resolve()), "sha256": observed}


def validate_execution_schedule(
    protocol: dict[str, Any],
    dataset: str,
    *,
    protocol_sha256: str,
) -> list[dict[str, Any]]:
    order = protocol["execution"]["dataset_order"]
    if len(order) != len(set(order)) or set(order) != set(protocol["manifests"]):
        raise ValueError("frozen dataset order must contain every manifest exactly once")
    dataset_index = order.index(dataset)
    receipts = []
    for predecessor in order[:dataset_index]:
        for seed, checkpoint in protocol["checkpoints"].items():
            path = (
                Path(protocol["execution"]["output_root"])
                / f"seed_{seed}"
                / f"{predecessor}.json"
            )
            if not path.is_file():
                raise ValueError(
                    "formal dataset order violation: missing predecessor result "
                    f"{path}"
                )
            report = json.loads(path.read_text())
            expected = {
                "status": "STAGE4_ANSWER_MODE_FORMAL_COMPLETED",
                "seed": int(seed),
                "protocol_sha256": protocol_sha256,
                "checkpoint_sha256": checkpoint["sha256"],
            }
            observed = {key: report.get(key) for key in expected}
            if observed != expected:
                raise ValueError(f"invalid predecessor result identity: {path}")
            receipts.append(
                {
                    "dataset": predecessor,
                    "seed": int(seed),
                    "path": str(path.resolve()),
                    "sha256": sha256_file(path),
                }
            )
    return receipts


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_sha = sha256_file(args.protocol)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("Stage-4 formal protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize Stage-4 retained evaluation")
    seed_key = str(args.seed)
    if seed_key not in protocol["checkpoints"]:
        raise ValueError(f"seed is absent from the formal protocol: {args.seed}")
    if args.dataset not in protocol["manifests"]:
        raise ValueError(f"dataset is absent from the formal protocol: {args.dataset}")
    expected_output = (
        Path(protocol["execution"]["output_root"])
        / f"seed_{args.seed}"
        / f"{args.dataset}.json"
    ).resolve()
    if args.output.resolve() != expected_output:
        raise ValueError("output path differs from the frozen protocol")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite formal result: {args.output}")
    audit: dict[str, Any] = {
        "protocol": {"path": str(args.protocol.resolve()), "sha256": protocol_sha},
        "inputs": {},
        "implementation": {},
    }
    for name, item in protocol["inputs"].items():
        audit["inputs"][name] = verify(Path(item["path"]), item["sha256"], name)
    for relative, expected in protocol["implementation_sha256"].items():
        audit["implementation"][relative] = verify(Path(relative), expected, relative)
    checkpoint = protocol["checkpoints"][seed_key]
    audit["checkpoint"] = verify(
        Path(checkpoint["path"]), checkpoint["sha256"], f"seed {args.seed} checkpoint"
    )
    audit["completed_predecessors"] = validate_execution_schedule(
        protocol,
        args.dataset,
        protocol_sha256=protocol_sha,
    )
    manifest = protocol["manifests"][args.dataset]
    audit["manifest"] = verify(
        Path(manifest["path"]), manifest["sha256"], f"{args.dataset} manifest"
    )
    return protocol, audit


def apply_stage4_task_ids(samples: list[Any], sources: Sequence[Any]) -> list[Any]:
    adjusted = []
    for sample, source in zip(samples, sources):
        if source.dataset == "EarthVQA":
            task = earthvqa_task_name(source.task_category)
            semantics = AgriculturalSemantics(
                task_id=EARTH_TASK_IDS[task],
                task_description=task.replace("_", " "),
            )
            sample = replace(sample, semantics=semantics, task_id=EARTH_TASK_IDS[task])
        adjusted.append(sample)
    return adjusted


@torch.no_grad()
def encode_questions(
    questions: Sequence[str], tokenizer: Any, language_model: Any, device: torch.device
) -> torch.Tensor:
    outputs = []
    embedding = language_model.get_input_embeddings()
    for start in range(0, len(questions), 16):
        encoded = tokenizer(
            list(questions[start : start + 16]),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(device)
        hidden = embedding(encoded.input_ids)
        mask = encoded.attention_mask.to(hidden.dtype)[:, :, None]
        outputs.append(((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).float().cpu())
    return torch.cat(outputs)


def progress_path(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".predictions.jsonl")


def read_resume(
    path: Path,
    samples: Sequence[Any],
    *,
    protocol_sha256: str,
    checkpoint_sha256: str,
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) > len(samples):
        raise ValueError("formal resume contains too many predictions")
    for index, row in enumerate(rows):
        source = samples[index]
        identity = (row.get("sample_id"), row.get("question_id"), row.get("dataset"))
        expected = (source.sample_id, source.question_id, source.dataset)
        if identity != expected:
            raise ValueError(f"formal resume identity drift at row {index}")
        if row.get("protocol_sha256") != protocol_sha256:
            raise ValueError("formal resume protocol SHA drifted")
        if row.get("checkpoint_sha256") != checkpoint_sha256:
            raise ValueError("formal resume checkpoint SHA drifted")
    return rows


_PROGRESS_WRITE_COUNTS: dict[Path, int] = {}


def append_jsonl(path: Path, row: dict[str, Any], *, fsync_stride: int = 16) -> None:
    if fsync_stride < 1:
        raise ValueError("fsync_stride must be positive")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        count = _PROGRESS_WRITE_COUNTS.get(path, 0) + 1
        _PROGRESS_WRITE_COUNTS[path] = count
        if count % fsync_stride == 0:
            os.fsync(stream.fileno())


def sync_jsonl(path: Path) -> None:
    if not path.is_file():
        return
    with path.open("a") as stream:
        stream.flush()
        os.fsync(stream.fileno())


def compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if key != "per_sample"}


def score_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    overall = compact_metrics(score_prediction_rows(rows))
    by_mode: dict[str, Any] = {}
    for mode in sorted({str(row["answer_mode"]) for row in rows}):
        selected = [row for row in rows if row["answer_mode"] == mode]
        by_mode[mode] = compact_metrics(score_prediction_rows(selected))
    return {**overall, "by_answer_mode": by_mode}


def build_model(protocol: dict[str, Any], checkpoint: Path, device: torch.device) -> Any:
    paths = protocol["runtime"]
    model_args = SimpleNamespace(
        query_config=Path(paths["query_config"]),
        qwen_model=Path(paths["qwen_model"]),
        stage2_checkpoint=Path(paths["stage2_checkpoint"]),
        stage3_checkpoint=Path(paths["stage3_checkpoint"]),
        modality_mi_weight=0.04,
        condition_only_router=True,
        visual_condition_router=True,
        router_warmup_fraction=0.0,
        router_noise_end_fraction=0.95,
        router_freeze_fraction=1.0,
    )
    vocabulary = ConceptVocabulary.load(Path(paths["concept_vocabulary"]))
    bridge, base_load = build_bridge(
        model_args,
        vocabulary,
        device,
        tasks=tuple(f"frozen_task_{index}" for index in range(13)),
    )
    stage4_load = load_resized_trainable_state(bridge, checkpoint)
    if stage4_load["exact_tensors"] != 523 or stage4_load["other_skipped_tensors"]:
        raise ValueError(f"Stage-4 checkpoint load was not exact: {stage4_load}")
    return bridge.eval(), vocabulary, {"base": base_load, "stage4": stage4_load}


def main() -> None:
    args = parse_args()
    protocol, audit = load_protocol(args)
    seed_key = str(args.seed)
    manifest = protocol["manifests"][args.dataset]
    dataset = RetainedEvaluationDataset(
        Path(manifest["path"]),
        expected_manifest_sha256=manifest["sha256"],
        verify_image_hashes=True,
    )
    if len(dataset) != int(manifest["sample_count"]):
        raise ValueError("retained sample count differs from the frozen protocol")
    checkpoint = Path(protocol["checkpoints"][seed_key]["path"])
    checkpoint_sha = protocol["checkpoints"][seed_key]["sha256"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bridge, vocabulary, model_load = build_model(protocol, checkpoint, device)
    tokenizer = AutoTokenizer.from_pretrained(
        protocol["runtime"]["qwen_model"], local_files_only=True
    )
    visual_args = SimpleNamespace(
        stage1_checkpoint=Path(protocol["runtime"]["stage1_checkpoint"]),
        dofa_checkpoint=Path(protocol["runtime"]["dofa_checkpoint"]),
        dofa_source_root=Path(protocol["runtime"]["dofa_source_root"]),
    )
    visual_tokenizer = build_visual_tokenizer(visual_args, device)
    raw_path = progress_path(args.output)
    rows = read_resume(
        raw_path,
        dataset.samples,
        protocol_sha256=args.protocol_sha256,
        checkpoint_sha256=checkpoint_sha,
    )
    chunk_size = int(protocol["execution"]["encoding_chunk_size"])
    batch_size = int(protocol["execution"]["batch_size"])
    collator = VisionLanguageCollator(vocabulary)
    for start in range(len(rows), len(dataset), chunk_size):
        sources = dataset.samples[start : min(start + chunk_size, len(dataset))]
        placeholders = torch.zeros(len(sources), 2048)
        online = formal_samples(SimpleNamespace(samples=sources), placeholders)
        online = apply_stage4_task_ids(online, sources)
        embeddings = encode_questions(
            [sample.question for sample in online], tokenizer, bridge.language_model, device
        )
        encoded = encode_samples(online, visual_tokenizer, embeddings, device)
        loader = DataLoader(
            encoded,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collator,
        )
        source_offset = 0
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                predictions = bridge.generate(
                    batch, max_new_tokens=int(protocol["execution"]["max_new_tokens"])
                )
                for offset, prediction in enumerate(predictions):
                    source = sources[source_offset + offset]
                    row = {
                        "sample_id": source.sample_id,
                        "question_id": source.question_id,
                        "dataset": source.dataset,
                        "split": source.split,
                        "task_category": source.task_category,
                        "question": source.question,
                        "reference": source.answer,
                        "prediction": str(prediction).strip(),
                        "answer_mode": source.answer_mode,
                        "options": list(source.options),
                        "valid_letters": list(source.valid_letters),
                        "image_labels": list(source.image_labels),
                        "matched_loss": None,
                        "protocol_sha256": args.protocol_sha256,
                        "checkpoint_sha256": checkpoint_sha,
                    }
                    append_jsonl(
                        raw_path,
                        row,
                        fsync_stride=int(protocol["execution"]["progress_fsync_stride"]),
                    )
                    rows.append(row)
                source_offset += len(predictions)
        sync_jsonl(raw_path)
        print(f"evaluated={len(rows)}/{len(dataset)}", flush=True)
    metrics = score_rows(rows)
    report = {
        "format_version": 1,
        "scope": "Stage-4 source-resolved answer-mode retained evaluation",
        "status": "STAGE4_ANSWER_MODE_FORMAL_COMPLETED",
        "evaluation_role": protocol["evaluation_contract"][args.dataset],
        "seed": args.seed,
        "dataset": dataset.samples[0].dataset,
        "split": dataset.samples[0].split,
        "sample_count": len(rows),
        "protocol_sha256": args.protocol_sha256,
        "checkpoint_sha256": checkpoint_sha,
        "audit": audit,
        "model_load": model_load,
        "metrics": metrics,
        "mean_matched_loss": None,
        "predictions_jsonl": str(raw_path.resolve()),
        "policy_audit": {
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "formal_test_forwards": len(rows),
        },
    }
    atomic_write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
