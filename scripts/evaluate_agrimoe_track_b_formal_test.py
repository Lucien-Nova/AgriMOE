#!/usr/bin/env python3
"""Run one frozen AgriMoE Track B seed on the Retained Test cache only."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.evaluation.formal_vlm import score_prediction_rows
from agrimoe.evaluation.moe import (
    concept_expert_mutual_information,
    expert_load_statistics,
    group_expert_mutual_information,
)

try:
    from scripts.evaluate_agrimoe_track_b_calibration import _load_frozen_model  # noqa: I001
    from scripts.run_agrimoe_track_b import (  # noqa: I001
        EPOCHS,
        EFFECTIVE_BATCH,
        TOTAL_UPDATES,
    )
except ModuleNotFoundError:
    from evaluate_agrimoe_track_b_calibration import (  # type: ignore[no-redef]  # noqa: I001
        _load_frozen_model,
    )
    from run_agrimoe_track_b import (  # type: ignore[no-redef]  # noqa: I001
        EPOCHS,
        EFFECTIVE_BATCH,
        TOTAL_UPDATES,
    )


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs/formal_comparisons/stage3/agrimoe_track_b_formal_test_v1.json"
REGISTERED_SEEDS = (20260911, 20260912, 20260913)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _checked(path: Path, expected: str | None = None) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    observed = sha256_file(path)
    if expected is not None and observed != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {observed} != {expected}")
    return {"path": str(path), "sha256": observed}


def _load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    actual = sha256_file(args.protocol)
    if actual != args.protocol_sha256:
        raise ValueError("formal AgriMoE Test protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "AGRIMOE_TRACK_B_FORMAL_RETAINED_PREREGISTERED":
        raise PermissionError("protocol does not authorize AgriMoE Retained Test")
    if args.seed not in REGISTERED_SEEDS:
        raise ValueError("seed is not one of the three registered formal seeds")
    return protocol, actual


def _validate_inputs(
    args: argparse.Namespace, protocol: dict[str, Any], protocol_sha: str
) -> tuple[Path, Path, Path, dict[str, Any]]:
    seed_spec = protocol["checkpoints"][str(args.seed)]
    checkpoint = _resolve(seed_spec["path"])
    _checked(checkpoint, seed_spec["sha256"])
    summary_path = checkpoint.parent / "train_summary.json"
    summary = json.loads(summary_path.read_text())
    if (
        summary.get("status") != "PASS"
        or summary.get("seed") != args.seed
        or summary.get("epochs") != EPOCHS
        or summary.get("total_optimizer_updates") != TOTAL_UPDATES
        or summary.get("effective_batch_size") != EFFECTIVE_BATCH
        or summary.get("sealed_test_used") is not False
        or Path(summary.get("checkpoint", "")).resolve() != checkpoint.resolve()
    ):
        raise ValueError("training summary does not authorize this frozen seed")
    cache_path = _resolve(protocol["cache"]["path"])
    audit_path = _resolve(protocol["cache"]["audit_path"])
    audit = json.loads(audit_path.read_text())
    actual_cache_sha = sha256_file(cache_path)
    if (
        audit.get("status") != "PASS"
        or audit.get("sealed_test_used") is not True
        or audit.get("cache_sha256") != actual_cache_sha
        or audit.get("record_count") != protocol["data"]["total_records"]
    ):
        raise PermissionError("formal Test cache audit does not authorize this run")
    payload = load_private_mmap_cache(cache_path)
    if payload.get("provenance", {}).get("protocol", {}).get("sha256") != protocol_sha:
        raise ValueError("formal Test cache was built under another protocol")
    if len(payload.get("samples", ())) != int(protocol["data"]["total_records"]):
        raise ValueError("formal Test cache sample count drifted")
    return checkpoint, cache_path, summary_path, payload


def _compact(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if key != "per_sample"}


def _group_metrics(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return {
        name: _compact(score_prediction_rows(selected))
        for name, selected in sorted(groups.items())
    }


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    count = getattr(_append_jsonl, "count", 0) + 1
    _append_jsonl.count = count  # type: ignore[attr-defined]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        if count % 16 == 0:
            os.fsync(stream.fileno())


def _read_resume(
    path: Path,
    records: list[dict[str, Any]],
    protocol_sha: str,
    checkpoint_sha: str,
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) > len(records):
        raise ValueError("formal Test resume contains too many rows")
    for index, row in enumerate(rows):
        expected = records[index]
        if (row.get("sample_id"), row.get("question_id"), row.get("dataset")) != (
            expected["sample_id"], expected["question_id"], expected["dataset"]
        ):
            raise ValueError(f"formal Test resume identity drift at row {index}")
        if (
            row.get("protocol_sha256") != protocol_sha
            or row.get("checkpoint_sha256") != checkpoint_sha
        ):
            raise ValueError("formal Test resume hash identity drifted")
    return rows


def _routing_summary(
    loads: list[torch.Tensor], task_ids: list[torch.Tensor], datasets: list[torch.Tensor],
    concept_targets: list[torch.Tensor], concept_masks: list[torch.Tensor],
) -> dict[str, Any] | None:
    if not loads:
        return None
    per_sample = torch.cat(loads)
    tasks = torch.cat(task_ids)
    dataset_ids = torch.cat(datasets)
    concepts = torch.cat(concept_targets)
    concept_masks_tensor = torch.cat(concept_masks)
    report = {
        **expert_load_statistics(per_sample.mean(dim=0)),
        "task_expert_mutual_information": group_expert_mutual_information(
            tasks, per_sample
        ),
        "dataset_expert_mutual_information": group_expert_mutual_information(
            dataset_ids, per_sample
        ),
        "concept_expert_mutual_information": concept_expert_mutual_information(
            concepts, concept_masks_tensor, per_sample
        ),
        "sample_count": int(len(per_sample)),
        "scope": "last greedy generation step per batch",
    }
    return report


@torch.no_grad()
def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("formal AgriMoE Test requires CUDA")
    protocol, protocol_sha = _load_protocol(args)
    output_dir = _resolve(protocol["execution"]["output_root"]) / f"seed_{args.seed}"
    report_path = output_dir / "formal_test_summary.json"
    if report_path.exists():
        raise FileExistsError(f"refusing repeated formal Test: {report_path}")
    checkpoint, cache_path, summary_path, payload = _validate_inputs(args, protocol, protocol_sha)
    checkpoint_sha = protocol["checkpoints"][str(args.seed)]["sha256"]
    records = payload["records"]
    samples = payload["samples"]
    raw_path = output_dir / "predictions.jsonl"
    rows = _read_resume(raw_path, records, protocol_sha, checkpoint_sha)
    start = len(rows)

    runtime = protocol["runtime"]
    for name, expected in runtime["qwen_files"].items():
        _checked(_resolve(runtime["qwen_model"]) / name, expected)
    vocabulary = ConceptVocabulary.load(_resolve(runtime["concept_vocabulary"]))
    device = torch.device(args.device)
    # Reuse the calibration loader's exact trainable-topology check, but never create an optimizer.
    frozen_args = argparse.Namespace(
        qwen_model=_resolve(runtime["qwen_model"]),
        concept_vocabulary=_resolve(runtime["concept_vocabulary"]),
        query_config=_resolve(runtime["query_config"]),
        moe_config=_resolve(runtime["moe_config"]),
        checkpoint=checkpoint,
    )
    model = _load_frozen_model(frozen_args, vocabulary)
    model.eval()
    collator = VisionLanguageCollator(vocabulary)
    batch_size = int(protocol["execution"]["batch_size"])
    loader = DataLoader(
        samples[start:],
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )
    dataset_codes = {
        name: index for index, name in enumerate(sorted({r["dataset"] for r in records}))
    }
    routing_loads: list[torch.Tensor] = []
    routing_tasks: list[torch.Tensor] = []
    routing_datasets: list[torch.Tensor] = []
    routing_concepts: list[torch.Tensor] = []
    routing_masks: list[torch.Tensor] = []
    for batch_index, batch in enumerate(loader):
        batch = batch.to(device)
        predictions = model.generate(
            batch, max_new_tokens=int(protocol["execution"]["max_new_tokens"])
        )
        diagnostics = (
            model.moe_controller.diagnostics()
            if model.moe_controller is not None
            else {"layers": []}
        )
        if diagnostics["layers"]:
            per_layer = torch.tensor([layer["per_sample_load"] for layer in diagnostics["layers"]])
            routing_loads.append(per_layer.mean(dim=0))
            routing_tasks.append(batch.stage2.task_ids.cpu())
            routing_datasets.append(
                torch.tensor(
                    [
                        dataset_codes[
                            records[start + batch_index * batch_size + i]["dataset"]
                        ]
                        for i in range(len(predictions))
                    ]
                )
            )
            routing_concepts.append(batch.stage2.concept_targets.cpu())
            routing_masks.append(batch.stage2.concept_mask.cpu())
        for offset, prediction in enumerate(predictions):
            source = records[start + batch_index * batch_size + offset]
            row = {
                "sample_id": source["sample_id"],
                "question_id": source["question_id"],
                "dataset": source["dataset"],
                "split": source["split"],
                "task_category": source["task_category"],
                "task": source["task"],
                "question": source["question"],
                "reference": samples[start + batch_index * batch_size + offset].answer,
                "prediction": str(prediction).strip(),
                "answer_mode": source["answer_mode"],
                "options": source["options"],
                "valid_letters": source["valid_letters"],
                "image_labels": source["image_labels"],
                "protocol_sha256": protocol_sha,
                "checkpoint_sha256": checkpoint_sha,
            }
            _append_jsonl(raw_path, row)
            rows.append(row)
        if (batch_index + 1) % 100 == 0 or len(rows) == len(records):
            print(f"evaluated={len(rows)}/{len(records)}", flush=True)

    if len(rows) != len(records):
        raise RuntimeError(f"formal Test ended with {len(rows)} rows, expected {len(records)}")
    scored = score_prediction_rows(rows)
    metrics = _compact(scored)
    metrics["by_dataset"] = _group_metrics(rows, "dataset")
    metrics["by_answer_mode"] = _group_metrics(rows, "answer_mode")
    metrics["by_task_category"] = _group_metrics(rows, "task_category")
    metrics["by_registered_task"] = _group_metrics(rows, "task")
    report = {
        "format_version": 1,
        "scope": "AgriMoE Track B frozen Retained Test inference-only evaluation",
        "status": "AGRIMOE_TRACK_B_FORMAL_RETAINED_COMPLETED",
        "seed": args.seed,
        "sample_count": len(rows),
        "protocol_sha256": protocol_sha,
        "checkpoint_sha256": checkpoint_sha,
        "cache_sha256": sha256_file(cache_path),
        "train_summary": str(summary_path.resolve()),
        "cache_path": str(cache_path.resolve()),
        "metrics": metrics,
        "routing": _routing_summary(
            routing_loads, routing_tasks, routing_datasets, routing_concepts, routing_masks
        ),
        "predictions_jsonl": str(raw_path.resolve()),
        "policy_audit": {
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "loss_forward": False,
            "formal_test_forwards": len(rows),
            "generation": "greedy",
            "max_new_tokens": int(protocol["execution"]["max_new_tokens"]),
            "source_and_image_sha256_verified_during_cache_build": True,
            "retained_test_used_for_training_or_selection": False,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "metrics"},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
