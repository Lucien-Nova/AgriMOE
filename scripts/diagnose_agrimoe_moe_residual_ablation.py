#!/usr/bin/env python3
"""Paired Development-subset ablation of AgriMoE specialist residuals.

This diagnostic keeps the frozen full-scale checkpoint, prompts, images, and
decoder unchanged.  The dense-only condition zeros every routed specialist
weight while retaining the original dense Qwen FFN and routing diagnostics.
It never reads a retained or Test partition and performs no parameter update.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import evaluate_agrimoe_fullscale_development_v1 as fullscale_eval
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import evaluate_uft_r2s_w29_development_raw as raw
from scripts import train_agrimoe_fullscale_v1 as fullscale_train
from scripts import train_uft_r2s_w29_unified_batch1 as w29


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/formal_comparisons/stage3/agrimoe_fullscale_training_gpu5_v1.json"
DEFAULT_OUTPUT = ROOT / "outputs/agrimoe_moe_residual_ablation_20260920_v1/result.json"
DEFAULT_CHECKPOINT = (
    ROOT
    / "outputs/agrimoe_fullscale_training_20260915_v1/checkpoint_agrimoe_fullscale_train_only.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples-per-stratum", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260920)
    return parser.parse_args()


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (ROOT / candidate).resolve()


def _stable_rank(seed: int, sample_id: str) -> str:
    return hashlib.sha256(f"{seed}\t{sample_id}".encode()).hexdigest()


def select_stratified_indices(
    samples: list[Any],
    metadata: list[dict[str, Any]],
    contracts: list[Any],
    *,
    samples_per_stratum: int,
    seed: int,
) -> tuple[list[int], dict[str, int]]:
    """Select a deterministic cap per dataset/task/answer-mode stratum."""

    if samples_per_stratum <= 0:
        raise ValueError("samples_per_stratum must be positive")
    if not (len(samples) == len(metadata) == len(contracts)):
        raise ValueError("Development samples, metadata, and contracts are misaligned")

    grouped: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, (sample, item, contract) in enumerate(
        zip(samples, metadata, contracts)
    ):
        key = (
            str(item["dataset"]),
            str(contract.task_category),
            str(contract.answer_mode),
        )
        grouped[key].append(index)

    selected: list[int] = []
    counts: dict[str, int] = {}
    for key, positions in sorted(grouped.items()):
        ranked = sorted(
            positions,
            key=lambda position: _stable_rank(
                seed, str(samples[position].stage2.sample_id)
            ),
        )
        chosen = ranked[:samples_per_stratum]
        selected.extend(chosen)
        counts["::".join(key)] = len(chosen)
    return sorted(selected), counts


def _training_lineage(
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    w35_protocol_path = fullscale_train.resolve_path(
        config["parents"]["w35_training_protocol"]["path"]
    )
    w35_protocol = json.loads(w35_protocol_path.read_text())
    parent_path = fullscale_train.checked(
        w35_protocol["extends_protocol"], "W35 parent W29 protocol"
    )
    training_protocol = w29.read_protocol(parent_path)
    w29.validate_protocol_shape(training_protocol)
    training_audit = raw.verify_training_lineage(training_protocol)
    return training_protocol, training_audit


def _load_model(
    config: dict[str, Any],
    config_sha256: str,
    checkpoint: Path,
    training_protocol: dict[str, Any],
    training_audit: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    fullscale_eval._FULLSCALE_CONFIG = config
    fullscale_eval._FULLSCALE_CONFIG_SHA256 = config_sha256
    checkpoint_audit = {
        "path": str(checkpoint.resolve()),
        "sha256": sha256_file(checkpoint),
    }
    return fullscale_eval.build_frozen_fullscale(
        training_protocol,
        training_audit,
        checkpoint_audit,
        config_sha256,
        device,
    )


def _set_dense_only(model: torch.nn.Module, enabled: bool) -> None:
    controller = model.moe_controller
    if controller is None or not controller.layers:
        raise RuntimeError("AgriMoE checkpoint has no installed specialist layers")
    for layer in controller.layers:
        specialists = set(range(int(layer.config.num_specialists))) if enabled else set()
        layer.router.zero_specialist_routes(specialists)


def _mean_losses(rows: list[dict[str, Any]]) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["answer_mode"])].append(float(row["matched_language_loss"]))
    result = {"all": float(np.mean([value for values in grouped.values() for value in values]))}
    result.update({mode: float(np.mean(values)) for mode, values in sorted(grouped.items())})
    return result


def _compact_primary(metrics: dict[str, Any]) -> dict[str, Any]:
    primary = metrics["primary"]
    return {
        "macro_dataset_task": float(primary["macro_dataset_task"]),
        "macro_answer_mode": float(primary["macro_answer_mode"]),
        "micro": float(primary["micro"]),
        "answer_mode": primary["answer_mode"],
        "dataset": primary["dataset"],
        "dataset_task": primary["dataset_task"],
    }


def _prediction_changes(
    semantic_rows: list[dict[str, Any]], dense_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    if [row["sample_id"] for row in semantic_rows] != [
        row["sample_id"] for row in dense_rows
    ]:
        raise ValueError("paired ablation sample identities differ")
    changed = [
        left["sample_id"]
        for left, right in zip(semantic_rows, dense_rows)
        if str(left["prediction"]).strip() != str(right["prediction"]).strip()
    ]
    return {
        "changed_count": len(changed),
        "sample_count": len(semantic_rows),
        "changed_fraction": len(changed) / max(len(semantic_rows), 1),
        "first_changed_sample_ids": changed[:20],
    }


def _write_report(path: Path, result: dict[str, Any]) -> None:
    semantic = result["conditions"]["semantic_moe"]
    dense = result["conditions"]["dense_only"]
    comparison = result["paired_dense_minus_semantic"]
    rows = [
        "# AgriMoE专家残差因果消融（Development子集）",
        "",
        "> 同一冻结checkpoint、同一图像、同一提示和同一解码器；Dense-only仅将所有专家残差权重置零。",
        "",
        "## 核心结果",
        "",
        "| 条件 | 样本数 | macro dataset-task | macro answer-mode | micro | 平均语言损失 |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| Semantic-MoE | {result['sample_count']} | "
            f"{semantic['primary']['macro_dataset_task']:.6f} | "
            f"{semantic['primary']['macro_answer_mode']:.6f} | "
            f"{semantic['primary']['micro']:.6f} | {semantic['mean_language_loss']['all']:.6f} |"
        ),
        (
            f"| Dense-only | {result['sample_count']} | "
            f"{dense['primary']['macro_dataset_task']:.6f} | "
            f"{dense['primary']['macro_answer_mode']:.6f} | "
            f"{dense['primary']['micro']:.6f} | {dense['mean_language_loss']['all']:.6f} |"
        ),
        "",
        "## 配对差异（Dense-only - Semantic-MoE）",
        "",
        f"- macro dataset-task：`{comparison['macro_dataset_task_difference']:+.6f}`",
        f"- 输出变化率：`{result['prediction_changes']['changed_fraction']:.2%}`",
        f"- 子集选择：每个数据集×任务×答案模式最多 `{result['samples_per_stratum']}` 条。",
        "- 该结果属于Development诊断，不能作为正式Test结论。",
        "",
        "## 路由统计",
        "",
        "```json",
        json.dumps(semantic["routing"], indent=2, ensure_ascii=False),
        "```",
    ]
    path.write_text("\n".join(rows) + "\n")


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    checkpoint_path = args.checkpoint.resolve()
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite diagnostic result: {output_path}")
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("MoE residual ablation requires CUDA")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    config = json.loads(config_path.read_text())
    config_sha256 = sha256_file(config_path)
    fullscale_train.validate_training_shape(config)
    training_protocol, training_audit = _training_lineage(config)
    spectral_audit = common.verify_spectral_sources(
        Path(training_audit["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, loader_audit = common.load_development_data(
        training_protocol, spectral_audit
    )
    contracts, source_audit = common.resolve_contracts(
        samples,
        metadata,
        Path(training_audit["training_inputs"]["resolved_records_index"]["path"]),
    )
    selected, stratum_counts = select_stratified_indices(
        samples,
        metadata,
        contracts,
        samples_per_stratum=args.samples_per_stratum,
        seed=args.seed,
    )
    samples = [samples[index] for index in selected]
    metadata = [metadata[index] for index in selected]
    contracts = [contracts[index] for index in selected]

    vocabulary = ConceptVocabulary.load(
        Path(training_audit["training_inputs"]["concept_vocabulary"]["path"])
    )
    model, model_audit = _load_model(
        config,
        config_sha256,
        checkpoint_path,
        training_protocol,
        training_audit,
        device,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    conditions: dict[str, Any] = {}
    condition_rows: dict[str, list[dict[str, Any]]] = {}
    for label, dense_only in (("semantic_moe", False), ("dense_only", True)):
        _set_dense_only(model, dense_only)
        progress_path = output_path.parent / f"{label}.progress.pt"
        identity = tri.answer_evaluation_identity(
            protocol_sha256=config_sha256,
            label=f"agrimoe_fullscale_{label}_development_subset",
            model_sha256=sha256_file(checkpoint_path),
            samples=samples,
            metadata=metadata,
            contracts=contracts,
            batch_size=args.batch_size,
        )
        rows, routing, progress_audit = tri.resumable_evaluate(
            model,
            samples,
            metadata,
            contracts,
            vocabulary,
            device,
            args.batch_size,
            progress_path=progress_path,
            identity=identity,
            checkpoint_interval_batches=10,
            seed=args.seed,
        )
        metrics = common.grouped_metrics(rows)
        condition_rows[label] = rows
        conditions[label] = {
            "primary": _compact_primary(metrics),
            "mean_language_loss": _mean_losses(rows),
            "routing": routing,
            "progress": progress_audit,
            "predictions": rows,
        }

    semantic_metrics = common.grouped_metrics(condition_rows["semantic_moe"])
    dense_metrics = common.grouped_metrics(condition_rows["dense_only"])
    paired = common.paired_primary_comparison(
        dense_metrics,
        semantic_metrics,
        repeats=2000,
        seed=args.seed + 1,
    )
    result = {
        "format_version": 1,
        "scope": "AgriMoE specialist-residual causal diagnostic on Development only",
        "status": "AGRIMOE_MOE_RESIDUAL_ABLATION_COMPLETED",
        "sample_count": len(samples),
        "samples_per_stratum": args.samples_per_stratum,
        "stratum_counts": stratum_counts,
        "artifacts": {
            "config": {"path": str(config_path), "sha256": config_sha256},
            "checkpoint": {
                "path": str(checkpoint_path),
                "sha256": sha256_file(checkpoint_path),
            },
        },
        "model_audit": model_audit,
        "development_loader_audit": loader_audit,
        "source_partition": source_audit.get("partition", "development"),
        "conditions": conditions,
        "paired_dense_minus_semantic": paired,
        "prediction_changes": _prediction_changes(
            condition_rows["semantic_moe"], condition_rows["dense_only"]
        ),
        "policy_audit": {
            "partition": "development",
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(output_path, result)
    _write_report(output_path.with_name("report.md"), result)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps({
        "status": result["status"],
        "sample_count": result["sample_count"],
        "semantic": conditions["semantic_moe"]["primary"],
        "dense": conditions["dense_only"]["primary"],
        "paired": paired,
        "prediction_changes": result["prediction_changes"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
