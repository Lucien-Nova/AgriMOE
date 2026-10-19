#!/usr/bin/env python3
"""Migrate the W35 Query-Former to Qwen2.5-VL-7B's 3,584 text width."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.models.query_former import DynamicQueryConfig, Stage2QueryModel
from agrimoe.models.query_former.migration import (
    TEXT_WIDTH_REINITIALIZED_KEYS,
    migrate_w35_query_model,
)

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DEFAULT_SOURCE = (
    ROOT
    / "outputs/uft_r2s_w35_answer_mode_development_v3/"
    "checkpoint_primary_train_only.pt"
)
DEFAULT_QUERY_CONFIG = ROOT / "configs/stage2/full_fused_text_query.json"
DEFAULT_QWEN_CONFIG = WORKSPACE / "models/Qwen2.5-VL-7B-Instruct/config.json"
DEFAULT_OUTPUT = ROOT / "outputs/qwen25_vl7b_query_migration_20260920_v1"
W35_SHA256 = "02d0297401f3a3a5158adcfd6ec81d89010b95aa60b2a6a0182d8e1469974b01"
QUERY_CONFIG_SHA256 = (
    "7c856910b47730a6e8b4f265c66638bd309aadd3473ac2c6a73fc80c933dfe3d"
)
QWEN_CONFIG_SHA256 = (
    "77d9ec7321cc572e3579e2c84799c9cadaded63c49ce93b101733349fc330c43"
)
SEED = 20260920


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--query-config", type=Path, default=DEFAULT_QUERY_CONFIG)
    parser.add_argument("--qwen-config", type=Path, default=DEFAULT_QWEN_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked(path: Path, expected_sha256: str, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} is missing: {resolved}")
    observed = sha256_file(resolved)
    if observed != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected={expected_sha256} observed={observed}"
        )
    return resolved


def build_query_model(query_config_path: Path, qwen_config_path: Path) -> Stage2QueryModel:
    query_payload = json.loads(query_config_path.read_text())
    qwen_payload = json.loads(qwen_config_path.read_text())
    text_config = qwen_payload.get("text_config")
    text_width = int(
        text_config["hidden_size"]
        if isinstance(text_config, dict)
        else qwen_payload["hidden_size"]
    )
    if text_width != 3584:
        raise ValueError(f"expected Qwen2.5-VL-7B text width 3584, observed {text_width}")
    query_config = DynamicQueryConfig(
        **{
            key: value
            for key, value in query_payload.items()
            if key != "query_mode"
        }
    )
    model = Stage2QueryModel(
        visual_dim=256,
        hidden_dim=128,
        output_dim=256,
        num_tasks=13,
        concept_vocabulary_size=144,
        text_embedding_dim=text_width,
        query_config=query_config,
        num_layers=2,
        num_heads=4,
    )
    model.enable_r2s_repair(question_queries=4, visual_anchor=True)
    return model


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def atomic_json_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    source = checked(args.source, W35_SHA256, "W35 checkpoint")
    query_config = checked(
        args.query_config, QUERY_CONFIG_SHA256, "dynamic-query config"
    )
    qwen_config = checked(args.qwen_config, QWEN_CONFIG_SHA256, "Qwen config")
    output_dir = args.output_dir.expanduser().resolve()
    checkpoint_path = output_dir / "query_model_migrated.pt"
    report_path = output_dir / "migration_report.json"
    if checkpoint_path.exists() or report_path.exists():
        raise FileExistsError(f"refusing to overwrite migration artifacts: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    model = build_query_model(query_config, qwen_config)
    report = migrate_w35_query_model(
        model,
        source,
        expected_sha256=W35_SHA256,
    )
    mismatch_keys = {
        row["key"] for row in report["skipped_shape_mismatch"]
    }
    if mismatch_keys != TEXT_WIDTH_REINITIALIZED_KEYS:
        raise RuntimeError(
            "real W35 migration did not produce the registered five text-width resets"
        )
    if report["missing_in_source"] or report["unexpected_in_source"]:
        raise RuntimeError("real W35 and target Query-Former structures differ")

    payload = {
        "format_version": 1,
        "scope": "AgriMoE Qwen2.5-VL-7B Query-Former migration; no data forwards",
        "source_checkpoint_sha256": W35_SHA256,
        "query_config_sha256": QUERY_CONFIG_SHA256,
        "qwen_config_sha256": QWEN_CONFIG_SHA256,
        "seed": SEED,
        "architecture": {
            "visual_dim": 256,
            "hidden_dim": 128,
            "output_dim": 256,
            "text_embedding_dim": 3584,
            "num_tasks": 13,
            "concept_vocabulary_size": 144,
            "query_former_layers": 2,
            "query_former_heads": 4,
            "r2s_question_queries": 4,
            "concept_conditioning": False,
        },
        "model_state": {
            name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
        },
        "data_forwards": {"train": 0, "development": 0, "test": 0},
        "parameter_updates": 0,
    }
    atomic_torch_save(payload, checkpoint_path)
    report.update(
        {
            "status": "QWEN25_VL7B_QUERY_FORMER_MIGRATION_COMPLETED",
            "format_version": 1,
            "seed": SEED,
            "query_config_path": str(query_config),
            "query_config_sha256": QUERY_CONFIG_SHA256,
            "qwen_config_path": str(qwen_config),
            "qwen_config_sha256": QWEN_CONFIG_SHA256,
            "migrated_checkpoint_path": str(checkpoint_path),
            "migrated_checkpoint_sha256": sha256_file(checkpoint_path),
            "data_forwards": {"train": 0, "development": 0, "test": 0},
            "parameter_updates": 0,
        }
    )
    atomic_json_save(report, report_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
