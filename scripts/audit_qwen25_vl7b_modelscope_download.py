#!/usr/bin/env python3
"""Audit the complete local Qwen2.5-VL-7B-Instruct ModelScope snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


EXPECTED_ARCHITECTURE = "Qwen2_5_VLForConditionalGeneration"
EXPECTED_MODEL_TYPE = "qwen2_5_vl"
EXPECTED_SHARD_COUNT = 5
REQUIRED_METADATA = {
    "chat_template.json",
    "config.json",
    "configuration.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def observed_modelscope_revisions(model_dir: Path) -> dict[str, int]:
    metadata = model_dir / ".msc"
    if not metadata.is_file():
        return {}
    revisions = re.findall(rb"[0-9a-f]{40}", metadata.read_bytes())
    return dict(sorted(Counter(value.decode() for value in revisions).items()))


def audit_inventory(model_dir: Path) -> dict[str, Any]:
    model_dir = model_dir.resolve()
    missing = sorted(name for name in REQUIRED_METADATA if not (model_dir / name).is_file())
    if missing:
        raise FileNotFoundError(f"Qwen2.5-VL metadata files are missing: {missing}")
    temporary = model_dir / "._____temp"
    if temporary.exists() and any(temporary.iterdir()):
        raise RuntimeError("ModelScope temporary directory is not empty")

    config = json.loads((model_dir / "config.json").read_text())
    if config.get("architectures") != [EXPECTED_ARCHITECTURE]:
        raise ValueError("Qwen2.5-VL architecture identity differs")
    if config.get("model_type") != EXPECTED_MODEL_TYPE:
        raise ValueError("Qwen2.5-VL model_type differs")
    if int(config.get("hidden_size", -1)) != 3584:
        raise ValueError("Qwen2.5-VL text hidden size differs from 3584")
    if int(config.get("num_hidden_layers", -1)) != 28:
        raise ValueError("Qwen2.5-VL decoder layer count differs from 28")
    vision = config.get("vision_config", {})
    if int(vision.get("hidden_size", -1)) != 1280:
        raise ValueError("Qwen2.5-VL vision hidden size differs from 1280")
    if int(vision.get("out_hidden_size", -1)) != 3584:
        raise ValueError("Qwen2.5-VL vision output size differs from 3584")

    index_path = model_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Qwen2.5-VL weight index has no weight_map")
    shard_names = sorted({str(value) for value in weight_map.values()})
    if len(shard_names) != EXPECTED_SHARD_COUNT:
        raise ValueError(
            f"Qwen2.5-VL expected {EXPECTED_SHARD_COUNT} shards, found {len(shard_names)}"
        )
    expected_names = [
        f"model-{index:05d}-of-{EXPECTED_SHARD_COUNT:05d}.safetensors"
        for index in range(1, EXPECTED_SHARD_COUNT + 1)
    ]
    if shard_names != expected_names:
        raise ValueError("Qwen2.5-VL shard names differ from the expected sequence")

    files: dict[str, dict[str, Any]] = {}
    for name in sorted(REQUIRED_METADATA | set(shard_names)):
        path = model_dir / name
        if not path.is_file() or path.stat().st_size <= 0:
            raise FileNotFoundError(f"Qwen2.5-VL artifact is absent or empty: {name}")
        files[name] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return {
        "model_dir": str(model_dir),
        "architecture": EXPECTED_ARCHITECTURE,
        "model_type": EXPECTED_MODEL_TYPE,
        "text_hidden_size": 3584,
        "decoder_layers": 28,
        "vision_hidden_size": 1280,
        "vision_output_size": 3584,
        "weight_tensor_count": len(weight_map),
        "weight_shards": shard_names,
        "total_audited_size_bytes": sum(row["size_bytes"] for row in files.values()),
        "modelscope_revisions": observed_modelscope_revisions(model_dir),
        "files": files,
    }


def offline_processor_audit(model_dir: Path) -> dict[str, Any]:
    from transformers import AutoConfig, AutoProcessor

    config = AutoConfig.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    processor = AutoProcessor.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=False,
    )
    return {
        "config_class": type(config).__name__,
        "processor_class": type(processor).__name__,
        "offline": True,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = audit_inventory(args.model_dir)
    processor = offline_processor_audit(args.model_dir)
    result = {
        "format_version": 1,
        "status": "QWEN25_VL7B_MODELSCOPE_DOWNLOAD_AUDIT_PASSED",
        "inventory": inventory,
        "offline_load": processor,
    }
    write_json(args.output.resolve(), result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
