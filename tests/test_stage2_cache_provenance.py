from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest

from scripts.train_stage2_vlm_acceptance import (
    build_cache_provenance,
    validate_cache_provenance,
)


def write_file(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def build_args(tmp_path: Path) -> Namespace:
    cddm_root = tmp_path / "CDDM"
    plant_root = tmp_path / "PlantExpertVQA"
    qwen_root = tmp_path / "Qwen"
    stage1 = write_file(tmp_path / "stage1.pt", b"stage1-final")
    return Namespace(
        cddm_root=cddm_root,
        plant_root=plant_root,
        stage1_checkpoint=stage1,
        expected_stage1_sha256=None,
        dofa_checkpoint=write_file(tmp_path / "dofa.pt", b"dofa"),
        qwen_model=qwen_root,
        train_per_dataset=48,
        val_per_dataset=24,
        **{
            "unused": None,
        },
    )


def populate_inputs(args: Namespace) -> None:
    write_file(
        args.cddm_root
        / "Crop_Disease_train_llava"
        / "Crop_Disease_train_llava.json",
        b"[]",
    )
    write_file(args.plant_root / "data" / "train.parquet", b"plant-train")
    write_file(args.plant_root / "data" / "val.parquet", b"plant-val")
    write_file(args.qwen_model / "config.json", b"{}")
    write_file(args.qwen_model / "tokenizer_config.json", b"{}")
    write_file(args.qwen_model / "tokenizer.json", b"{}")
    write_file(args.qwen_model / "model-00001-of-00001.safetensors", b"qwen")


def test_cache_provenance_rejects_a_different_stage1_checkpoint(tmp_path: Path) -> None:
    args = build_args(tmp_path)
    populate_inputs(args)
    cached = build_cache_provenance(args)
    args.stage1_checkpoint.write_bytes(b"different-stage1")
    expected = build_cache_provenance(args)

    with pytest.raises(ValueError, match="provenance does not match"):
        validate_cache_provenance(cached, expected)


def test_cache_provenance_requires_metadata(tmp_path: Path) -> None:
    args = build_args(tmp_path)
    populate_inputs(args)
    expected = build_cache_provenance(args)

    with pytest.raises(ValueError, match="no provenance metadata"):
        validate_cache_provenance(None, expected)


def test_expected_stage1_sha256_is_enforced(tmp_path: Path) -> None:
    args = build_args(tmp_path)
    populate_inputs(args)
    args.expected_stage1_sha256 = "0" * 64

    with pytest.raises(ValueError, match="checkpoint SHA-256 mismatch"):
        build_cache_provenance(args)
