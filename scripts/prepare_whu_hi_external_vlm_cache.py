#!/usr/bin/env python3
"""Encode the pre-registered HongHu RGB/HSI pairs with the frozen Stage 1 tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

from agrimoe.data import (
    AgriculturalSemantics,
    EnviRaster,
    UnifiedAgriSample,
    VisionLanguageSample,
)

try:
    from scripts.prepare_sickle_temporal_vlm_cache import (
        build_visual_tokenizer,
        encode_acquisitions,
    )
except ModuleNotFoundError:
    from prepare_sickle_temporal_vlm_cache import build_visual_tokenizer, encode_acquisitions


LOCKED_PROTOCOL = "whu-hi-honghu-independent-hsi-rgb-causal-gate-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-audit", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--audit-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode_question(question: str, model_path: Path, device: torch.device) -> torch.Tensor:
    """Pool the frozen Qwen input embeddings exactly as in the SICKLE cache builder."""

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = Qwen2ForCausalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16
    ).to(device).eval()
    with torch.no_grad():
        encoded = tokenizer([question], padding=True, return_tensors="pt").to(device)
        embeddings = model.get_input_embeddings()(encoded.input_ids)
        mask = encoded.attention_mask.to(embeddings.dtype)[:, :, None]
        pooled = ((embeddings * mask).sum(1) / mask.sum(1).clamp_min(1)).float().cpu()[0]
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pooled


def build_pair(
    record: dict[str, Any],
    manifest: dict[str, Any],
    raster: EnviRaster,
    visual_tokenizer: torch.nn.Module,
    question_embedding: torch.Tensor,
    device: torch.device,
) -> tuple[VisionLanguageSample, VisionLanguageSample, dict[str, Any]]:
    """Encode one source window twice while preserving coordinates, question and answer."""

    cube = raster.read_window(
        int(record["row"]),
        int(record["column"]),
        int(record["height"]),
        int(record["width"]),
    )
    # One locked scene scalar preserves relative spectral shape across all 270 bands.
    hsi = (torch.from_numpy(cube).permute(2, 0, 1).float() / manifest["radiance_scale_p995"])
    hsi = hsi.clamp_(0.0, 1.0)
    wavelengths_nm = torch.tensor(raster.header.wavelengths, dtype=torch.float32)
    rgb_indices = list(manifest["pseudo_rgb"]["band_indices_zero_based"])
    pair_id = record["pair_id"]
    common = {
        "sensor_id": "Headwall-Nano-Hyperspec",
        "scale_id": "WHU-Hi-HongHu-24px",
        "pair_id": pair_id,
        "target": int(record["class_id"]),
        "metadata": {
            "source": "WHU-Hi-HongHu",
            "row": int(record["row"]),
            "column": int(record["column"]),
            "class_id": int(record["class_id"]),
            "purity": float(record["purity"]),
        },
    }
    hsi_source = UnifiedAgriSample(
        sample_id=f"{record['sample_id']}:hsi",
        hsi=hsi,
        wavelengths={"hsi": wavelengths_nm / 1000.0},
        **common,
    )
    rgb_source = UnifiedAgriSample(
        sample_id=f"{record['sample_id']}:rgb",
        rgb=hsi[rgb_indices],
        **common,
    )
    rgb_stage2 = encode_acquisitions([rgb_source], visual_tokenizer, device)[0]
    hsi_stage2 = encode_acquisitions([hsi_source], visual_tokenizer, device)[0]
    semantics = AgriculturalSemantics(task_id=int(manifest["task_id"]))
    rgb_stage2 = replace(rgb_stage2, semantics=semantics, text_embedding=question_embedding)
    hsi_stage2 = replace(hsi_stage2, semantics=semantics, text_embedding=question_embedding)
    question = str(manifest["question"])
    # External fine-grained manifests use class_name; transfer manifests use yes/no answer.
    answer = str(record.get("answer", record.get("class_name")))
    audit = {
        "sample_id": record["sample_id"],
        "pair_id": pair_id,
        "class_id": int(record["class_id"]),
        "answer": answer,
        "rgb_tokens": len(rgb_stage2.visual_tokens),
        "hsi_tokens": len(hsi_stage2.visual_tokens),
        "hsi_band_tokens": int((hsi_stage2.token_type_ids == 1).sum()),
        "hsi_wavelength_tokens": int(torch.isfinite(hsi_stage2.token_wavelengths).sum()),
    }
    return (
        VisionLanguageSample(rgb_stage2, question, answer),
        VisionLanguageSample(hsi_stage2, question, answer),
        audit,
    )


def audit_payload(payload: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    rgb_samples = payload["rgb"]
    hsi_samples = payload["hsi"]
    records = payload["audit"]["records"]
    checks = {
        "strict_manifest_audit_passed": bool(payload["audit"]["manifest_audit_passed"]),
        "paired_lengths_are_48": len(rgb_samples) == len(hsi_samples) == len(records) == 48,
        "pair_ids_questions_answers_match": True,
        "task_ids_are_locked_crop_task": True,
        "semantic_answer_fields_are_absent": True,
        "rgb_has_only_spatial_rgb_tokens": True,
        "hsi_has_270_physical_band_tokens": True,
    }
    for rgb, hsi, record in zip(rgb_samples, hsi_samples, records):
        checks["pair_ids_questions_answers_match"] &= (
            rgb.stage2.pair_id == hsi.stage2.pair_id == record["pair_id"]
            and rgb.question == hsi.question == manifest["question"]
            and rgb.answer == hsi.answer == record["answer"]
            and torch.equal(rgb.stage2.text_embedding, hsi.stage2.text_embedding)
        )
        checks["task_ids_are_locked_crop_task"] &= (
            rgb.stage2.semantics.task_id == hsi.stage2.semantics.task_id == 10
        )
        for semantics in (rgb.stage2.semantics, hsi.stage2.semantics):
            checks["semantic_answer_fields_are_absent"] &= all(
                getattr(semantics, field) is None
                for field in (
                    "crop",
                    "organ",
                    "symptom",
                    "disease",
                    "growth",
                    "spatial",
                    "spectral",
                )
            )
        checks["rgb_has_only_spatial_rgb_tokens"] &= bool(
            (rgb.stage2.modality_ids == 0).all()
            and (rgb.stage2.token_type_ids == 0).all()
            and torch.isnan(rgb.stage2.token_wavelengths).all()
        )
        band_mask = hsi.stage2.token_type_ids == 1
        spatial_mask = hsi.stage2.token_type_ids == 0
        checks["hsi_has_270_physical_band_tokens"] &= bool(
            (hsi.stage2.modality_ids == 2).all()
            and int(band_mask.sum()) == 270
            and int(torch.isfinite(hsi.stage2.token_wavelengths).sum()) == 270
            and torch.isfinite(hsi.stage2.token_wavelengths[band_mask]).all()
            and torch.isnan(hsi.stage2.token_wavelengths[spatial_mask]).all()
            and record["hsi_band_tokens"] == 270
        )
    return {"checks": checks, "passed": all(checks.values())}


def main() -> None:
    args = parse_args()
    if args.cache_path.exists() or args.audit_path.exists():
        raise FileExistsError("HongHu external cache/audit already exists and is immutable")
    manifest = json.loads(args.manifest.read_text())
    manifest_audit = json.loads(args.manifest_audit.read_text())
    if manifest.get("protocol") != LOCKED_PROTOCOL or not manifest_audit.get("passed", False):
        raise ValueError("HongHu cache requires the passing locked external-v1 manifest")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    raster = EnviRaster(Path(manifest["source_files"][0]["path"]))
    question_embedding = encode_question(manifest["question"], args.qwen_model, device)
    visual_tokenizer = build_visual_tokenizer(args, device)
    rgb_samples, hsi_samples, records = [], [], []
    for index, record in enumerate(manifest["patches"], start=1):
        rgb, hsi, audit = build_pair(
            record, manifest, raster, visual_tokenizer, question_embedding, device
        )
        rgb_samples.append(rgb)
        hsi_samples.append(hsi)
        records.append(audit)
        print(
            f"encoded HongHu pair {index}/{len(manifest['patches'])}: {record['sample_id']}",
            flush=True,
        )
    payload = {
        "format_version": 1,
        "protocol": LOCKED_PROTOCOL,
        "rgb": rgb_samples,
        "hsi": hsi_samples,
        "audit": {
            "manifest": str(args.manifest),
            "manifest_sha256": file_sha256(args.manifest),
            "manifest_audit_passed": True,
            "records": records,
        },
    }
    audit = audit_payload(payload, manifest)
    payload["audit"].update(audit)
    if not audit["passed"]:
        raise ValueError(f"HongHu external cache audit failed: {audit['checks']}")
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    args.audit_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.cache_path)
    args.audit_path.write_text(json.dumps({**audit, "records": records}, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
