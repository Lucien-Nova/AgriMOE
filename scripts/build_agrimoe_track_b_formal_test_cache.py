#!/usr/bin/env python3
"""Build the frozen Retained Test cache for the AgriMoE Track B model."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    MultimodalCollator,
    RetainedEvaluationDataset,
    Stage2Sample,
    UnifiedAgriSample,
    VisionLanguageSample,
)
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.evaluation.formal_vlm import build_formal_prompt
from agrimoe.models.backbones import DOFABackboneAdapter
from agrimoe.models.encoders import WavelengthAwareBandTokenizer
from agrimoe.models.fusion import DOFAStage1VisualTokenizer

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs/formal_comparisons/stage3/agrimoe_track_b_formal_test_v1.json"
TASKS = (
    "visual_description",
    "plant_identification",
    "health_assessment",
    "disease_identification",
    "visual_symptom_analysis",
    "diagnostic_reasoning",
)
TASK_TO_ID = {name: index for index, name in enumerate(TASKS)}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rebuild", action="store_true")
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
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": observed}


def _verify_manifest_images(
    manifest_path: Path, dataset: RetainedEvaluationDataset, workers: int
) -> int:
    """Verify every retained image concurrently without changing manifest order."""

    if workers <= 0:
        raise ValueError("image hash worker count must be positive")
    manifest = json.loads(manifest_path.read_text())
    expected: dict[Path, str] = {}
    for record in manifest["records"]:
        for image in record["images"]:
            path = Path(image["path"]).resolve()
            digest = str(image["sha256"])
            previous = expected.setdefault(path, digest)
            if previous != digest:
                raise ValueError(f"conflicting retained image hashes: {path}")
    observed: dict[Path, str] = {}
    paths = tuple(expected)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path, digest in zip(paths, pool.map(sha256_file, paths)):
            observed[path] = digest
    mismatches = [
        (path, expected[path], observed[path])
        for path in paths
        if expected[path] != observed[path]
    ]
    if mismatches:
        path, expected_sha, observed_sha = mismatches[0]
        raise ValueError(
            f"retained image SHA mismatch for {path}: {expected_sha} != {observed_sha}"
        )
    sample_paths = {path for sample in dataset.samples for path in sample.image_paths}
    if sample_paths != set(expected):
        raise ValueError("manifest image paths and resolved source image paths differ")
    return len(paths)


def _load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    protocol_path = args.protocol.resolve()
    actual = sha256_file(protocol_path)
    if actual != args.protocol_sha256:
        raise ValueError("formal AgriMoE Test protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != "AGRIMOE_TRACK_B_FORMAL_RETAINED_PREREGISTERED":
        raise PermissionError("protocol does not authorize AgriMoE Retained Test")
    if args.batch_size != int(protocol["execution"]["cache_batch_size"]):
        raise ValueError("cache batch size differs from the frozen protocol")
    return protocol, actual


def _task_name(source: Any) -> str:
    """Map only registered source task/question metadata to the six Train tasks."""

    dataset = str(source.dataset)
    category = str(source.task_category).casefold()
    question = str(source.question).casefold()
    if dataset == "CDDM":
        return "diagnostic_reasoning"
    if dataset == "PlantExpertVQA":
        plant_map = {
            "comprehensive description": "visual_description",
            "plant species identification": "plant_identification",
            "existence & sanity check": "health_assessment",
            "general health assessment": "health_assessment",
            "specific disease identification": "disease_identification",
            "detailed verification": "visual_symptom_analysis",
            "visual attribute grounding": "visual_symptom_analysis",
            "causal reasoning": "diagnostic_reasoning",
            "counterfactual reasoning": "diagnostic_reasoning",
        }
        try:
            return plant_map[category]
        except KeyError as error:
            raise ValueError(
                f"unregistered PlantExpertVQA task category: {source.task_category}"
            ) from error
    if dataset == "EarthVQA":
        earth_map = {
            "comprehensive analysis": "visual_description",
            "basic judging": "health_assessment",
            "reasoning-based judging": "diagnostic_reasoning",
            "object situation analysis": "visual_symptom_analysis",
            "basic counting": "visual_symptom_analysis",
            "reasoning-based counting": "diagnostic_reasoning",
        }
        try:
            return earth_map[category]
        except KeyError as error:
            raise ValueError(
                f"unregistered EarthVQA task category: {source.task_category}"
            ) from error
    if dataset == "AgMMU":
        if "species" in category:
            return "plant_identification"
        if "disease" in category or "insect" in category or "pest" in category:
            return "disease_identification"
        if "symptom" in category:
            return "visual_symptom_analysis"
        if "management" in category:
            return "diagnostic_reasoning"
        raise ValueError(f"unregistered AgMMU task category: {source.task_category}")
    if dataset == "AgroMind":
        if any(
            term in question for term in ("what type of plant", "which crop", "plant species")
        ):
            return "plant_identification"
        if any(
            term in question
            for term in ("disease", "pest", "insect", "healthy", "health status")
        ):
            return "disease_identification"
        if any(
            term in question
            for term in (
                "how many",
                "number of",
                "percentage",
                "coverage",
                "area",
                "diameter",
                "quantity",
                "coordinate",
                "boundary",
                "spatial relationship",
                "upper right",
                "lower left",
            )
        ):
            return "visual_symptom_analysis"
        return "diagnostic_reasoning"
    raise ValueError(f"unsupported retained dataset: {dataset}")


def task_name(source: Any) -> str:
    name = _task_name(source)
    if name not in TASK_TO_ID:
        raise AssertionError(name)
    return name


def cache_sample_id(source: Any) -> str:
    """Make a globally unique QA identity while retaining the source question ID."""

    return f"{source.dataset}::{source.split}::{source.question_id}"


@lru_cache(maxsize=4096)
def _contact_sheet(image_paths: tuple[Path, ...]) -> torch.Tensor:
    if not image_paths:
        raise ValueError("formal retained sample has no image")
    columns = math.ceil(math.sqrt(len(image_paths)))
    rows = math.ceil(len(image_paths) / columns)
    tile_width = 224 // columns
    tile_height = 224 // rows
    canvas = Image.new("RGB", (224, 224), color=(0, 0, 0))
    resampling = getattr(Image, "Resampling", Image)
    for index, path in enumerate(image_paths):
        if path.suffix.casefold() not in IMAGE_SUFFIXES:
            raise ValueError(f"unsupported retained image suffix: {path}")
        with Image.open(path) as image:
            tile = image.convert("RGB").resize(
                (tile_width, tile_height), resampling.BILINEAR
            )
        canvas.paste(tile, ((index % columns) * tile_width, (index // columns) * tile_height))
    return (
        torch.from_numpy(__import__("numpy").asarray(canvas))
        .permute(2, 0, 1)
        .float()
        .div_(255.0)
    )


def _build_visual_tokenizer(
    protocol: dict[str, Any], device: torch.device
) -> DOFAStage1VisualTokenizer:
    runtime = protocol["runtime"]
    visual_encoder = DOFABackboneAdapter(
        str(_resolve(runtime["dofa_checkpoint"])),
        source_root=str(_resolve(runtime["dofa_source_root"])),
        image_size=224,
        frozen=True,
    )
    tokenizer = DOFAStage1VisualTokenizer(
        visual_encoder,
        WavelengthAwareBandTokenizer(256),
        torch.nn.Sequential(torch.nn.LayerNorm(768), torch.nn.Linear(768, 256)),
        feature_dim=256,
        freeze=True,
    )
    tokenizer.load_stage1_checkpoint(_resolve(runtime["stage1_checkpoint"]))
    return tokenizer.to(device).eval()


def _encode_samples(
    sources: list[Any],
    vocabulary: ConceptVocabulary,
    visual_tokenizer: DOFAStage1VisualTokenizer,
    device: torch.device,
    batch_size: int,
) -> list[VisionLanguageSample]:
    collator = MultimodalCollator(variable_bands="pad")
    encoded: list[VisionLanguageSample] = []
    with torch.inference_mode():
        for start in range(0, len(sources), batch_size):
            chunk = sources[start : start + batch_size]
            images = [
                UnifiedAgriSample(
                    sample_id=cache_sample_id(source),
                    rgb=_contact_sheet(source.image_paths),
                    sensor_id=f"{source.dataset}-RGB-contact-sheet",
                    scale_id=source.split,
                    pair_id=cache_sample_id(source),
                )
                for source in chunk
            ]
            visual = visual_tokenizer(collator(images).to(device))
            for offset, source in enumerate(chunk):
                name = task_name(source)
                layout = None
                if len(source.image_paths) > 1:
                    if len(source.image_labels) != len(source.image_paths):
                        raise ValueError(
                            f"retained image labels are missing: {source.sample_id}"
                        )
                    layout = (
                        "Images are provided in this order: "
                        + ", ".join(source.image_labels)
                        + "."
                    )
                prompt = build_formal_prompt(
                    source.question,
                    answer_mode=source.answer_mode,
                    options=source.options,
                    valid_letters=source.valid_letters,
                    image_layout=layout,
                )
                valid = visual.mask[offset]
                stage2 = Stage2Sample(
                    sample_id=cache_sample_id(source),
                    visual_tokens=visual.tokens[offset][valid].float().cpu(),
                    modality_ids=visual.modality_ids[offset][valid].cpu(),
                    semantics=AgriculturalSemantics(
                        task_id=TASK_TO_ID[name],
                        task_description=name.replace("_", " "),
                    ),
                    pair_id=cache_sample_id(source),
                    token_type_ids=visual.token_type_ids[offset][valid].cpu(),
                    token_wavelengths=visual.wavelengths[offset][valid].float().cpu(),
                )
                encoded.append(
                    VisionLanguageSample(
                        stage2=stage2,
                        question=prompt.user,
                        answer=source.answer,
                        answer_mode=source.answer_mode,
                        options=source.options,
                        valid_letters=source.valid_letters,
                    )
                )
            if (start // batch_size) % 100 == 0:
                print(
                    f"encoded_visual={min(start + len(chunk), len(sources))}/{len(sources)}",
                    flush=True,
                )
    return encoded


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("formal Test cache construction requires CUDA")
    protocol, protocol_sha = _load_protocol(args)
    cache_path = _resolve(protocol["cache"]["path"])
    audit_path = _resolve(protocol["cache"]["audit_path"])
    if cache_path.exists() and not args.rebuild:
        raise FileExistsError(f"refusing to overwrite Test cache: {cache_path}")
    if audit_path.exists() and not args.rebuild:
        raise FileExistsError(f"refusing to overwrite Test cache audit: {audit_path}")

    runtime = protocol["runtime"]
    _checked(_resolve(runtime["stage1_checkpoint"]), runtime["stage1_checkpoint_sha256"])
    _checked(_resolve(runtime["dofa_checkpoint"]), runtime["dofa_checkpoint_sha256"])
    _checked(_resolve(runtime["concept_vocabulary"]), runtime["concept_vocabulary_sha256"])
    _checked(_resolve(runtime["query_config"]), runtime["query_config_sha256"])
    _checked(_resolve(runtime["moe_config"]), runtime["moe_config_sha256"])
    qwen_root = _resolve(runtime["qwen_model"])
    for name, expected in runtime["qwen_files"].items():
        _checked(qwen_root / name, expected)
    vocabulary = ConceptVocabulary.load(_resolve(runtime["concept_vocabulary"]))

    sources: list[Any] = []
    manifest_audit = []
    for spec in protocol["manifests"]:
        manifest_path = _resolve(spec["path"])
        dataset = RetainedEvaluationDataset(
            manifest_path,
            expected_manifest_sha256=spec["sha256"],
            verify_image_hashes=False,
        )
        if len(dataset) != int(spec["records"]):
            raise ValueError(f"retained count drifted for {spec['name']}: {len(dataset)}")
        image_count = _verify_manifest_images(
            manifest_path,
            dataset,
            int(protocol["execution"]["image_hash_workers"]),
        )
        sources.extend(dataset.samples)
        manifest_audit.append(
            {
                "name": spec["name"],
                "path": str(manifest_path.resolve()),
                "sha256": sha256_file(manifest_path),
                "records": len(dataset),
                "unique_images": image_count,
            }
        )
        print(f"validated_manifest={spec['name']} records={len(dataset)}", flush=True)
    if len(sources) != int(protocol["data"]["total_records"]):
        raise ValueError(f"formal Test total drifted: {len(sources)}")

    device = torch.device(args.device)
    visual_tokenizer = _build_visual_tokenizer(protocol, device)
    samples = _encode_samples(sources, vocabulary, visual_tokenizer, device, args.batch_size)
    del visual_tokenizer
    torch.cuda.empty_cache()

    records = [
        {
            "sample_id": cache_sample_id(source),
            "source_sample_id": source.sample_id,
            "question_id": source.question_id,
            "dataset": source.dataset,
            "split": source.split,
            "task_category": source.task_category,
            "question": source.question,
            "answer_mode": source.answer_mode,
            "options": list(source.options),
            "valid_letters": list(source.valid_letters),
            "image_labels": list(source.image_labels),
            "task": task_name(source),
        }
        for source in sources
    ]
    if len(samples) != len(records):
        raise RuntimeError("formal Test cache lost sample identities")
    provenance = {
        "format_version": 1,
        "scope": "AgriMoE Track B frozen Retained Test visual cache",
        "protocol": {"path": str(args.protocol.resolve()), "sha256": protocol_sha},
        "runtime": {
            "stage1_checkpoint": _checked(
                _resolve(runtime["stage1_checkpoint"]),
                runtime["stage1_checkpoint_sha256"],
            ),
            "dofa_checkpoint": _checked(
                _resolve(runtime["dofa_checkpoint"]),
                runtime["dofa_checkpoint_sha256"],
            ),
            "concept_vocabulary": _checked(
                _resolve(runtime["concept_vocabulary"]),
                runtime["concept_vocabulary_sha256"],
            ),
            "query_config": _checked(
                _resolve(runtime["query_config"]), runtime["query_config_sha256"]
            ),
            "moe_config": _checked(
                _resolve(runtime["moe_config"]), runtime["moe_config_sha256"]
            ),
            "qwen_model": str(_resolve(runtime["qwen_model"]).resolve()),
            "qwen_files": {
                name: _checked(qwen_root / name, expected)
                for name, expected in runtime["qwen_files"].items()
            },
        },
        "manifests": manifest_audit,
        "selection": {
            "records": len(samples),
            "sealed_test_used": True,
            "source_and_image_sha256_verified": True,
            "text_embedding": "omitted because frozen query config sets use_text=false",
            "image_representation": (
                "deterministic 224x224 RGB contact sheet in manifest image order"
            ),
            "task_assignment": (
                "fixed six-task mapping in build_agrimoe_track_b_formal_test_cache.py"
            ),
        },
    }
    payload = {
        "format_version": 1,
        "provenance": provenance,
        "records": records,
        "samples": samples,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    torch.save(payload, temporary)
    temporary.replace(cache_path)
    audit = {
        "status": "PASS",
        "cache_path": str(cache_path.resolve()),
        "cache_sha256": sha256_file(cache_path),
        "cache_size_bytes": cache_path.stat().st_size,
        "provenance": provenance,
        "record_count": len(records),
        "sealed_test_used": True,
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
