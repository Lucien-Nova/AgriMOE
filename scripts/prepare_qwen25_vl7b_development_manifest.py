#!/usr/bin/env python3
"""Materialize the frozen 4,867-sample Qwen2.5-VL AgriMoE Development set.

The legacy Stage-4 spectral caches contain Stage-2 tokens and 2,048-dimensional
question embeddings.  They are used here only to recover immutable identities,
questions, references, and reviewed semantics.  Every visual input is rebuilt
from the original RGB/MSI/HSI source and is saved before any new-model forward.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pyarrow.dataset as arrow_dataset
import torch
from PIL import Image

from agrimoe.data import (
    AgriculturalSemantics,
    BigEarthNetMSIPatchDataset,
    EnviRaster,
    SickleTemporalDataset,
)
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import FormalPrompt, build_formal_prompt
from agrimoe.models.language import answer_mode_id
from scripts.evaluate_uft_r2s_w24_development_answer_modes import parse_inline_choices
from scripts.prepare_sickle_temporal_vlm_cache import (
    TaskSelection,
    paired_temporal_sources,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = CODE_ROOT.parent

EXPECTED_SHA256 = {
    "rgb_resolved": "a4e69814470b51986b81f4da421599fa6e9c2382c30b021fba6e083d1e539ad8",
    "rgb_requests": "46934fe02c4c24d234e561e3d3be5fe344dd374bfc03dfd98f1bbff581dfe763",
    "rgb_sources": "988f4de82c3fa7439448e63f2c34c6f254e7df609e5daf39e753fd7ea4092715",
    "spectral_index": "d83cc78d864cc6f95288236d4ba36372c101fd1e405b2d4f8b02ba588b1c38be",
    "bigearthnet_cache": "28be398cc3b6e94c80bab0093ce8aea6e572a51d9494697802b755c9c6416efa",
    "sickle_cache": "0550887f893d37b68281ec4b7c11171d8b2abc8579b3d1948bebbfe748e7eb8e",
    "whu_cache": "ed9f81cd1627dba95e0413a79c1d3ed8bbd3f80f60820fa7faedc0ac27a2306e",
    "sickle_split": "9c16fe2ac45971ec4ebcd121897b30b7027f4ead99dc5c3685ee99fb0ab84f73",
    "bigearthnet_manifest": "33817e1be1b5dbaf5de3522f1a4f505d0802908e0a163a7db89cefb77ebefe67",
    "bigearthnet_labels": "88ad77d6e858c823660067d7c5950b9bb4670e99d592ac4b679bc317338be9c3",
    "bigearthnet_text": "d3b97f999456016bb13c2a8e94b8f47825654f07a0394a6b266a38b750ca1554",
    "whu_manifest": "4493c370aaa62a7faa7feb047771d6f201034086abad74fab39f6f9983195780",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CODE_ROOT / "outputs/qwen25_vl7b_development_manifest_20260920_v1",
    )
    parser.add_argument(
        "--rgb-resolved",
        type=Path,
        default=CODE_ROOT / "outputs/stage4_cache_v1/resolved/development.jsonl",
    )
    parser.add_argument(
        "--rgb-requests",
        type=Path,
        default=CODE_ROOT
        / "outputs/w35_rgb_development_images_20260906_v2/requests.jsonl",
    )
    parser.add_argument(
        "--rgb-sources",
        type=Path,
        default=CODE_ROOT
        / "outputs/w35_rgb_development_images_20260906_v2/image_sources.jsonl",
    )
    parser.add_argument(
        "--spectral-index",
        type=Path,
        default=CODE_ROOT / "outputs/stage4_cache_v1/spectral_readonly_index_v2.json",
    )
    parser.add_argument(
        "--bigearthnet-manifest",
        type=Path,
        default=WORKSPACE_ROOT
        / "datasets/BigEarthNet-S2/manifests/acceptance_v2_768.json",
    )
    parser.add_argument(
        "--bigearthnet-labels",
        type=Path,
        default=WORKSPACE_ROOT
        / "datasets/BigEarthNet-S2/manifests/acceptance_v2_768_labels.json",
    )
    parser.add_argument(
        "--bigearthnet-text",
        type=Path,
        default=WORKSPACE_ROOT / "datasets/bigearthnet/metadata/BigEarthNet.txt.parquet",
    )
    parser.add_argument(
        "--sickle-root",
        type=Path,
        default=WORKSPACE_ROOT / "datasets/SICKLE/selected",
    )
    parser.add_argument(
        "--sickle-split",
        type=Path,
        default=CODE_ROOT / "outputs/stage3_sickle_internal_protocol_v1/split_manifest.json",
    )
    parser.add_argument(
        "--whu-manifest",
        type=Path,
        default=WORKSPACE_ROOT
        / "datasets/whu_hi/manifests/honghu_spectral_transfer_development_v1.json",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def checked(path: Path, expected_sha256: str, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return path


def write_jsonl_atomic(rows: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def semantics_mapping(semantics: AgriculturalSemantics) -> dict[str, Any]:
    payload = asdict(semantics)
    for name, value in list(payload.items()):
        if isinstance(value, tuple):
            payload[name] = list(value)
    return payload


def spectral_prompt(task_id: int, question: str) -> tuple[Any, str]:
    task_category = f"task_{task_id}"
    if task_id == 6:
        return build_formal_prompt(question, answer_mode="generation"), task_category
    if task_id in {7, 10, 12}:
        return build_formal_prompt(question, answer_mode="short"), task_category
    if task_id == 11:
        return build_formal_prompt(question, answer_mode="numeric"), task_category
    if task_id in {8, 9}:
        stem, options, letters = parse_inline_choices(question)
        return (
            build_formal_prompt(
                stem,
                answer_mode="choice",
                options=options,
                valid_letters=letters,
            ),
            task_category,
        )
    raise ValueError(f"unsupported spectral Development task: {task_id}")


def tensor_to_uint8(rgb: torch.Tensor) -> torch.Tensor:
    if rgb.ndim != 3 or rgb.shape[0] != 3 or not rgb.is_floating_point():
        raise ValueError("RGB proxy must be floating point with shape [3,H,W]")
    if not torch.isfinite(rgb).all():
        raise ValueError("RGB proxy contains non-finite values")
    return rgb.detach().cpu().clamp(0.0, 1.0).mul(255).round().to(torch.uint8)


def temporal_mosaic(images: list[torch.Tensor], columns: int = 4) -> torch.Tensor:
    """Tile chronological RGB acquisitions row-major without content-dependent scaling."""

    if not images or columns <= 0:
        raise ValueError("temporal mosaic needs images and a positive column count")
    shapes = {tuple(image.shape) for image in images}
    if len(shapes) != 1 or next(iter(shapes))[0] != 3:
        raise ValueError("temporal mosaic inputs must share shape [3,H,W]")
    _, height, width = images[0].shape
    rows = math.ceil(len(images) / columns)
    mosaic = images[0].new_zeros((3, rows * height, columns * width))
    for index, image in enumerate(images):
        row, column = divmod(index, columns)
        mosaic[:, row * height : (row + 1) * height, column * width : (column + 1) * width] = image
    return mosaic


def save_png(rgb: torch.Tensor, path: Path) -> str:
    array = tensor_to_uint8(rgb).permute(1, 2, 0).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".png", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        Image.fromarray(array, mode="RGB").save(temporary, format="PNG", optimize=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return sha256_file(path)


def save_spectral_asset(
    *,
    path: Path,
    sample_id: str,
    modality: str,
    tensor: torch.Tensor,
    wavelengths: torch.Tensor | None,
    sensor_id: str,
    scale_id: str,
    pair_id: str | None,
    metadata: dict[str, Any],
) -> str:
    if modality not in {"rgb", "msi", "hsi"}:
        raise ValueError(f"unsupported asset modality: {modality}")
    if tensor.ndim != 3 or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
        raise ValueError("asset tensor must be finite floating point [C,H,W]")
    if modality != "rgb":
        if wavelengths is None or wavelengths.shape != tensor.shape[:1]:
            raise ValueError("spectral assets require one wavelength per band")
        if not torch.isfinite(wavelengths).all() or (wavelengths <= 0).any():
            raise ValueError("spectral wavelengths must be finite and positive")
    payload = {
        "format_version": 1,
        "sample_id": sample_id,
        "modality": modality,
        "tensor": tensor.detach().cpu().float().contiguous(),
        "wavelengths_um": (
            wavelengths.detach().cpu().float().contiguous()
            if wavelengths is not None
            else None
        ),
        "sensor_id": sensor_id,
        "scale_id": scale_id,
        "pair_id": pair_id,
        "metadata": metadata,
    }
    atomic_torch_save(path, payload)
    return sha256_file(path)


def asset_stem(sample_id: str) -> str:
    return hashlib.sha256(sample_id.encode()).hexdigest()


def base_record(
    *,
    sample_id: str,
    dataset: str,
    task_id: int,
    task_category: str,
    prompt: Any,
    reference: str,
    semantics: AgriculturalSemantics,
    agricultural_asset: dict[str, Any],
    qwen_image: dict[str, str],
    source: dict[str, Any],
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "dataset": dataset,
        "partition": "development",
        "task_id": int(task_id),
        "task_category": task_category,
        "answer_mode": prompt.answer_mode,
        "answer_mode_id": answer_mode_id(prompt.answer_mode),
        "prompt": {
            "system": prompt.system,
            "user": prompt.user,
            "max_new_tokens": int(prompt.max_new_tokens),
        },
        "reference": str(reference),
        "options": list(prompt.options),
        "valid_letters": list(prompt.valid_letters),
        "semantics": semantics_mapping(semantics),
        "agricultural_asset": agricultural_asset,
        "qwen_image": qwen_image,
        "source": source,
    }


def rgb_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    resolved = read_jsonl(args.rgb_resolved)
    requests = read_jsonl(args.rgb_requests)
    if len(resolved) != 4_683 or len(requests) != 4_683:
        raise ValueError("RGB Development must contain exactly 4,683 records")
    resolved_by_id = {row["sample_id"]: row for row in resolved}
    if len(resolved_by_id) != len(resolved):
        raise ValueError("RGB resolved records contain duplicate sample IDs")
    if set(resolved_by_id) != {row["sample_id"] for row in requests}:
        raise ValueError("RGB resolved/request identity sets differ")

    output = []
    for request in requests:
        source = resolved_by_id[request["sample_id"]]
        if request.get("partition") != "development" or source.get("partition") != "development":
            raise PermissionError("RGB manifest contains a non-Development record")
        if request["dataset"] != source["dataset"]:
            raise ValueError("RGB request/resolved dataset mismatch")
        image_paths = request["image_paths"]
        image_hashes = request["image_sha256"]
        if len(image_paths) != 1 or len(image_hashes) != 1:
            raise ValueError("new AgriMoE RGB Development requires one image per sample")
        image_path = Path(image_paths[0]).resolve()
        image_sha = sha256_file(image_path)
        if image_sha != image_hashes[0]:
            raise ValueError(f"RGB image SHA-256 mismatch: {image_path}")
        prompt_values = request["prompt"]
        # Requests were already generated with the shared formal prompt builder.  Preserve the
        # exact frozen text and token budget instead of regenerating them from source metadata.
        prompt = FormalPrompt(
            system=prompt_values["system"],
            user=prompt_values["user"],
            max_new_tokens=int(prompt_values["max_new_tokens"]),
            answer_mode=request["answer_mode"],
            options=tuple(request["options"]),
            valid_letters=tuple(request["valid_letters"]),
        )
        semantics = AgriculturalSemantics.from_mapping(
            {
                "task_id": int(source["task_id"]),
                "task_description": str(source["task"]).replace("_", " "),
                "crop": source.get("crop"),
                "disease": source.get("disease"),
            }
        )
        image_spec = {"path": str(image_path), "sha256": image_sha}
        output.append(
            base_record(
                sample_id=str(source["sample_id"]),
                dataset=str(source["dataset"]),
                task_id=int(source["task_id"]),
                task_category=str(source["task"]),
                prompt=prompt,
                reference=str(source["answer"]),
                semantics=semantics,
                agricultural_asset={"kind": "rgb_image", **image_spec},
                qwen_image=image_spec,
                source={
                    "kind": "stage4_rgb_materialization",
                    "question_id": str(source["question_id"]),
                    "pair_id": source.get("pair_id"),
                    "manifest": str(source["manifest"]),
                    "manifest_sha256": str(source["manifest_sha256"]),
                },
            )
        )
    return output


def load_spectral_sources(index: dict[str, Any]) -> dict[str, dict[str, Any]]:
    loaded = {}
    expected_by_name = {
        "bigearthnet_vlm_cache.pt": EXPECTED_SHA256["bigearthnet_cache"],
        "train_calibration_test_cache.pt": EXPECTED_SHA256["sickle_cache"],
        "honghu_development_cache.pt": EXPECTED_SHA256["whu_cache"],
    }
    for value, specification in index["sources"].items():
        path = (CODE_ROOT / value).resolve()
        expected = expected_by_name[path.name]
        if specification != {"sha256": expected, "read_only": True}:
            raise ValueError(f"spectral index source contract changed: {path.name}")
        checked(path, expected, path.name)
        loaded[path.name] = torch.load(path, map_location="cpu", weights_only=False)
    if set(loaded) != set(expected_by_name):
        raise ValueError("spectral source set differs from the frozen contract")
    return loaded


def load_index_sample(
    sources: dict[str, dict[str, Any]], dataset: str, reference: dict[str, Any]
) -> Any:
    cache_name = {
        "BigEarthNet-S2": "bigearthnet_vlm_cache.pt",
        "SICKLE": "train_calibration_test_cache.pt",
        "WHU-Hi-HongHu": "honghu_development_cache.pt",
    }[dataset]
    sample = sources[cache_name][reference["source_key"]][reference["source_index"]]
    if sample.stage2.sample_id != reference["sample_id"]:
        raise ValueError("spectral source reference no longer aligns with its sample ID")
    if sample.stage2.semantics.task_id != int(reference["task_id"]):
        raise ValueError("spectral source reference no longer aligns with its task ID")
    return sample


def save_materialized_record(
    *,
    output_dir: Path,
    dataset: str,
    reference: dict[str, Any],
    old_sample: Any,
    modality: str,
    tensor: torch.Tensor,
    wavelengths: torch.Tensor | None,
    proxy: torch.Tensor,
    sensor_id: str,
    scale_id: str,
    pair_id: str | None,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    sample_id = str(reference["sample_id"])
    stem = asset_stem(sample_id)
    asset_path = output_dir / "spectral_assets" / f"{stem}.pt"
    proxy_path = output_dir / "qwen_proxies" / f"{stem}.png"
    asset_sha = save_spectral_asset(
        path=asset_path,
        sample_id=sample_id,
        modality=modality,
        tensor=tensor,
        wavelengths=wavelengths,
        sensor_id=sensor_id,
        scale_id=scale_id,
        pair_id=pair_id,
        metadata=metadata,
    )
    proxy_sha = save_png(proxy, proxy_path)
    prompt, task_category = spectral_prompt(
        int(reference["task_id"]), str(old_sample.question)
    )
    return base_record(
        sample_id=sample_id,
        dataset=dataset,
        task_id=int(reference["task_id"]),
        task_category=task_category,
        prompt=prompt,
        reference=str(old_sample.answer),
        semantics=old_sample.stage2.semantics,
        agricultural_asset={
            "kind": "tensor_asset",
            "path": str(asset_path.resolve()),
            "sha256": asset_sha,
            "modality": modality,
        },
        qwen_image={"path": str(proxy_path.resolve()), "sha256": proxy_sha},
        source={
            "kind": "raw_spectral_reconstruction",
            "source_key": str(reference["source_key"]),
            "source_index": int(reference["source_index"]),
            **metadata,
        },
    )


def materialize_bigearthnet(
    args: argparse.Namespace,
    output_dir: Path,
    references: list[dict[str, Any]],
    sources: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    old_samples = [load_index_sample(sources, "BigEarthNet-S2", row) for row in references]
    annotation_ids = [int(sample.stage2.sample_id.split("-", 1)[1]) for sample in old_samples]
    table = arrow_dataset.dataset(args.bigearthnet_text, format="parquet").to_table(
        filter=arrow_dataset.field("ID").isin(annotation_ids),
        columns=["ID", "patch_id", "input", "output", "split"],
    )
    annotations = {int(row["ID"]): row for row in table.to_pylist()}
    if annotations.keys() != set(annotation_ids):
        raise ValueError("BigEarthNet.txt is missing a frozen Development annotation")
    images = BigEarthNetMSIPatchDataset(
        args.bigearthnet_manifest,
        "val",
        include_derived_rgb=True,
        label_index_path=args.bigearthnet_labels,
    )
    image_indices = {row["patch_id"]: index for index, row in enumerate(images.records)}
    output = []
    for reference, old_sample, annotation_id in zip(references, old_samples, annotation_ids):
        annotation = annotations[annotation_id]
        if annotation["split"] != "validation":
            raise PermissionError("BigEarthNet annotation is outside validation")
        if (
            str(annotation["input"]) != old_sample.question
            or str(annotation["output"]) != old_sample.answer
        ):
            raise ValueError("BigEarthNet raw text differs from the frozen cache")
        image = images[image_indices[str(annotation["patch_id"])]]
        if image.msi is None or image.rgb is None:
            raise ValueError("BigEarthNet source lacks MSI or deterministic RGB proxy")
        output.append(
            save_materialized_record(
                output_dir=output_dir,
                dataset="BigEarthNet-S2",
                reference=reference,
                old_sample=old_sample,
                modality="msi",
                tensor=image.msi,
                wavelengths=image.wavelengths["msi"] / 1000.0,
                proxy=image.rgb,
                sensor_id="Sentinel-2-MSI-L2A",
                scale_id=str(image.scale_id),
                pair_id=old_sample.stage2.pair_id,
                metadata={
                    "annotation_id": annotation_id,
                    "patch_id": str(annotation["patch_id"]),
                    "raw_representation": "12-band reflectance cube",
                    "qwen_proxy": "B04/B03/B02 true-color",
                },
            )
        )
    return output


def materialize_sickle(
    args: argparse.Namespace,
    output_dir: Path,
    references: list[dict[str, Any]],
    sources: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    split = json.loads(args.sickle_split.read_text())
    records = {row["pair_id"]: row for row in split["splits"]["calibration"]}
    dataset = SickleTemporalDataset(
        args.sickle_root,
        "train",
        sensors=("S2",),
        output_size=33,
        max_acquisitions=8,
    )
    dataset_indices = {
        str(row["UNIQUE_ID"]): index for index, row in enumerate(dataset.records)
    }
    reconstructed: dict[str, dict[str, Any]] = {}
    output = []
    for reference in references:
        old_sample = load_index_sample(sources, "SICKLE", reference)
        pair_id = str(old_sample.stage2.pair_id)
        if pair_id not in reconstructed:
            record = records[pair_id]
            source_id = str(record["sample_id"])
            selection = TaskSelection(
                index=dataset_indices[source_id],
                sample_id=source_id,
                task=str(record["task"]),
                answer=str(record["answer"]),
            )
            rgb_sources, msi_sources, dates = paired_temporal_sources(
                dataset[selection.index], selection
            )
            observed_dates = [stamp.isoformat() for stamp in dates]
            if observed_dates != record["dates"]:
                raise ValueError(f"SICKLE acquisition dates changed: {pair_id}")
            rgb_frames = [item.rgb for item in rgb_sources]
            if any(frame is None for frame in rgb_frames):
                raise ValueError("SICKLE temporal RGB reconstruction lost a frame")
            proxy = temporal_mosaic([frame for frame in rgb_frames if frame is not None])
            msi_frames = [item.msi for item in msi_sources]
            if any(frame is None for frame in msi_frames):
                raise ValueError("SICKLE temporal MSI reconstruction lost a frame")
            msi = torch.cat([frame for frame in msi_frames if frame is not None], dim=0)
            wavelengths = torch.cat(
                [item.wavelengths["msi"] for item in msi_sources], dim=0
            )
            if msi.shape[0] != int(record["msi_band_tokens"]):
                raise ValueError("SICKLE channel stack differs from the frozen acquisition count")
            reconstructed[pair_id] = {
                "rgb": proxy,
                "msi": msi,
                "wavelengths": wavelengths,
                "proxy": proxy,
                "dates": observed_dates,
                "record": record,
            }
        raw = reconstructed[pair_id]
        modality = "rgb" if reference["source_key"].endswith("_rgb") else "msi"
        output.append(
            save_materialized_record(
                output_dir=output_dir,
                dataset="SICKLE",
                reference=reference,
                old_sample=old_sample,
                modality=modality,
                tensor=raw[modality],
                wavelengths=raw["wavelengths"] if modality == "msi" else None,
                proxy=raw["proxy"],
                sensor_id="Sentinel-2-MSI",
                scale_id="SICKLE-target-plot",
                pair_id=pair_id,
                metadata={
                    "source_sample_id": str(raw["record"]["sample_id"]),
                    "dates": raw["dates"],
                    "raw_representation": (
                        "chronological RGB mosaic"
                        if modality == "rgb"
                        else "chronological acquisition channel-stack with repeated wavelengths"
                    ),
                    "qwen_proxy": "chronological row-major RGB mosaic, four columns",
                },
            )
        )
    return output


def materialize_whu(
    args: argparse.Namespace,
    output_dir: Path,
    references: list[dict[str, Any]],
    sources: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    manifest = json.loads(args.whu_manifest.read_text())
    if manifest.get("protocol") != "whu-honghu-spectral-transfer-development-v1":
        raise ValueError("WHU manifest protocol changed")
    records = manifest["splits"]["calibration"]
    raster = EnviRaster(Path(manifest["source_files"][0]["path"]))
    wavelengths = torch.tensor(raster.header.wavelengths, dtype=torch.float32) / 1000.0
    rgb_indices = list(manifest["pseudo_rgb"]["band_indices_zero_based"])
    reconstructed: dict[int, dict[str, Any]] = {}
    output = []
    for reference in references:
        old_sample = load_index_sample(sources, "WHU-Hi-HongHu", reference)
        source_index = int(reference["source_index"])
        if source_index not in reconstructed:
            record = records[source_index]
            cube = raster.read_window(
                int(record["row"]),
                int(record["column"]),
                int(record["height"]),
                int(record["width"]),
            )
            hsi = torch.from_numpy(cube).permute(2, 0, 1).float()
            hsi = (hsi / float(manifest["radiance_scale_p995"])).clamp_(0.0, 1.0)
            reconstructed[source_index] = {
                "record": record,
                "hsi": hsi,
                "rgb": hsi[rgb_indices],
            }
        raw = reconstructed[source_index]
        record = raw["record"]
        expected_suffix = "rgb" if reference["source_key"].endswith("_rgb") else "hsi"
        if reference["sample_id"] != f"{record['sample_id']}:{expected_suffix}":
            raise ValueError("WHU raw record differs from frozen spectral index")
        output.append(
            save_materialized_record(
                output_dir=output_dir,
                dataset="WHU-Hi-HongHu",
                reference=reference,
                old_sample=old_sample,
                modality=expected_suffix,
                tensor=raw[expected_suffix],
                wavelengths=wavelengths if expected_suffix == "hsi" else None,
                proxy=raw["rgb"],
                sensor_id="Headwall-Nano-Hyperspec",
                scale_id="WHU-Hi-HongHu-16px",
                pair_id=str(record["pair_id"]),
                metadata={
                    "row": int(record["row"]),
                    "column": int(record["column"]),
                    "class_id": int(record["class_id"]),
                    "raw_representation": (
                        "pseudo-RGB source bands"
                        if expected_suffix == "rgb"
                        else "270-band radiance cube"
                    ),
                    "qwen_proxy": "fixed 665/560/490nm nearest-band pseudo-RGB",
                },
            )
        )
    return output


def ordered_identity_sha256(records: list[dict[str, Any]]) -> str:
    lines = []
    for row in records:
        lines.append(
            "\t".join(
                (
                    row["sample_id"],
                    row["dataset"],
                    str(row["task_id"]),
                    row["answer_mode"],
                    row["agricultural_asset"]["sha256"],
                    row["qwen_image"]["sha256"],
                )
            )
        )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite Development manifest: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    input_paths = {
        "rgb_resolved": checked(args.rgb_resolved, EXPECTED_SHA256["rgb_resolved"], "RGB resolved"),
        "rgb_requests": checked(args.rgb_requests, EXPECTED_SHA256["rgb_requests"], "RGB requests"),
        "rgb_sources": checked(args.rgb_sources, EXPECTED_SHA256["rgb_sources"], "RGB sources"),
        "spectral_index": checked(
            args.spectral_index, EXPECTED_SHA256["spectral_index"], "spectral index"
        ),
        "sickle_split": checked(args.sickle_split, EXPECTED_SHA256["sickle_split"], "SICKLE split"),
        "bigearthnet_manifest": checked(
            args.bigearthnet_manifest,
            EXPECTED_SHA256["bigearthnet_manifest"],
            "BigEarthNet manifest",
        ),
        "bigearthnet_labels": checked(
            args.bigearthnet_labels,
            EXPECTED_SHA256["bigearthnet_labels"],
            "BigEarthNet labels",
        ),
        "bigearthnet_text": checked(
            args.bigearthnet_text,
            EXPECTED_SHA256["bigearthnet_text"],
            "BigEarthNet.txt",
        ),
        "whu_manifest": checked(args.whu_manifest, EXPECTED_SHA256["whu_manifest"], "WHU manifest"),
    }
    for name, path in input_paths.items():
        setattr(args, name, path)

    records = rgb_records(args)
    index = json.loads(args.spectral_index.read_text())
    if not index.get("passed") or set(index.get("partitions", {})) != {"train", "development"}:
        raise ValueError("spectral index is not the frozen Train/Development index")
    spectral_sources = load_spectral_sources(index)
    development = index["partitions"]["development"]
    builders = {
        "BigEarthNet-S2": materialize_bigearthnet,
        "SICKLE": materialize_sickle,
        "WHU-Hi-HongHu": materialize_whu,
    }
    for dataset, references in development.items():
        records.extend(
            builders[dataset](
                args, args.output_dir, references, spectral_sources
            )
        )

    sample_ids = [row["sample_id"] for row in records]
    counts = Counter(row["dataset"] for row in records)
    expected_counts = {
        "AgroInstruct": 1_200,
        "CDDM": 1_126,
        "EarthVQA": 1_200,
        "PlantExpertVQA": 1_157,
        "BigEarthNet-S2": 24,
        "SICKLE": 96,
        "WHU-Hi-HongHu": 64,
    }
    checks = {
        "sample_count_is_4867": len(records) == 4_867,
        "sample_ids_unique": len(sample_ids) == len(set(sample_ids)),
        "dataset_counts_exact": dict(counts) == expected_counts,
        "development_only": all(row["partition"] == "development" for row in records),
        "all_assets_exist": all(
            Path(row["agricultural_asset"]["path"]).is_file()
            and Path(row["qwen_image"]["path"]).is_file()
            for row in records
        ),
        "no_legacy_visual_tokens": all(
            row["agricultural_asset"]["kind"] in {"rgb_image", "tensor_asset"}
            for row in records
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Development materialization audit failed: {checks}")

    manifest_path = args.output_dir / "manifest.jsonl"
    write_jsonl_atomic(records, manifest_path)
    audit = {
        "format_version": 1,
        "status": "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_MANIFEST_FROZEN",
        "scope": "4,867 Development samples; no model forward; no Test access",
        "manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
            "ordered_identity_sha256": ordered_identity_sha256(records),
            "record_count": len(records),
        },
        "input_sha256": {
            name: {"path": str(path), "sha256": EXPECTED_SHA256[name]}
            for name, path in input_paths.items()
        },
        "source_cache_sha256": {
            name: EXPECTED_SHA256[name]
            for name in ("bigearthnet_cache", "sickle_cache", "whu_cache")
        },
        "dataset_counts": dict(counts),
        "answer_mode_counts": dict(Counter(row["answer_mode"] for row in records)),
        "modality_counts": dict(
            Counter(row["agricultural_asset"].get("modality", "rgb") for row in records)
        ),
        "checks": checks,
        "policy_audit": {
            "partition": "development",
            "model_forwards": 0,
            "parameter_updates": 0,
            "test_forwards": 0,
            "legacy_stage2_tokens_used_as_model_input": False,
        },
    }
    atomic_write_json(args.output_dir / "audit.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
