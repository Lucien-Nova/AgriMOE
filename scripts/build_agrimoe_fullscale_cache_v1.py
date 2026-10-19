#!/usr/bin/env python3
"""Build resumable multimodal cache chunks for the expanded AgriMoE Train set."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from PIL import Image
from torchvision.transforms import functional as vision_functional

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    UnifiedAgriSample,
    VisionLanguageSample,
)
from agrimoe.data.bigearthnet import BigEarthNetMSIPatchDataset
from agrimoe.data.envi import WHUHiPatchDataset
from agrimoe.data.sickle import SickleTemporalDataset
from agrimoe.data.stage4_cache import (
    BuildLock,
    atomic_torch_save,
    atomic_write_json,
    sha256_file,
    shard_specs,
)
from agrimoe.evaluation.formal_vlm import (
    build_formal_prompt,
    parse_multi_choice_answer,
    parse_numeric_answer,
)
from agrimoe.models.language.answer_mode_router import answer_mode_spec

try:
    from scripts.build_stage4_resumable_cache import QuestionEncoder
    from scripts.train_stage2_vlm_acceptance import (
        build_visual_tokenizer,
        encode_samples,
    )
except (ImportError, ModuleNotFoundError):
    from build_stage4_resumable_cache import QuestionEncoder
    from train_stage2_vlm_acceptance import build_visual_tokenizer, encode_samples


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_STATUS = "AGRIMOE_FULLSCALE_GPU5_V1_AUTHORIZED"


@dataclass(frozen=True)
class SourceSample:
    sample_id: str
    image: UnifiedAgriSample
    semantics: AgriculturalSemantics
    question: str
    answer: str
    answer_mode: str
    options: tuple[str, ...]
    valid_letters: tuple[str, ...]


@dataclass(frozen=True)
class TextContract:
    question: str
    answer: str
    answer_mode: str
    options: tuple[str, ...]
    valid_letters: tuple[str, ...]
    semantics: AgriculturalSemantics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    return parser.parse_args()


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def verified_file(specification: dict[str, Any], label: str) -> Path:
    path = resolve_path(specification["path"])
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return path


def load_config(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    path = args.config.resolve()
    observed = sha256_file(path)
    if observed != args.config_sha256:
        raise ValueError("full-scale config SHA-256 mismatch")
    config = json.loads(path.read_text())
    if config.get("status") != EXPECTED_STATUS:
        raise PermissionError("config does not authorize full-scale cache construction")
    boundary = config.get("data_boundary", {})
    if (
        boundary.get("allowed_source_partitions") != ["train"]
        or int(boundary.get("development_forwards", -1)) != 0
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
    ):
        raise PermissionError("cache configuration crosses the Train-only boundary")
    for label in ("stage1_checkpoint", "dofa_checkpoint", "concept_vocabulary"):
        verified_file(config["parents"][label], label)
    verified_file(config["parents"]["bridge_runtime"], "bridge_runtime")
    for label, specification in config["sources"].items():
        verified_file(specification, f"source.{label}")
    return config, observed


def load_manifest_contract(
    config: dict[str, Any], config_sha256: str
) -> tuple[dict[str, Any], list[tuple[Path, list[dict[str, Any]], str]]]:
    marker_path = resolve_path(config["manifest"]["ready_marker"])
    index_path = resolve_path(config["manifest"]["index"])
    if not marker_path.is_file() or not index_path.is_file():
        raise FileNotFoundError("CPU manifest preflight has not completed")
    marker = json.loads(marker_path.read_text())
    if marker.get("passed") is not True or marker.get("config_sha256") != config_sha256:
        raise PermissionError("CPU manifest preflight marker is not valid for this config")
    index_sha256 = sha256_file(index_path)
    registered_index_sha = marker.get("manifest_index_sha256") or marker.get(
        "index_sha256"
    )
    if registered_index_sha != index_sha256:
        raise ValueError("manifest index differs from the passing CPU marker")
    index = json.loads(index_path.read_text())
    shard_entries = index.get("shards", ())
    expected_shards = int(config["manifest"]["shard_count"])
    if len(shard_entries) != expected_shards:
        raise ValueError("manifest index has the wrong shard count")
    loaded = []
    for shard_index, entry in enumerate(shard_entries):
        path = resolve_path(entry["path"])
        observed = sha256_file(path)
        if observed != entry["sha256"]:
            raise ValueError(f"manifest shard {shard_index} SHA-256 mismatch")
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(records) != int(config["manifest"]["records_per_shard"]):
            raise ValueError(f"manifest shard {shard_index} record count differs")
        loaded.append((path, records, observed))
    if sum(len(records) for _, records, _ in loaded) != int(
        config["manifest"]["total_records"]
    ):
        raise ValueError("manifest aggregate count differs")
    return index, loaded


def _rgb(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        resized = vision_functional.resize(image.convert("RGB"), [224, 224])
        return vision_functional.pil_to_tensor(resized).float().div_(255.0)


def _gray(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        resized = vision_functional.resize(image.convert("L"), [224, 224])
        return vision_functional.pil_to_tensor(resized).float().div_(255.0)


def _tuple_text(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    return tuple(str(item) for item in value if str(item).strip())


class SourceResolver:
    """Resolve manifest identities without allowing a split to be selected at runtime."""

    def __init__(self, config: dict[str, Any], vocabulary: ConceptVocabulary) -> None:
        self.config = config
        self.vocabulary = vocabulary
        cache = config["cache"]
        self.bigearthnet = BigEarthNetMSIPatchDataset(
            resolve_path(cache["bigearthnet_manifest"]),
            "train",
            label_index_path=resolve_path(cache["bigearthnet_labels"]),
        )
        self.bigearthnet_by_id = {
            str(record["patch_id"]): index
            for index, record in enumerate(self.bigearthnet.records)
        }
        self.sickle = SickleTemporalDataset(
            resolve_path(cache["sickle_root"]),
            "train",
            sensors=("S2",),
            max_acquisitions=1,
        )
        self.sickle_by_id = {
            str(record["UNIQUE_ID"]): index
            for index, record in enumerate(self.sickle.records)
        }
        self.whu = WHUHiPatchDataset(resolve_path(cache["whu_manifest"]), "train")
        self.whu_by_id = {
            str(record["sample_id"]): index for index, record in enumerate(self.whu.records)
        }

    def _concepts(self, record: dict[str, Any], field: str) -> tuple[str, ...] | None:
        values = _tuple_text(record.get(field))
        if not values:
            return None
        allowed = set(self.vocabulary.categories[field])
        normalized = tuple(
            value
            if value in allowed
            else re.sub(r"[^a-z0-9]+", "_", value.strip().casefold()).strip("_")
            for value in values
        )
        unknown = set(normalized).difference(allowed)
        if unknown:
            raise ValueError(
                f"manifest contains unknown {field} concepts: {sorted(unknown)[:3]}"
            )
        return normalized

    def image(self, record: dict[str, Any]) -> UnifiedAgriSample:
        dataset = str(record["dataset"])
        group_id = str(record["visual_group_id"])
        if dataset == "PlantExpertVQA":
            path = resolve_path(record["image_path"])
            return UnifiedAgriSample(
                sample_id=group_id,
                rgb=_rgb(path),
                sensor_id="PlantExpertVQA-RGB",
                scale_id="plant-closeup",
                pair_id=group_id,
                metadata={"source_dataset": dataset, "official_split": "train"},
            )
        if dataset == "Agriculture-Vision":
            return UnifiedAgriSample(
                sample_id=group_id,
                rgb=_rgb(resolve_path(record["rgb_path"])),
                msi=_gray(resolve_path(record["nir_path"])),
                wavelengths={"msi": torch.tensor([800.0])},
                sensor_id="Agriculture-Vision-RGB-NIR",
                scale_id="field-tile",
                pair_id=group_id,
                metadata={"source_dataset": dataset, "official_split": "train"},
            )
        if dataset == "BigEarthNet-S2":
            patch_id = str(record.get("patch_id") or record.get("source_sample_id"))
            image = self.bigearthnet[self.bigearthnet_by_id[patch_id]]
            image.pair_id = group_id
            return image
        if dataset == "SICKLE":
            plot_id = str(
                record.get("plot_id")
                or record.get("source_sample_id")
                or record.get("source_id")
            )
            image = self.sickle[self.sickle_by_id[plot_id]].to_unified("S2")
            image.pair_id = group_id
            return image
        if dataset == "WHU-Hi":
            sample_id = str(
                record.get("source_sample_id")
                or record.get("patch_id")
                or record.get("source_id")
            )
            image = self.whu[self.whu_by_id[sample_id]]
            image.pair_id = group_id
            return image
        raise ValueError(f"unsupported full-scale dataset: {dataset}")

    def contract(self, record: dict[str, Any]) -> TextContract:
        """Build text/semantic metadata without decoding the visual source."""

        mode = str(record["answer_mode"])
        options = _tuple_text(record.get("options"))
        letters = tuple(letter.upper() for letter in _tuple_text(record.get("valid_letters")))
        answer_mode_spec(
            mode,
            options=options,
            valid_letters=letters,
            validate_candidates=True,
        )
        prompt = build_formal_prompt(
            str(record["question"]),
            answer_mode=mode,
            options=options,
            valid_letters=letters,
        )
        answer = str(record["answer"]).strip()
        if mode == "multi_choice":
            parsed = parse_multi_choice_answer(answer, valid_letters=letters)
            if not parsed or parsed != answer.replace(" ", ""):
                raise ValueError("multi_choice target is not a canonical ordered letter set")
        if mode == "numeric" and not parse_numeric_answer(answer):
            raise ValueError("numeric target is not parseable")
        semantics = AgriculturalSemantics(
            task_id=int(record["task_id"]),
            task_description=str(
                record.get("task_description")
                or record.get("task")
                or "agricultural visual question answering"
            ).replace("_", " "),
            crop=self._concepts(record, "crop"),
            disease=self._concepts(record, "disease"),
        )
        return TextContract(
            question=prompt.user,
            answer=answer,
            answer_mode=mode,
            options=options,
            valid_letters=letters,
            semantics=semantics,
        )

    def source(self, record: dict[str, Any]) -> SourceSample:
        contract = self.contract(record)
        return SourceSample(
            sample_id=str(record["sample_id"]),
            image=self.image(record),
            semantics=contract.semantics,
            question=contract.question,
            answer=contract.answer,
            answer_mode=contract.answer_mode,
            options=contract.options,
            valid_letters=contract.valid_letters,
        )


def initial_state(
    config: dict[str, Any],
    config_sha256: str,
    manifests: list[tuple[Path, list[dict[str, Any]], str]],
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "scope": "AgriMoE full-scale resumable multimodal Train cache",
        "config_sha256": config_sha256,
        "manifest_shards": [
            {"path": str(path), "sha256": digest, "record_count": len(records)}
            for path, records, digest in manifests
        ],
        "chunk_size": int(config["cache"]["chunk_size"]),
        "stage1_checkpoint_sha256": config["parents"]["stage1_checkpoint"]["sha256"],
        "dofa_checkpoint_sha256": config["parents"]["dofa_checkpoint"]["sha256"],
        "text_chunks": {},
        "visual_chunks": {},
        "complete": False,
    }


def load_state(
    output_dir: Path,
    expected: dict[str, Any],
) -> dict[str, Any]:
    path = output_dir / "build_state.json"
    if not path.exists():
        atomic_write_json(path, expected)
        return expected
    state = json.loads(path.read_text())
    for key in (
        "scope",
        "config_sha256",
        "manifest_shards",
        "chunk_size",
        "stage1_checkpoint_sha256",
        "dofa_checkpoint_sha256",
    ):
        if state.get(key) != expected[key]:
            raise ValueError(f"existing full-scale cache has different {key}")
    return state


def all_chunks(
    manifests: list[tuple[Path, list[dict[str, Any]], str]], chunk_size: int
) -> list[tuple[int, Any, list[dict[str, Any]], str]]:
    chunks = []
    for manifest_index, (_, records, manifest_sha) in enumerate(manifests):
        partition = f"shard_{manifest_index:02d}"
        for specification in shard_specs(partition, len(records), chunk_size):
            chunks.append(
                (
                    manifest_index,
                    specification,
                    records[specification.start : specification.stop],
                    manifest_sha,
                )
            )
    return chunks


def chunk_valid(path: Path, state_row: dict[str, Any] | None) -> bool:
    return bool(
        state_row
        and path.is_file()
        and state_row.get("sha256") == sha256_file(path)
    )


def reject_unregistered_or_corrupt_chunk(
    path: Path, state_row: dict[str, Any] | None, label: str
) -> None:
    if path.exists() or state_row is not None:
        raise ValueError(
            f"{label} cache chunk exists but does not match committed state: {path}"
        )


def commit_state(output_dir: Path, state: dict[str, Any]) -> None:
    atomic_write_json(output_dir / "build_state.json", state)


def build_text(
    config: dict[str, Any],
    output_dir: Path,
    state: dict[str, Any],
    chunks: list[tuple[int, Any, list[dict[str, Any]], str]],
    resolver: SourceResolver,
    device: torch.device,
) -> None:
    pending = [
        item
        for item in chunks
        if not chunk_valid(
            output_dir / "text" / f"{item[1].name}.pt",
            state["text_chunks"].get(item[1].name),
        )
    ]
    if not pending:
        return
    encoder = QuestionEncoder(resolve_path(config["parents"]["qwen_model"]["path"]), device)
    try:
        for _, specification, records, manifest_sha in pending:
            path = output_dir / "text" / f"{specification.name}.pt"
            reject_unregistered_or_corrupt_chunk(
                path, state["text_chunks"].get(specification.name), "text"
            )
            contracts = [resolver.contract(record) for record in records]
            embeddings = encoder.encode([contract.question for contract in contracts])
            atomic_torch_save(
                path,
                {
                    "format_version": 1,
                    "name": specification.name,
                    "manifest_sha256": manifest_sha,
                    "question_ids": [str(record["question_id"]) for record in records],
                    "embeddings": embeddings,
                },
            )
            state["text_chunks"][specification.name] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "record_count": len(records),
            }
            commit_state(output_dir, state)
            print(f"fullscale-cache text={specification.name}", flush=True)
    finally:
        encoder.close()


def encode_preserving_contracts(
    sources: list[SourceSample],
    embeddings: torch.Tensor,
    visual_tokenizer: torch.nn.Module,
    device: torch.device,
) -> list[VisionLanguageSample]:
    by_shape: dict[tuple[str, tuple[int, int]], list[int]] = defaultdict(list)
    for index, source in enumerate(sources):
        present = [
            (name, getattr(source.image, name))
            for name in ("rgb", "msi", "hsi")
            if getattr(source.image, name) is not None
        ]
        signature = "+".join(name for name, _ in present)
        spatial = tuple(present[0][1].shape[-2:])
        by_shape[(signature, spatial)].append(index)
    encoded_by_index: dict[int, VisionLanguageSample] = {}
    for indices in by_shape.values():
        local_sources = [sources[index] for index in indices]
        local_embeddings = embeddings[torch.tensor(indices)]
        local_encoded = encode_samples(
            local_sources, visual_tokenizer, local_embeddings, device
        )
        for index, encoded, source in zip(indices, local_encoded, local_sources):
            encoded_by_index[index] = VisionLanguageSample(
                encoded.stage2,
                source.question,
                source.answer,
                answer_mode=source.answer_mode,
                options=source.options,
                valid_letters=source.valid_letters,
            )
    return [encoded_by_index[index] for index in range(len(sources))]


def build_visual(
    config: dict[str, Any],
    output_dir: Path,
    state: dict[str, Any],
    chunks: list[tuple[int, Any, list[dict[str, Any]], str]],
    resolver: SourceResolver,
    device: torch.device,
) -> None:
    pending = [
        item
        for item in chunks
        if not chunk_valid(
            output_dir / "visual" / f"{item[1].name}.pt",
            state["visual_chunks"].get(item[1].name),
        )
    ]
    if not pending:
        return
    tokenizer = build_visual_tokenizer(
        SimpleNamespace(
            stage1_checkpoint=resolve_path(config["parents"]["stage1_checkpoint"]["path"]),
            dofa_checkpoint=resolve_path(config["parents"]["dofa_checkpoint"]["path"]),
            dofa_source_root=resolve_path(config["cache"]["dofa_source_root"]),
        ),
        device,
    )
    try:
        for _, specification, records, manifest_sha in pending:
            path = output_dir / "visual" / f"{specification.name}.pt"
            reject_unregistered_or_corrupt_chunk(
                path, state["visual_chunks"].get(specification.name), "visual"
            )
            text_path = output_dir / "text" / f"{specification.name}.pt"
            text_state = state["text_chunks"].get(specification.name)
            if not chunk_valid(text_path, text_state):
                raise ValueError(f"text chunk is not committed: {specification.name}")
            text = torch.load(text_path, map_location="cpu", weights_only=False)
            question_ids = [str(record["question_id"]) for record in records]
            if text["question_ids"] != question_ids:
                raise ValueError("text and manifest identities differ")
            sources = [resolver.source(record) for record in records]
            samples = encode_preserving_contracts(
                sources, text["embeddings"], tokenizer, device
            )
            metadata = [
                {
                    "dataset": str(record["dataset"]),
                    "sample_id": str(record["sample_id"]),
                    "question_id": str(record["question_id"]),
                    "visual_group_id": str(record["visual_group_id"]),
                    "task_id": int(record["task_id"]),
                    "answer_mode": str(record["answer_mode"]),
                    "modality_ids": sorted(
                        {
                            int(value)
                            for value in sample.stage2.modality_ids.tolist()
                        }
                    ),
                }
                for record, sample in zip(records, samples)
            ]
            atomic_torch_save(
                path,
                {
                    "format_version": 1,
                    "name": specification.name,
                    "manifest_sha256": manifest_sha,
                    "text_sha256": text_state["sha256"],
                    "question_ids": question_ids,
                    "samples": samples,
                    "metadata": metadata,
                },
            )
            state["visual_chunks"][specification.name] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "record_count": len(records),
            }
            commit_state(output_dir, state)
            print(f"fullscale-cache visual={specification.name}", flush=True)
            del text, sources, samples
            gc.collect()
    finally:
        tokenizer.to("cpu")
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    config, config_sha256 = load_config(args)
    _, manifests = load_manifest_contract(config, config_sha256)
    output_dir = resolve_path(config["cache"]["output_dir"])
    complete_path = resolve_path(config["cache"]["complete_marker"])
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("full-scale cache construction requires CUDA")
    torch.cuda.set_per_process_memory_fraction(
        float(config["execution"]["cuda_process_memory_fraction"]), device=0
    )
    vocabulary = ConceptVocabulary.load(
        resolve_path(config["parents"]["concept_vocabulary"]["path"])
    )
    resolver = SourceResolver(config, vocabulary)
    expected = initial_state(config, config_sha256, manifests)
    chunks = all_chunks(manifests, int(config["cache"]["chunk_size"]))
    with BuildLock(output_dir / "build.lock"):
        state = load_state(output_dir, expected)
        build_text(config, output_dir, state, chunks, resolver, device)
        build_visual(config, output_dir, state, chunks, resolver, device)
        expected_count = len(chunks)
        state["complete"] = (
            len(state["text_chunks"]) == expected_count
            and len(state["visual_chunks"]) == expected_count
        )
        state["expected_chunk_count"] = expected_count
        commit_state(output_dir, state)
        if not state["complete"]:
            raise RuntimeError("full-scale cache build ended before all chunks committed")
        state_sha256 = sha256_file(output_dir / "build_state.json")
        aggregate = hashlib.sha256(
            "\n".join(
                state["visual_chunks"][name]["sha256"]
                for name in sorted(state["visual_chunks"])
            ).encode()
        ).hexdigest()
        report = {
            "format_version": 1,
            "status": "AGRIMOE_FULLSCALE_CACHE_COMPLETE",
            "passed": True,
            "config_sha256": config_sha256,
            "build_state_sha256": state_sha256,
            "visual_chunk_set_sha256": aggregate,
            "chunk_count": expected_count,
            "record_count": sum(
                int(item["record_count"]) for item in state["visual_chunks"].values()
            ),
            "development_forwards": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
        }
        atomic_write_json(complete_path, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
