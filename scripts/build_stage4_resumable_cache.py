#!/usr/bin/env python3
"""Build atomic, resumable text and visual cache shards for Stage 4."""

from __future__ import annotations

import argparse
import gc
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from PIL import Image
from torch import nn
from torchvision.transforms import functional as vision_functional
from transformers import AutoTokenizer, Qwen2ForCausalLM

from agrimoe.data import AgriculturalSemantics, ConceptVocabulary, UnifiedAgriSample
from agrimoe.data.stage4_cache import (
    BuildLock,
    atomic_torch_save,
    atomic_write_json,
    read_jsonl_slice,
    sha256_file,
    shard_matches,
    shard_specs,
)

try:
    from scripts.train_stage2_vlm_acceptance import build_visual_tokenizer, encode_samples
except ModuleNotFoundError:
    # Direct ``python scripts/...`` execution exposes sibling scripts without a package prefix.
    from train_stage2_vlm_acceptance import build_visual_tokenizer, encode_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolved-index", type=Path, required=True)
    parser.add_argument("--input-lock", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--max-text-shards", type=int)
    parser.add_argument("--max-visual-shards", type=int)
    return parser.parse_args()


@dataclass(frozen=True)
class SourceSample:
    sample_id: str
    image: UnifiedAgriSample
    semantics: AgriculturalSemantics
    question: str
    answer: str


class QuestionEncoder:
    """Keep Qwen resident while independently committing each text shard."""

    def __init__(self, model_path: Path, device: torch.device) -> None:
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen2ForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        ).to(device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, questions: list[str]) -> torch.Tensor:
        outputs = []
        for start in range(0, len(questions), 16):
            encoded = self.tokenizer(
                questions[start : start + 16],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(self.device)
            embeddings = self.model.get_input_embeddings()(encoded.input_ids)
            mask = encoded.attention_mask.to(embeddings.dtype)[:, :, None]
            pooled = (embeddings * mask).sum(1) / mask.sum(1).clamp_min(1)
            outputs.append(pooled.float().cpu())
        return torch.cat(outputs)

    def close(self) -> None:
        self.model.to("cpu")
        del self.model
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


class ImageResolver:
    """Decode filesystem images and reuse zip handles across a visual build pass."""

    def __init__(self) -> None:
        self.archives: dict[str, zipfile.ZipFile] = {}

    def image(self, record: dict[str, Any]) -> Image.Image:
        container = record.get("image_container")
        if container:
            archive = self.archives.setdefault(container, zipfile.ZipFile(container))
            content = archive.read(record["image_reference"])
            with Image.open(io.BytesIO(content)) as image:
                return image.convert("RGB")
        with Image.open(record["image_reference"]) as image:
            return image.convert("RGB")

    def close(self) -> None:
        for archive in self.archives.values():
            archive.close()
        self.archives.clear()


def rgb_tensor(image: Image.Image) -> torch.Tensor:
    resized = vision_functional.resize(image, [224, 224])
    return vision_functional.pil_to_tensor(resized).float().div_(255.0)


def source_sample(record: dict[str, Any], image: Image.Image) -> SourceSample:
    semantics = AgriculturalSemantics(
        task_id=int(record["task_id"]),
        task_description=record["task"].replace("_", " "),
        crop=tuple(record["crop"]) if record.get("crop") else None,
        disease=tuple(record["disease"]) if record.get("disease") else None,
    )
    unified = UnifiedAgriSample(
        sample_id=record["pair_id"],
        rgb=rgb_tensor(image),
        sensor_id=f"{record['dataset']}-RGB",
        scale_id="stage4-formal-train",
        pair_id=record["pair_id"],
        metadata={"source_dataset": record["dataset"]},
    )
    return SourceSample(
        sample_id=record["sample_id"],
        image=unified,
        semantics=semantics,
        question=record["question"],
        answer=record["answer"],
    )


def initial_state(args: argparse.Namespace, resolved: dict[str, Any]) -> dict[str, Any]:
    return {
        "format_version": 1,
        "scope": "Stage-4 resumable RGB/remote encoded cache",
        "inputs": {
            "resolved_index": str(args.resolved_index),
            "resolved_index_sha256": sha256_file(args.resolved_index),
            "input_lock": str(args.input_lock),
            "input_lock_sha256": sha256_file(args.input_lock),
            "stage1_checkpoint_sha256": sha256_file(args.stage1_checkpoint),
            "dofa_checkpoint_sha256": sha256_file(args.dofa_checkpoint),
            "concept_vocabulary_sha256": sha256_file(args.concept_vocabulary),
        },
        "shard_size": args.shard_size,
        "partition_counts": resolved["counts"],
        "text_shards": {},
        "visual_shards": {},
        "complete": False,
    }


def load_or_create_state(args: argparse.Namespace, resolved: dict[str, Any]) -> dict[str, Any]:
    path = args.output_dir / "build_state.json"
    expected = initial_state(args, resolved)
    if not path.exists():
        atomic_write_json(path, expected)
        return expected
    state = json.loads(path.read_text())
    for key in ("inputs", "shard_size", "partition_counts"):
        if state[key] != expected[key]:
            raise ValueError(f"existing cache state has different {key}")
    return state


def all_specs(resolved: dict[str, Any], shard_size: int) -> list[tuple[Path, Any]]:
    output = []
    for partition, item in sorted(resolved["partitions"].items()):
        source_path = Path(item["path"])
        output.extend(
            (source_path, spec)
            for spec in shard_specs(partition, item["record_count"], shard_size)
        )
    return output


def pending_specs(
    specs: list[tuple[Path, Any]], output_dir: Path, state: dict[str, Any], kind: str
) -> list[tuple[Path, Any]]:
    pending = []
    state_key = f"{kind}_shards"
    for source_path, spec in specs:
        path = output_dir / kind / f"{spec.name}.pt"
        expected_sha = state[state_key].get(spec.name, {}).get("sha256")
        if shard_matches(path, expected_sha):
            continue
        if path.exists() or expected_sha is not None:
            raise ValueError(f"{kind} shard integrity mismatch: {spec.name}")
        pending.append((source_path, spec))
    return pending


def commit_state(args: argparse.Namespace, state: dict[str, Any]) -> None:
    atomic_write_json(args.output_dir / "build_state.json", state)


def build_text_shards(
    args: argparse.Namespace,
    state: dict[str, Any],
    specs: list[tuple[Path, Any]],
    device: torch.device,
) -> None:
    pending = pending_specs(specs, args.output_dir, state, "text")
    if args.max_text_shards is not None:
        pending = pending[: args.max_text_shards]
    if not pending:
        return
    encoder = QuestionEncoder(args.qwen_model, device)
    try:
        for source_path, spec in pending:
            records = read_jsonl_slice(source_path, spec.start, spec.stop)
            embeddings = encoder.encode([record["question"] for record in records])
            if embeddings.shape[0] != len(records) or not torch.isfinite(embeddings).all():
                raise ValueError(f"invalid question embeddings: {spec.name}")
            path = args.output_dir / "text" / f"{spec.name}.pt"
            atomic_torch_save(
                path,
                {
                    "format_version": 1,
                    "partition": spec.partition,
                    "start": spec.start,
                    "stop": spec.stop,
                    "question_ids": [record["question_id"] for record in records],
                    "embeddings": embeddings,
                },
            )
            state["text_shards"][spec.name] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "record_count": len(records),
            }
            commit_state(args, state)
    finally:
        encoder.close()


def build_visual_shards(
    args: argparse.Namespace,
    state: dict[str, Any],
    specs: list[tuple[Path, Any]],
    device: torch.device,
) -> None:
    # Visual shards may only consume text shards already committed and hash-verified.
    eligible = []
    for source_path, spec in specs:
        text_path = args.output_dir / "text" / f"{spec.name}.pt"
        text_sha = state["text_shards"].get(spec.name, {}).get("sha256")
        if shard_matches(text_path, text_sha):
            eligible.append((source_path, spec))
    pending = pending_specs(eligible, args.output_dir, state, "visual")
    if args.max_visual_shards is not None:
        pending = pending[: args.max_visual_shards]
    if not pending:
        return
    tokenizer_args = SimpleNamespace(
        stage1_checkpoint=args.stage1_checkpoint,
        dofa_checkpoint=args.dofa_checkpoint,
        dofa_source_root=args.dofa_source_root,
    )
    visual_tokenizer: nn.Module = build_visual_tokenizer(tokenizer_args, device)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    resolver = ImageResolver()
    try:
        for source_path, spec in pending:
            records = read_jsonl_slice(source_path, spec.start, spec.stop)
            text_path = args.output_dir / "text" / f"{spec.name}.pt"
            text = torch.load(text_path, map_location="cpu", weights_only=False)
            if text["question_ids"] != [record["question_id"] for record in records]:
                raise ValueError(f"text/source alignment mismatch: {spec.name}")
            sources = [source_sample(record, resolver.image(record)) for record in records]
            for source in sources:
                vocabulary.encode(source.semantics)
            samples = encode_samples(sources, visual_tokenizer, text["embeddings"], device)
            if len(samples) != len(records) or any(
                not torch.isfinite(sample.stage2.visual_tokens).all() for sample in samples
            ):
                raise ValueError(f"invalid visual tokens: {spec.name}")
            path = args.output_dir / "visual" / f"{spec.name}.pt"
            atomic_torch_save(
                path,
                {
                    "format_version": 1,
                    "partition": spec.partition,
                    "start": spec.start,
                    "stop": spec.stop,
                    "question_ids": [record["question_id"] for record in records],
                    "datasets": [record["dataset"] for record in records],
                    "task_ids": [record["task_id"] for record in records],
                    "samples": samples,
                    "text_shard_sha256": state["text_shards"][spec.name]["sha256"],
                },
            )
            state["visual_shards"][spec.name] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "record_count": len(records),
            }
            commit_state(args, state)
    finally:
        resolver.close()
        visual_tokenizer.to("cpu")
        del visual_tokenizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    resolved = json.loads(args.resolved_index.read_text())
    input_lock = json.loads(args.input_lock.read_text())
    if not resolved["passed"] or not input_lock["passed"]:
        raise ValueError("frozen Stage-4 inputs have not passed")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with BuildLock(args.output_dir / "build.lock"):
        state = load_or_create_state(args, resolved)
        specs = all_specs(resolved, args.shard_size)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        build_text_shards(args, state, specs, device)
        build_visual_shards(args, state, specs, device)
        state["complete"] = len(state["visual_shards"]) == len(specs)
        state["expected_shard_count"] = len(specs)
        commit_state(args, state)
    print(
        json.dumps(
            {
                "text_shards": len(state["text_shards"]),
                "visual_shards": len(state["visual_shards"]),
                "expected_shards": len(specs),
                "complete": state["complete"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
