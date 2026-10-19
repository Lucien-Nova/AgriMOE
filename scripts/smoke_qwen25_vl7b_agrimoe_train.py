#!/usr/bin/env python3
"""Run one Train-only AgriMoE update and a post-update gradient audit."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from agrimoe.data import (
    ConceptVocabulary,
    MultimodalCollator,
    SemanticCollator,
    Stage2BOnlineDataset,
)
from agrimoe.models.backbones import DOFABackboneAdapter
from agrimoe.models.encoders import WavelengthAwareBandTokenizer
from agrimoe.models.fusion import DOFAStage1VisualTokenizer
from agrimoe.models.language import (
    Qwen25VLAgriMoE,
    Qwen25VLAgriMoEBatch,
    answer_mode_id,
)
from agrimoe.models.moe import AgriculturalBridgeMoE, AgriculturalBridgeMoEConfig
from agrimoe.models.query_former import Stage2QueryModel, Stage2TrainingModel
from scripts.migrate_w35_query_to_qwen25_vl7b import build_query_model, sha256_file

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DEFAULT_QWEN = WORKSPACE / "models/Qwen2.5-VL-7B-Instruct"
DEFAULT_DOFA = WORKSPACE / "DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth"
DEFAULT_DOFA_SOURCE = WORKSPACE / "DOFA"
DEFAULT_STAGE1 = (
    ROOT / "outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt"
)
DEFAULT_METADATA = ROOT / "outputs/cache/stage2b_online_metadata_v1.pt"
DEFAULT_VOCABULARY = ROOT / "configs/concepts/agri_vqa_unified_v1.json"
DEFAULT_QUERY_CONFIG = ROOT / "configs/stage2/full_fused_text_query.json"
DEFAULT_QUERY_CHECKPOINT = (
    ROOT / "outputs/qwen25_vl7b_query_migration_20260920_v1/query_model_migrated.pt"
)
DEFAULT_OUTPUT = ROOT / "outputs/qwen25_vl7b_agrimoe_train_smoke_20260920_v1"

EXPECTED_IDENTITIES = {
    "qwen_config": "77d9ec7321cc572e3579e2c84799c9cadaded63c49ce93b101733349fc330c43",
    "dofa": "4720985e42b918ac0307009eb06121a3435d9bbce6fd95446f84824a538165b1",
    "stage1": "f2ffa5f75ece3be8ada5924fd028c4c952aea1f6c71a36e0edb232fd2194625f",
    "metadata": "d6a79363b47cd244432efcec16591e1067ba0dace9d0be6db05fc0e5968b0852",
    "query_config": "7c856910b47730a6e8b4f265c66638bd309aadd3473ac2c6a73fc80c933dfe3d",
    "query_checkpoint": "46a01cb65c840f3b01e06d63111ba3b6a10ac0e48a708184e10800ecb30593ac",
}
SEED = 20260920
SYSTEM_PROMPT = (
    "You are an agricultural visual assistant. Use the image evidence and answer "
    "the question concisely."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--qwen-model", type=Path, default=DEFAULT_QWEN)
    parser.add_argument("--dofa-checkpoint", type=Path, default=DEFAULT_DOFA)
    parser.add_argument("--dofa-source-root", type=Path, default=DEFAULT_DOFA_SOURCE)
    parser.add_argument("--stage1-checkpoint", type=Path, default=DEFAULT_STAGE1)
    parser.add_argument("--metadata-cache", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--concept-vocabulary", type=Path, default=DEFAULT_VOCABULARY)
    parser.add_argument("--query-config", type=Path, default=DEFAULT_QUERY_CONFIG)
    parser.add_argument("--query-checkpoint", type=Path, default=DEFAULT_QUERY_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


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


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False


def load_train_record(metadata_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = torch.load(metadata_path, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1:
        raise ValueError("unsupported Stage 2B metadata format")
    records = payload.get("train")
    if not isinstance(records, list) or not records:
        raise ValueError("Stage 2B metadata contains no Train records")
    record = next(
        row
        for row in records
        if row.get("dataset") == "CDDM" and row.get("split") == "train"
    )
    image_path = Path(record["image_path"]).resolve()
    if sha256_file(image_path) != record["image_sha256"]:
        raise ValueError("Train image SHA-256 differs from audited metadata")
    return record, {
        "format_version": int(payload["format_version"]),
        "source_stage2a_cache_sha256": payload["source_stage2a_cache_sha256"],
        "partition": "train",
        "development_records_read": 0,
        "test_records_read": 0,
    }


def build_visual_tokenizer(
    dofa_checkpoint: Path,
    dofa_source_root: Path,
    stage1_checkpoint: Path,
) -> DOFAStage1VisualTokenizer:
    visual_encoder = DOFABackboneAdapter(
        str(dofa_checkpoint),
        source_root=str(dofa_source_root),
        image_size=224,
        frozen=True,
    )
    tokenizer = DOFAStage1VisualTokenizer(
        visual_encoder,
        WavelengthAwareBandTokenizer(256),
        nn.Sequential(
            nn.LayerNorm(visual_encoder.feature_dim),
            nn.Linear(visual_encoder.feature_dim, 256),
        ),
        feature_dim=256,
        freeze=True,
    )
    tokenizer.load_stage1_checkpoint(stage1_checkpoint)
    return tokenizer


def load_query_model(
    query_config: Path,
    qwen_config: Path,
    query_checkpoint: Path,
) -> Stage2QueryModel:
    model = build_query_model(query_config, qwen_config)
    payload = torch.load(query_checkpoint, map_location="cpu", weights_only=True)
    if (
        payload.get("format_version") != 1
        or payload.get("source_checkpoint_sha256")
        != "02d0297401f3a3a5158adcfd6ec81d89010b95aa60b2a6a0182d8e1469974b01"
        or payload.get("architecture", {}).get("text_embedding_dim") != 3584
    ):
        raise ValueError("migrated Query-Former checkpoint identity differs")
    model.load_state_dict(payload["model_state"], strict=True)
    model.set_concept_conditioning(False)
    return model


def qwen_training_inputs(
    processor: Any,
    image: Image.Image,
    question: str,
    answer: str,
    *,
    max_sequence_tokens: int | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, int]]:
    prompt_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question},
            ],
        },
    ]
    full_messages = [
        *prompt_messages,
        {"role": "assistant", "content": answer},
    ]
    prompt_text = processor.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    full_text = processor.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )
    processor_kwargs: dict[str, Any] = {"return_tensors": "pt"}
    if max_sequence_tokens is not None:
        if max_sequence_tokens <= 0:
            raise ValueError("max_sequence_tokens must be positive")
        processor_kwargs.update(
            {"truncation": True, "max_length": max_sequence_tokens}
        )
    prompt = processor(text=[prompt_text], images=[image], **processor_kwargs)
    full = processor(text=[full_text], images=[image], **processor_kwargs)
    prompt_length = int(prompt["input_ids"].shape[1])
    if not torch.equal(
        prompt["input_ids"], full["input_ids"][:, :prompt_length]
    ):
        raise RuntimeError("Qwen answer template does not preserve the prompt prefix")
    labels = full["input_ids"].clone()
    labels[:, :prompt_length] = -100
    if "attention_mask" in full:
        labels = labels.masked_fill(full["attention_mask"] == 0, -100)
    if not labels.ne(-100).any():
        raise RuntimeError("Qwen training template produced no answer labels")
    question_tokens = processor.tokenizer(
        [question],
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
    )
    return (
        {name: value for name, value in full.items()},
        labels,
        question_tokens["input_ids"],
        {
            "prompt_tokens": prompt_length,
            "sequence_tokens": int(full["input_ids"].shape[1]),
            "answer_tokens": int(labels.ne(-100).sum()),
        },
    )


def build_batch(
    record: dict[str, Any],
    vocabulary: ConceptVocabulary,
    processor: Any,
) -> tuple[Qwen25VLAgriMoEBatch, dict[str, int]]:
    sample = Stage2BOnlineDataset(
        [record], image_size=224, verify_image_sha256=True
    )[0]
    agricultural_images = MultimodalCollator(variable_bands="pad")([sample.image])
    semantics = SemanticCollator(vocabulary)([sample.semantics])
    with Image.open(record["image_path"]) as source:
        qwen_image = source.convert("RGB").copy()
    qwen_inputs, labels, question_ids, token_counts = qwen_training_inputs(
        processor,
        qwen_image,
        sample.question,
        sample.answer,
    )
    question_mask = torch.ones_like(question_ids, dtype=torch.bool)
    image_grid = qwen_inputs["image_grid_thw"]
    return (
        Qwen25VLAgriMoEBatch(
            agricultural_images=agricultural_images,
            semantics=semantics,
            qwen_inputs=qwen_inputs,
            question_input_ids=question_ids,
            question_attention_mask=question_mask,
            image_sample_ids=torch.zeros(
                image_grid.shape[0], dtype=torch.long
            ),
            answer_mode_ids=torch.tensor(
                [answer_mode_id("generation")], dtype=torch.long
            ),
            labels=labels,
        ),
        token_counts,
    )


def parameter_versions(parameters: list[tuple[str, nn.Parameter]]) -> dict[str, int]:
    return {name: int(parameter._version) for name, parameter in parameters}


def gradient_norm(parameter: nn.Parameter | None) -> float:
    if parameter is None or parameter.grad is None:
        return 0.0
    return float(parameter.grad.detach().float().norm().cpu())


def gradient_report(model: Qwen25VLAgriMoE) -> dict[str, Any]:
    query = model.query_model
    active = sorted(
        set(model.patch_merger.last_diagnostics.top_indices.flatten().tolist())
    )
    expert_norms = {
        str(index): sum(
            gradient_norm(parameter)
            for parameter in model.bridge.experts[index].parameters()
        )
        for index in active
    }
    return {
        "text_projection": gradient_norm(query.text_projection.weight),
        "r2s_text_projection": gradient_norm(
            query.r2s_question_queries.text_projection.weight
        ),
        "query_former": sum(
            gradient_norm(parameter) for parameter in query.query_former.parameters()
        ),
        "bridge_output_projection": gradient_norm(
            model.bridge.output_projection.weight
        ),
        "active_experts": expert_norms,
        "active_expert_ids": active,
    }


def assert_positive(values: dict[str, float], label: str) -> None:
    failed = [name for name, value in values.items() if not value > 0]
    if failed:
        raise RuntimeError(f"{label} lacks positive gradients: {failed}")


def atomic_save_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def atomic_save_torch(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("AgriMoE Train-only smoke requires CUDA")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    set_seed()
    torch.cuda.reset_peak_memory_stats(device)

    qwen_root = args.qwen_model.expanduser().resolve()
    qwen_config = checked(
        qwen_root / "config.json", EXPECTED_IDENTITIES["qwen_config"], "Qwen config"
    )
    dofa = checked(args.dofa_checkpoint, EXPECTED_IDENTITIES["dofa"], "DOFA checkpoint")
    stage1 = checked(
        args.stage1_checkpoint, EXPECTED_IDENTITIES["stage1"], "Stage-1 checkpoint"
    )
    metadata = checked(
        args.metadata_cache, EXPECTED_IDENTITIES["metadata"], "Train metadata"
    )
    query_config = checked(
        args.query_config, EXPECTED_IDENTITIES["query_config"], "query config"
    )
    query_checkpoint = checked(
        args.query_checkpoint,
        EXPECTED_IDENTITIES["query_checkpoint"],
        "migrated Query-Former",
    )
    output_dir = args.output_dir.expanduser().resolve()
    result_path = output_dir / "result.json"
    checkpoint_path = output_dir / "trainable_after_one_update.pt"
    if result_path.exists() or checkpoint_path.exists():
        raise FileExistsError(f"refusing to overwrite Train-only smoke: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    record, boundary = load_train_record(metadata)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    processor = AutoProcessor.from_pretrained(
        qwen_root,
        local_files_only=True,
        trust_remote_code=False,
        min_pixels=224 * 224,
        max_pixels=224 * 224,
        use_fast=False,
    )
    batch, token_counts = build_batch(record, vocabulary, processor)
    visual_tokenizer = build_visual_tokenizer(
        dofa, args.dofa_source_root.resolve(), stage1
    )
    query_model = load_query_model(query_config, qwen_config, query_checkpoint)
    language_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        qwen_root,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    language_model.requires_grad_(False).eval()
    language_model.config.use_cache = False
    bridge = AgriculturalBridgeMoE(AgriculturalBridgeMoEConfig()).to(
        dtype=torch.bfloat16
    )
    model = Qwen25VLAgriMoE(
        visual_tokenizer,
        Stage2TrainingModel(query_model),
        language_model,
        bridge,
        auxiliary_weight=0.2,
        balance_weight=0.01,
    ).to(device)
    model.train()
    model.language_model.eval()
    batch = batch.to(device)

    native_qwen = [
        (name, parameter)
        for name, parameter in model.language_model.named_parameters()
        if ".bridge." not in name
    ]
    stage1_parameters = list(model.visual_tokenizer.named_parameters())
    if any(parameter.requires_grad for _, parameter in native_qwen):
        raise RuntimeError("native Qwen parameters are unexpectedly trainable")
    if any(parameter.requires_grad for _, parameter in stage1_parameters):
        raise RuntimeError("Stage-1 parameters are unexpectedly trainable")
    native_versions = parameter_versions(native_qwen)
    stage1_versions = parameter_versions(stage1_parameters)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("AgriMoE smoke exposes no trainable parameters")
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.0)

    first = model(batch)
    first["loss"].backward()
    first_gradients = gradient_report(model)
    assert_positive(
        {
            "text_projection": first_gradients["text_projection"],
            "r2s_text_projection": first_gradients["r2s_text_projection"],
            "query_former": first_gradients["query_former"],
            "bridge_output_projection": first_gradients[
                "bridge_output_projection"
            ],
        },
        "first backward",
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    second = model(batch)
    second["loss"].backward()
    second_gradients = gradient_report(model)
    assert_positive(second_gradients["active_experts"], "post-update active experts")
    assert_positive(
        {
            "text_projection": second_gradients["text_projection"],
            "query_former": second_gradients["query_former"],
            "bridge_output_projection": second_gradients[
                "bridge_output_projection"
            ],
        },
        "post-update backward",
    )

    native_unchanged = native_versions == parameter_versions(native_qwen)
    stage1_unchanged = stage1_versions == parameter_versions(stage1_parameters)
    if not native_unchanged or not stage1_unchanged:
        raise RuntimeError("frozen native Qwen or Stage-1 parameters changed")
    if model.patch_merger.context is not None:
        raise RuntimeError("Bridge route context leaked after Train forward")

    trainable_state = {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    atomic_save_torch(
        {
            "format_version": 1,
            "scope": "AgriMoE one-update Train-only smoke; not a candidate checkpoint",
            "seed": SEED,
            "optimizer_updates": 1,
            "train_forwards": 2,
            "development_forwards": 0,
            "test_forwards": 0,
            "trainable_state": trainable_state,
        },
        checkpoint_path,
    )
    diagnostics = second["bridge_diagnostics"]
    result = {
        "format_version": 1,
        "status": "QWEN25_VL7B_AGRIMOE_TRAIN_ONLY_SMOKE_PASSED",
        "scope": "one Train update plus one post-update gradient audit",
        "seed": SEED,
        "device": str(device),
        "input": {
            "partition": "train",
            "dataset": record["dataset"],
            "sample_id": record["sample_id"],
            "image_path": record["image_path"],
            "image_sha256": record["image_sha256"],
            "question": record["question"],
            "answer_mode": "generation",
            **token_counts,
        },
        "data_boundary": boundary,
        "identity": {
            "qwen_config_sha256": EXPECTED_IDENTITIES["qwen_config"],
            "dofa_checkpoint_sha256": EXPECTED_IDENTITIES["dofa"],
            "stage1_checkpoint_sha256": EXPECTED_IDENTITIES["stage1"],
            "metadata_sha256": EXPECTED_IDENTITIES["metadata"],
            "query_config_sha256": EXPECTED_IDENTITIES["query_config"],
            "query_checkpoint_sha256": EXPECTED_IDENTITIES["query_checkpoint"],
            "trainable_checkpoint_sha256": sha256_file(checkpoint_path),
        },
        "execution": {
            "train_forwards": 2,
            "backward_passes": 2,
            "optimizer_updates": 1,
            "development_forwards": 0,
            "test_forwards": 0,
            "peak_memory_mib": torch.cuda.max_memory_allocated(device) / (1024**2),
            "trainable_parameter_count": sum(
                parameter.numel() for parameter in trainable
            ),
        },
        "losses": {
            "before_update": {
                "total": float(first["loss"].detach().cpu()),
                "language": float(first["language_loss"].detach().cpu()),
                "stage2": float(first["stage2_loss"].detach().cpu()),
                "bridge_balance": float(
                    first["bridge_balance_loss"].detach().cpu()
                ),
            },
            "post_update_audit": {
                "total": float(second["loss"].detach().cpu()),
                "language": float(second["language_loss"].detach().cpu()),
                "stage2": float(second["stage2_loss"].detach().cpu()),
                "bridge_balance": float(
                    second["bridge_balance_loss"].detach().cpu()
                ),
            },
        },
        "gradients": {
            "first_backward": first_gradients,
            "post_update_backward": second_gradients,
        },
        "routing": {
            "top_indices": diagnostics.top_indices.cpu().tolist(),
            "top_weights": diagnostics.top_weights.cpu().tolist(),
            "expert_load": diagnostics.expert_load.cpu().tolist(),
            "answer_mode_gates": diagnostics.answer_mode_gates.cpu().tolist(),
        },
        "invariants": {
            "concept_conditioning": model.query_model.use_concept_conditioning,
            "native_qwen_parameters_unchanged": native_unchanged,
            "stage1_parameters_unchanged": stage1_unchanged,
            "bridge_context_cleared": model.patch_merger.context is None,
            "native_language_ffn_replacements": 0,
        },
    }
    atomic_save_json(result, result_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
