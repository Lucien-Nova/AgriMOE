#!/usr/bin/env python3
"""Run a real-image Qwen2.5-VL-7B native/zero-bridge identity smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from agrimoe.models.moe.qwen25_vl_bridge import (
    AgriculturalBridgeContext,
    AgriculturalBridgeMoE,
    AgriculturalBridgeMoEConfig,
    install_qwen25_vl_patch_merger_bridge,
    qwen25_vl_merged_token_sample_ids,
)


DEFAULT_MODEL = Path(
    "/home/remote/lichen/code/AgriMoE/models/Qwen2.5-VL-7B-Instruct"
)
DEFAULT_IMAGE = Path(
    "/home/remote/lichen/code/AgriMoE/datasets/CDDM/CDDM-images/images/"
    "Tomato,Leaf Mold/plant_34463.jpg"
)
DEFAULT_OUTPUT = Path(
    "/home/remote/lichen/code/AgriMoE/AgriMoE/outputs/"
    "qwen25_vl7b_bridge_identity_smoke_20260920_v1/result.json"
)
SYSTEM_PROMPT = "Use the visual evidence and answer concisely."
QUESTION = "Identify the crop and describe any visible disease symptoms."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260920)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parameter_versions(model: torch.nn.Module) -> dict[str, int]:
    return {name: int(parameter._version) for name, parameter in model.named_parameters()}


def build_inputs(
    processor: Any, image_path: Path, device: torch.device
) -> tuple[dict[str, torch.Tensor], str]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": QUESTION},
            ],
        },
    ]
    with Image.open(image_path) as source:
        image = source.convert("RGB").copy()
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    return {name: value.to(device) for name, value in inputs.items()}, text


def generate(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    *,
    max_new_tokens: int,
    seed: int,
) -> torch.Tensor:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model.model.rope_deltas = None
    with torch.inference_mode():
        return model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            num_beams=1,
            repetition_penalty=1.0,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    model_dir = args.model_dir.resolve()
    image_path = args.image.resolve()
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite smoke result: {output_path}")
    if not model_dir.is_dir() or not image_path.is_file():
        raise FileNotFoundError("model directory or smoke image is missing")
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("Qwen2.5-VL-7B bridge smoke requires CUDA")

    device = torch.device(args.device)
    # Detached launchers may not initialize the selected CUDA context before memory APIs.
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    processor = AutoProcessor.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=False,
        min_pixels=224 * 224,
        max_pixels=448 * 448,
        use_fast=False,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.requires_grad_(False).eval()
    model.config.use_cache = True

    bridge = AgriculturalBridgeMoE(AgriculturalBridgeMoEConfig()).to(
        device=device, dtype=torch.bfloat16
    )
    wrapper = install_qwen25_vl_patch_merger_bridge(model, bridge)
    inputs, rendered_prompt = build_inputs(processor, image_path, device)
    versions_before = parameter_versions(model)
    native_ids = generate(
        model, inputs, max_new_tokens=args.max_new_tokens, seed=args.seed
    )

    image_grid = inputs.get("image_grid_thw")
    if image_grid is None or image_grid.shape[0] != 1:
        raise RuntimeError("identity smoke expected one processed image grid")
    token_sample_ids = qwen25_vl_merged_token_sample_ids(
        image_grid,
        torch.zeros(image_grid.shape[0], dtype=torch.long, device=device),
        spatial_merge_size=int(model.config.vision_config.spatial_merge_size),
    )
    context = AgriculturalBridgeContext(
        token_sample_ids=token_sample_ids,
        agricultural_queries=torch.zeros(
            (1, 4, bridge.config.agricultural_dim),
            dtype=torch.bfloat16,
            device=device,
        ),
        agricultural_mask=torch.ones((1, 4), dtype=torch.bool, device=device),
        semantic_condition=torch.zeros(
            (1, bridge.config.condition_dim), dtype=torch.bfloat16, device=device
        ),
        answer_mode_ids=torch.zeros((1,), dtype=torch.long, device=device),
    )
    with wrapper.route(context):
        bridge_ids = generate(
            model, inputs, max_new_tokens=args.max_new_tokens, seed=args.seed
        )
    versions_after = parameter_versions(model)

    input_length = int(inputs["input_ids"].shape[1])
    native_continuation = native_ids[:, input_length:]
    bridge_continuation = bridge_ids[:, input_length:]
    native_text = processor.batch_decode(
        native_continuation, skip_special_tokens=True
    )[0].strip()
    bridge_text = processor.batch_decode(
        bridge_continuation, skip_special_tokens=True
    )[0].strip()
    exact_tokens = torch.equal(native_ids, bridge_ids)
    parameters_unchanged = versions_before == versions_after
    if not exact_tokens or not parameters_unchanged:
        raise RuntimeError("zero-initialized bridge changed native generation or parameters")

    result = {
        "format_version": 1,
        "status": "QWEN25_VL7B_ZERO_BRIDGE_IDENTITY_SMOKE_PASSED",
        "model": {
            "path": str(model_dir),
            "config_sha256": sha256_file(model_dir / "config.json"),
            "architecture": model.config.architectures[0],
            "text_hidden_size": int(model.config.hidden_size),
            "decoder_layers": int(model.config.num_hidden_layers),
            "vision_hidden_size": int(model.config.vision_config.hidden_size),
            "vision_output_size": int(model.config.vision_config.out_hidden_size),
        },
        "input": {
            "partition": "train",
            "dataset": "CDDM",
            "image": str(image_path),
            "image_sha256": sha256_file(image_path),
            "question": QUESTION,
            "rendered_prompt_sha256": hashlib.sha256(
                rendered_prompt.encode()
            ).hexdigest(),
            "image_grid_thw": image_grid.cpu().tolist(),
            "merged_visual_token_count": int(token_sample_ids.numel()),
        },
        "identity": {
            "generated_token_ids_equal": exact_tokens,
            "native_text": native_text,
            "zero_bridge_text": bridge_text,
            "parameters_unchanged": parameters_unchanged,
            "parameter_updates": 0,
        },
        "bridge": {
            "num_experts": bridge.config.num_experts,
            "top_k": bridge.config.top_k,
            "expert_rank": bridge.config.expert_rank,
            "bridge_dim": bridge.config.bridge_dim,
            "output_projection_nonzero": int(
                torch.count_nonzero(bridge.output_projection.weight).item()
            ),
            "routing_diagnostics_available": wrapper.last_diagnostics is not None,
        },
        "runtime": {
            "device": str(device),
            "dtype": "bfloat16",
            "max_new_tokens": args.max_new_tokens,
            "peak_cuda_memory_mib": torch.cuda.max_memory_allocated(device)
            / 1024**2,
        },
        "policy_audit": {
            "train_image_forwards": 2,
            "development_forwards": 0,
            "retained_or_test_forwards": 0,
            "parameter_updates": 0,
        },
    }
    write_json(output_path, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
