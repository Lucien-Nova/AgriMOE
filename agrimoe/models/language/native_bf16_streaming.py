"""BF16 parameter-preserving CPU weight storage with GPU-only layer execution."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace


def streaming_device_map(model):
    """Retain the first vision parameter on GPU for generation device discovery."""
    prefix = "base_model.model." if hasattr(model, "peft_config") else ""
    suffixes = {
        "model.visual.patch_embed": "cuda:0",
        "model.visual.rotary_pos_emb": "cuda:0",
        "model.visual.blocks": "cpu",
        "model.visual.merger": "cpu",
        "model.language_model": "cpu",
        "lm_head": "cpu",
    }
    mapping = {prefix + name: device for name, device in suffixes.items()}
    for path in mapping:
        model.get_submodule(path)
    for name, _ in list(model.named_parameters()) + list(model.named_buffers()):
        if not any(name == p or name.startswith(p + ".") for p in mapping):
            raise ValueError(f"Unmapped native streaming parameter: {name}")
    return mapping


def load_native_bf16_streaming(model_root: Path, adapter_path: Path | None = None):
    import torch
    from accelerate import dispatch_model
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        model_root,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=False,
        min_pixels=224 * 224,
        max_pixels=224 * 224,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_root,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.requires_grad_(False).eval()
    model.config.use_cache = True
    mapping = streaming_device_map(model)
    model = dispatch_model(
        model, device_map=mapping, main_device="cuda:0", offload_buffers=True, force_hooks=True
    )
    if str(model.device) != "cuda:0":
        raise RuntimeError(f"Generation device is not sole GPU4 logical cuda0: {model.device}")
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Streaming model is not frozen")
    # Accelerate executes CPU-stored weights on main cuda0. The map describes
    # storage, not a second compute device, and introduces no quantization.
    return SimpleNamespace(
        processor=processor,
        model=model,
        device=torch.device("cuda:0"),
        storage_device_map=mapping,
        execution_device="cuda:0",
    )
