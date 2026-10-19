"""Reuse the archived pilot CPU-initialized loader, then retain frozen weights on one GPU."""

from __future__ import annotations

from pathlib import Path


def load_native_bf16_resident(model_root: Path, adapter_path: Path | None = None):
    from agrimoe.models.formal_vlm.qwen import Qwen25VLFormalAdapter

    adapter = Qwen25VLFormalAdapter(
        model_root,
        adapter_path=adapter_path,
        device="cuda:0",
        min_pixels=224 * 224,
        max_pixels=224 * 224,
    )
    adapter.model.requires_grad_(False).eval()
    adapter.model.config.use_cache = True
    for name, value in list(adapter.model.named_parameters()) + list(adapter.model.named_buffers()):
        if str(value.device) != "cuda:0":
            raise RuntimeError(f"Nonresident native parameter/buffer: {name}")
    if any(p.requires_grad for p in adapter.model.parameters()):
        raise RuntimeError("Resident adapter is not frozen")
    return adapter
