"""Verify GeoChat-family effective weights after the existing compatibility loader."""

from __future__ import annotations

import json
import math
from pathlib import Path


def interpolate_positions(weight, side: int):
    import torch
    from torch.nn.functional import interpolate

    source_side = math.isqrt(weight.shape[0] - 1)
    if source_side * source_side != weight.shape[0] - 1:
        raise ValueError("CLIP position grid is not square")
    grid = weight[1:].T.reshape(1, weight.shape[1], source_side, source_side)
    result = interpolate(grid, size=side, mode="bicubic", align_corners=True)
    return torch.cat([weight[:1], result.reshape(weight.shape[1], side * side).T])


def checkpoint_state(path: Path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as error:
        if "mmap can only be used" not in str(error):
            raise
        return torch.load(path, map_location="cpu", weights_only=True)


def require_equal(actual, expected, name: str) -> None:
    import torch

    if actual.shape != expected.shape or not torch.equal(
        actual.detach().cpu(), expected.to(dtype=actual.dtype)
    ):
        raise ValueError(f"Native effective checkpoint tensor mismatch: {name}")


def restore_legacy_rotary_buffers(adapter, specification):
    """Load checkpoint RoPE state that modern Transformers otherwise silently regenerates."""
    import torch

    root = Path(specification["path"])
    index = json.loads((root / "pytorch_model.bin.index.json").read_text())["weight_map"]
    names = {name for name in index if name.endswith(".self_attn.rotary_emb.inv_freq")}
    if not names:
        return {"status": "NO_LEGACY_ROTARY_BUFFERS", "parameter_updates": 0}
    config = adapter.model.config
    expected = {f"model.layers.{i}.self_attn.rotary_emb.inv_freq"
                for i in range(config.num_hidden_layers)}
    if names != expected or config.rope_scaling is not None:
        raise ValueError("Legacy RoPE restoration requires complete ordinary per-layer buffers")
    saved = {}
    for shard in sorted({index[name] for name in names}):
        state = checkpoint_state(root / shard)
        saved.update({name: state[name].clone() for name in names if index[name] == shard})
    value = saved[sorted(names)[0]]
    if (not value.is_floating_point() or not torch.isfinite(value).all() or not (value > 0).all()
            or any(not torch.equal(value, other) for other in saved.values())):
        raise ValueError("Legacy layers do not share one valid RoPE frequency vector")
    rotary = adapter.model.get_submodule("model.rotary_emb")
    if (getattr(rotary, "rope_type", "default") != "default"
            or rotary.inv_freq.shape != value.shape):
        raise ValueError("Modern rotary module is incompatible with stored legacy state")
    before = float((rotary.inv_freq.detach().cpu().float() - value.float()).abs().max())
    restored = value.detach().to(device=rotary.inv_freq.device)
    rotary.register_buffer("inv_freq", restored, persistent=False)
    rotary.original_inv_freq = restored
    return {"status": "LEGACY_ROTARY_CHECKPOINT_BUFFERS_RESTORED",
            "layer_buffer_count": len(names), "max_abs_before_restore": before,
            "stored_dtype": str(value.dtype), "parameter_updates": 0}


def audit_geochat_load(adapter, specification):
    model_root = Path(specification["path"])
    index = json.loads((model_root / "pytorch_model.bin.index.json").read_text())["weight_map"]
    actual = adapter.model.state_dict()
    vision_prefix = "model.vision_tower."
    expected_names = {name for name in actual if not name.startswith(vision_prefix)}
    found = set()
    rotary_buffers = set()
    buffers = dict(adapter.model.named_buffers())
    for shard in sorted(set(index.values())):
        source = checkpoint_state(model_root / shard)
        for name, value in source.items():
            if name.startswith(vision_prefix):
                continue
            if name not in actual and name.endswith(".self_attn.rotary_emb.inv_freq"):
                runtime_name = name if name in buffers else "model.rotary_emb.inv_freq"
                if runtime_name not in buffers or name in rotary_buffers:
                    raise ValueError(f"Legacy RoPE buffer has no runtime counterpart: {name}")
                # Modern Llama regenerates this non-persistent buffer; compare at saved precision.
                require_equal(value, buffers[runtime_name].detach().cpu(), name)
                rotary_buffers.add(name)
                continue
            if name not in expected_names or name in found:
                raise ValueError(f"Native checkpoint contains unexpected/duplicate tensor: {name}")
            require_equal(actual[name], value, name)
            found.add(name)
        del source
    if found != expected_names:
        raise ValueError("Native language/projector checkpoint coverage is incomplete")

    # The upstream builder reloads the CLIP tower after merged checkpoint loading.
    tower = adapter.model.get_vision_tower().vision_tower.state_dict()
    clip = checkpoint_state(Path(specification["vision_tower_path"]) / "pytorch_model.bin")
    for name, value in tower.items():
        if name not in clip:
            raise ValueError(f"Native CLIP tensor absent from registered base: {name}")
        expected = clip[name]
        if name.endswith("position_embedding.weight"):
            expected = interpolate_positions(expected.float(), 36)
        elif name.endswith("position_ids"):
            import torch

            expected = torch.arange(1297).expand(1, -1)
        require_equal(value, expected, f"CLIP::{name}")
    return {
        "status": "PASS", "language_projector_tensor_count": len(found),
        "verified_legacy_rotary_buffer_count": len(rotary_buffers),
        "clip_tensor_count": len(tower),
        "position_policy": "bicubic align_corners=True 24x24 to 36x36",
        "visual_initialization": "registered CLIP reloaded and interpolated by native builder",
        "parameter_updates": 0,
    }
