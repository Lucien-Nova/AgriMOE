"""Precisely scoped LoRA for native Qwen2.5-VL language layers only."""

from __future__ import annotations

import re
from dataclasses import dataclass

from torch import nn

DECODER_PREFIX = "model.language_model.layers"
ATTENTION = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
FEED_FORWARD = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


@dataclass(frozen=True)
class NativeDecoderLoRAConfig:
    rank: int = 64
    alpha: int = 128
    dropout: float = 0.0
    include_ffn: bool = True

    def __post_init__(self):
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank <= 0:
            raise ValueError("LoRA rank must be a positive integer")
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, int) or self.alpha <= 0:
            raise ValueError("LoRA alpha must be a positive integer")
        if not 0 <= self.dropout < 1:
            raise ValueError("LoRA dropout must be in [0,1)")
        if not isinstance(self.include_ffn, bool):
            raise ValueError("include_ffn must be an explicit boolean")

    @property
    def targets(self):
        return ATTENTION + FEED_FORWARD if self.include_ffn else ATTENTION

    @property
    def pattern(self):
        return (
            "^"
            + re.escape(DECODER_PREFIX)
            + r"\.\d+\.(?:"
            + "|".join(re.escape(n) for n in self.targets)
            + ")$"
        )


def audit_targets(model: nn.Module, config: NativeDecoderLoRAConfig) -> dict:
    pattern = re.compile(config.pattern)
    selected = [
        (name, module)
        for name, module in model.named_modules()
        if pattern.fullmatch(name) and isinstance(module, nn.Linear)
    ]
    decoder = model.get_submodule(DECODER_PREFIX)
    if not isinstance(decoder, nn.ModuleList) or not decoder:
        raise ValueError("Native language decoder topology is unsupported")
    expected = {
        f"{DECODER_PREFIX}.{i}.{suffix}" for i in range(len(decoder)) for suffix in config.targets
    }
    observed = {name for name, _ in selected}
    if observed != expected:
        raise ValueError(
            f"LoRA target mismatch: missing={sorted(expected - observed)[:3]}, "
            f"extra={sorted(observed - expected)[:3]}"
        )
    if any(".visual." in name for name in observed):
        raise RuntimeError("LoRA target list crosses into native vision")
    return {
        "target_pattern": config.pattern,
        "target_count": len(selected),
        "decoder_layer_count": len(decoder),
        "target_names": sorted(observed),
        "expected_trainable_parameters": sum(
            config.rank * (m.in_features + m.out_features) for _, m in selected
        ),
        "native_vision_target_count": 0,
    }


def install_decoder_lora(model: nn.Module, config: NativeDecoderLoRAConfig):
    from peft import LoraConfig, TaskType, get_peft_model

    audit = audit_targets(model, config)
    model.requires_grad_(False)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.rank,
            lora_alpha=config.alpha,
            lora_dropout=config.dropout,
            target_modules=config.pattern,
            bias="none",
        ),
    )
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name or ".visual." in name for name, _ in trainable):
        raise RuntimeError("Native LoRA optimizer scope is not language-only")
    count = sum(p.numel() for _, p in trainable)
    if count != audit["expected_trainable_parameters"]:
        raise RuntimeError(
            f"LoRA parameter count changed: {count} "
            f"vs expected {audit['expected_trainable_parameters']}"
        )
    return model, {
        **audit,
        "trainable_parameter_count": count,
        "visual_parameters_frozen": all(
            not p.requires_grad for n, p in model.named_parameters() if ".visual." in n
        ),
    }
