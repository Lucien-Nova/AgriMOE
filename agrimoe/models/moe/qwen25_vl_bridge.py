"""Sample-routed agricultural residual bridge for Qwen2.5-VL visual tokens."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class AgriculturalBridgeMoEConfig:
    """Dimensions and routing policy for the lightweight visual bridge."""

    hidden_size: int = 3584
    agricultural_dim: int = 256
    bridge_dim: int = 256
    condition_dim: int = 256
    num_answer_modes: int = 7
    num_experts: int = 4
    top_k: int = 2
    expert_rank: int = 16
    num_attention_heads: int = 8
    use_answer_mode_gate: bool = True

    def __post_init__(self) -> None:
        dimensions = (
            self.hidden_size,
            self.agricultural_dim,
            self.bridge_dim,
            self.condition_dim,
            self.num_answer_modes,
            self.num_experts,
            self.top_k,
            self.expert_rank,
            self.num_attention_heads,
        )
        if min(dimensions) <= 0:
            raise ValueError("all AgriculturalBridgeMoEConfig values must be positive")
        if self.top_k > self.num_experts:
            raise ValueError("top_k cannot exceed num_experts")
        if self.bridge_dim % self.num_attention_heads:
            raise ValueError("bridge_dim must be divisible by num_attention_heads")
        if not isinstance(self.use_answer_mode_gate, bool):
            raise TypeError("use_answer_mode_gate must be bool")


@dataclass(frozen=True)
class AgriculturalBridgeContext:
    """Per-forward agricultural and semantic inputs for flattened visual tokens."""

    token_sample_ids: torch.Tensor
    agricultural_queries: torch.Tensor
    agricultural_mask: torch.Tensor
    semantic_condition: torch.Tensor
    answer_mode_ids: torch.Tensor


@dataclass
class AgriculturalBridgeDiagnostics:
    """Detached routing evidence plus differentiable auxiliary terms."""

    probabilities: torch.Tensor
    top_indices: torch.Tensor
    top_weights: torch.Tensor
    expert_load: torch.Tensor
    balance_loss: torch.Tensor
    answer_mode_gates: torch.Tensor


class LowRankBridgeExpert(nn.Module):
    """A small residual expert operating only in the bridge bottleneck."""

    def __init__(self, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.adapter = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, rank, bias=False),
            nn.GELU(),
            nn.Linear(rank, hidden_size, bias=False),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.adapter(hidden_states)


class AgriculturalBridgeMoE(nn.Module):
    """Fuse agricultural queries into native VLM tokens with sample-level Top-K routing."""

    def __init__(self, config: AgriculturalBridgeMoEConfig) -> None:
        super().__init__()
        self.config = config
        self.native_norm = nn.LayerNorm(config.hidden_size)
        self.native_projection = nn.Linear(
            config.hidden_size, config.bridge_dim, bias=False
        )
        self.agricultural_norm = nn.LayerNorm(config.agricultural_dim)
        self.agricultural_projection = nn.Linear(
            config.agricultural_dim, config.bridge_dim, bias=False
        )
        self.cross_attention = nn.MultiheadAttention(
            config.bridge_dim,
            config.num_attention_heads,
            batch_first=True,
        )
        self.fusion_norm = nn.LayerNorm(config.bridge_dim)
        self.condition_norm = nn.LayerNorm(config.condition_dim)
        self.answer_mode_embedding = nn.Embedding(
            config.num_answer_modes, config.bridge_dim
        )
        router_input_dim = config.bridge_dim * 2 + config.condition_dim
        self.router = nn.Sequential(
            nn.LayerNorm(router_input_dim),
            nn.Linear(router_input_dim, config.num_experts),
        )
        self.experts = nn.ModuleList(
            LowRankBridgeExpert(config.bridge_dim, config.expert_rank)
            for _ in range(config.num_experts)
        )
        self.answer_mode_gate_logits = nn.Parameter(
            torch.zeros(config.num_answer_modes)
        )
        self.output_projection = nn.Linear(
            config.bridge_dim, config.hidden_size, bias=False
        )
        nn.init.zeros_(self.output_projection.weight)
        self.last_diagnostics: AgriculturalBridgeDiagnostics | None = None

    def _validate_inputs(
        self,
        native_visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor,
        agricultural_queries: torch.Tensor,
        agricultural_mask: torch.Tensor,
        semantic_condition: torch.Tensor,
        answer_mode_ids: torch.Tensor,
    ) -> None:
        if native_visual_tokens.ndim != 3:
            raise ValueError("native_visual_tokens must have shape [B, N, H]")
        batch_size, _, hidden_size = native_visual_tokens.shape
        if hidden_size != self.config.hidden_size:
            raise ValueError("native visual hidden dimension differs from config")
        if visual_mask.shape != native_visual_tokens.shape[:2]:
            raise ValueError("visual_mask must have shape [B, N]")
        if visual_mask.dtype != torch.bool or not visual_mask.any(dim=1).all():
            raise ValueError("every sample requires at least one valid native visual token")
        expected_queries = (
            batch_size,
            agricultural_queries.shape[1],
            self.config.agricultural_dim,
        )
        if agricultural_queries.shape != expected_queries:
            raise ValueError("agricultural_queries have an invalid shape")
        if agricultural_mask.shape != agricultural_queries.shape[:2]:
            raise ValueError("agricultural_mask must have shape [B, Q]")
        if agricultural_mask.dtype != torch.bool or not agricultural_mask.any(dim=1).all():
            raise ValueError("every sample requires at least one agricultural query")
        if semantic_condition.shape != (batch_size, self.config.condition_dim):
            raise ValueError("semantic_condition must have shape [B, condition_dim]")
        if answer_mode_ids.shape != (batch_size,) or answer_mode_ids.dtype != torch.long:
            raise ValueError("answer_mode_ids must be a torch.long tensor with shape [B]")
        if (answer_mode_ids < 0).any() or (
            answer_mode_ids >= self.config.num_answer_modes
        ).any():
            raise ValueError("answer_mode_ids contain an out-of-range value")

    def forward(
        self,
        native_visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor,
        agricultural_queries: torch.Tensor,
        agricultural_mask: torch.Tensor,
        semantic_condition: torch.Tensor,
        answer_mode_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, AgriculturalBridgeDiagnostics]:
        self._validate_inputs(
            native_visual_tokens,
            visual_mask,
            agricultural_queries,
            agricultural_mask,
            semantic_condition,
            answer_mode_ids,
        )
        bridge_dtype = self.native_norm.weight.dtype
        native = self.native_projection(
            self.native_norm(native_visual_tokens.to(bridge_dtype))
        )
        agricultural = self.agricultural_projection(
            self.agricultural_norm(agricultural_queries.to(bridge_dtype))
        )
        attended, _ = self.cross_attention(
            native,
            agricultural,
            agricultural,
            key_padding_mask=~agricultural_mask,
            need_weights=False,
        )
        fused = self.fusion_norm(native + attended)
        mask = visual_mask[:, :, None].to(fused.dtype)
        pooled = (fused * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        semantic = self.condition_norm(semantic_condition.to(bridge_dtype))
        answer_mode = self.answer_mode_embedding(answer_mode_ids)
        router_logits = self.router(torch.cat((pooled, semantic, answer_mode), dim=-1))
        probabilities = router_logits.float().softmax(dim=-1)
        top_weights, top_indices = probabilities.topk(self.config.top_k, dim=-1)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        routed = torch.zeros_like(fused)
        assignment = torch.zeros_like(probabilities)
        assignment.scatter_(1, top_indices, 1.0)
        for expert_index, expert in enumerate(self.experts):
            expert_weights = torch.where(
                top_indices == expert_index,
                top_weights,
                torch.zeros_like(top_weights),
            ).sum(dim=1)
            active = expert_weights > 0
            if active.any():
                routed[active] = routed[active] + expert(fused[active]) * expert_weights[
                    active, None, None
                ].to(fused.dtype)

        residual = self.output_projection(routed)
        gates = (
            self.answer_mode_gate_logits[answer_mode_ids].sigmoid()
            if self.config.use_answer_mode_gate
            else torch.ones(
                answer_mode_ids.shape[0],
                dtype=residual.dtype,
                device=residual.device,
            )
        )
        residual = residual.to(native_visual_tokens.dtype)
        enhanced = native_visual_tokens + residual * gates[:, None, None].to(residual.dtype)
        enhanced = torch.where(
            visual_mask[:, :, None], enhanced, native_visual_tokens
        )
        expert_load = assignment.mean(dim=0) / float(self.config.top_k)
        mean_probability = probabilities.mean(dim=0)
        balance_loss = self.config.num_experts * (
            expert_load * mean_probability
        ).sum()
        diagnostics = AgriculturalBridgeDiagnostics(
            probabilities=probabilities.detach(),
            top_indices=top_indices.detach(),
            top_weights=top_weights.detach(),
            expert_load=expert_load.detach(),
            balance_loss=balance_loss,
            answer_mode_gates=gates.detach(),
        )
        self.last_diagnostics = diagnostics
        return enhanced, diagnostics


def qwen25_vl_merged_token_sample_ids(
    image_grid_thw: torch.Tensor,
    image_sample_ids: torch.Tensor,
    *,
    spatial_merge_size: int = 2,
) -> torch.Tensor:
    """Map each Qwen2.5-VL merged image token to its batch sample."""

    if image_grid_thw.ndim != 2 or image_grid_thw.shape[1] != 3:
        raise ValueError("image_grid_thw must have shape [num_images, 3]")
    if image_sample_ids.shape != (image_grid_thw.shape[0],):
        raise ValueError("image_sample_ids must contain one entry per image")
    if image_sample_ids.dtype != torch.long:
        raise ValueError("image_sample_ids must use torch.long")
    if spatial_merge_size <= 0:
        raise ValueError("spatial_merge_size must be positive")
    divisor = spatial_merge_size**2
    patch_counts = image_grid_thw.to(torch.long).prod(dim=1)
    if (patch_counts % divisor).any():
        raise ValueError("image grid token count is not divisible by spatial merge area")
    return torch.repeat_interleave(image_sample_ids, patch_counts // divisor)


def agricultural_bridge_context_from_stage2(
    predictions: Mapping[str, torch.Tensor],
    semantic_condition: torch.Tensor,
    answer_mode_ids: torch.Tensor,
    image_grid_thw: torch.Tensor,
    image_sample_ids: torch.Tensor,
    *,
    spatial_merge_size: int = 2,
) -> AgriculturalBridgeContext:
    """Build a Qwen2.5-VL bridge context from real Query-Former outputs.

    ``image_sample_ids`` is explicit because paired inputs may contribute more than one
    native Qwen image grid to the same agricultural sample.
    """

    projected_queries = predictions.get("projected_queries")
    query_mask = predictions.get("query_mask")
    if not isinstance(projected_queries, torch.Tensor):
        raise TypeError("Stage 2 predictions require tensor projected_queries")
    if not isinstance(query_mask, torch.Tensor):
        raise TypeError("Stage 2 predictions require tensor query_mask")
    if projected_queries.ndim != 3:
        raise ValueError("projected_queries must have shape [B, Q, D]")
    batch_size = projected_queries.shape[0]
    if query_mask.shape != projected_queries.shape[:2] or query_mask.dtype != torch.bool:
        raise ValueError("query_mask must be boolean with shape [B, Q]")
    if not query_mask.any(dim=1).all():
        raise ValueError("every sample requires at least one valid projected query")
    if semantic_condition.ndim != 2 or semantic_condition.shape[0] != batch_size:
        raise ValueError("semantic_condition must have shape [B, condition_dim]")
    if answer_mode_ids.shape != (batch_size,) or answer_mode_ids.dtype != torch.long:
        raise ValueError("answer_mode_ids must be torch.long with shape [B]")
    if image_sample_ids.dtype != torch.long:
        raise ValueError("image_sample_ids must use torch.long")
    if image_sample_ids.numel() and (
        (image_sample_ids < 0).any() or (image_sample_ids >= batch_size).any()
    ):
        raise ValueError("image_sample_ids contain an out-of-range sample index")
    token_sample_ids = qwen25_vl_merged_token_sample_ids(
        image_grid_thw,
        image_sample_ids,
        spatial_merge_size=spatial_merge_size,
    )
    return AgriculturalBridgeContext(
        token_sample_ids=token_sample_ids,
        agricultural_queries=projected_queries,
        agricultural_mask=query_mask,
        semantic_condition=semantic_condition,
        answer_mode_ids=answer_mode_ids,
    )


class Qwen25VLPatchMergerBridge(nn.Module):
    """Wrap Qwen2.5-VL's native patch merger without changing its call signature."""

    def __init__(self, native_merger: nn.Module, bridge: AgriculturalBridgeMoE) -> None:
        super().__init__()
        self.native_merger = native_merger
        self.bridge = bridge
        self.context: AgriculturalBridgeContext | None = None
        self.last_diagnostics: AgriculturalBridgeDiagnostics | None = None

    @contextmanager
    def route(self, context: AgriculturalBridgeContext) -> Iterator[None]:
        if self.context is not None:
            raise RuntimeError("Qwen25VLPatchMergerBridge context is already active")
        self.context = context
        try:
            yield
        finally:
            self.context = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        native = self.native_merger(hidden_states)
        if self.context is None:
            self.last_diagnostics = None
            return native
        context = self.context
        token_sample_ids = context.token_sample_ids.to(native.device)
        if token_sample_ids.shape != (native.shape[0],):
            raise ValueError("token_sample_ids do not align with native merged tokens")
        batch_size = context.agricultural_queries.shape[0]
        if (token_sample_ids < 0).any() or (token_sample_ids >= batch_size).any():
            raise ValueError("token_sample_ids contain an out-of-range sample index")
        counts = torch.bincount(token_sample_ids, minlength=batch_size)
        if (counts == 0).any():
            raise ValueError("every sample requires native visual tokens")
        maximum = int(counts.max().item())
        padded = native.new_zeros((batch_size, maximum, native.shape[-1]))
        visual_mask = torch.zeros(
            (batch_size, maximum), dtype=torch.bool, device=native.device
        )
        positions: list[torch.Tensor] = []
        for sample_index in range(batch_size):
            selected = (token_sample_ids == sample_index).nonzero(as_tuple=False).flatten()
            positions.append(selected)
            padded[sample_index, : len(selected)] = native[selected]
            visual_mask[sample_index, : len(selected)] = True
        enhanced, diagnostics = self.bridge(
            padded,
            visual_mask,
            context.agricultural_queries.to(native.device),
            context.agricultural_mask.to(native.device),
            context.semantic_condition.to(native.device),
            context.answer_mode_ids.to(native.device),
        )
        output = native.clone()
        for sample_index, selected in enumerate(positions):
            output[selected] = enhanced[sample_index, : len(selected)]
        self.last_diagnostics = diagnostics
        return output


def qwen25_vl_visual_module(model: nn.Module) -> nn.Module:
    """Return Qwen2.5-VL's visual module through native or PEFT wrappers."""

    candidates = [model]
    get_base_model = getattr(model, "get_base_model", None)
    if callable(get_base_model):
        base_model = get_base_model()
        if isinstance(base_model, nn.Module) and base_model is not model:
            candidates.append(base_model)
    for candidate in candidates:
        multimodal_model = getattr(candidate, "model", None)
        visual = getattr(multimodal_model, "visual", None)
        if isinstance(visual, nn.Module) and hasattr(visual, "merger"):
            return visual
    raise TypeError("model does not expose Qwen2.5-VL model.visual.merger")


def install_qwen25_vl_patch_merger_bridge(
    model: nn.Module, bridge: AgriculturalBridgeMoE
) -> Qwen25VLPatchMergerBridge:
    """Install one bridge on a native or PEFT-wrapped Qwen2.5-VL model."""

    visual = qwen25_vl_visual_module(model)
    if isinstance(visual.merger, Qwen25VLPatchMergerBridge):
        raise RuntimeError("Qwen2.5-VL patch merger bridge is already installed")
    config = getattr(model, "config", None)
    vision_config = getattr(config, "vision_config", None)
    output_size = getattr(vision_config, "out_hidden_size", None)
    if output_size is not None and int(output_size) != bridge.config.hidden_size:
        raise ValueError("Qwen2.5-VL visual output size differs from bridge hidden_size")
    wrapper = Qwen25VLPatchMergerBridge(visual.merger, bridge)
    visual.merger = wrapper
    return wrapper


__all__ = [
    "AgriculturalBridgeContext",
    "AgriculturalBridgeDiagnostics",
    "AgriculturalBridgeMoE",
    "AgriculturalBridgeMoEConfig",
    "LowRankBridgeExpert",
    "Qwen25VLPatchMergerBridge",
    "agricultural_bridge_context_from_stage2",
    "install_qwen25_vl_patch_merger_bridge",
    "qwen25_vl_visual_module",
    "qwen25_vl_merged_token_sample_ids",
]
