"""Numerically stable answer-mode gating for the Qwen2.5-VL Bridge-MoE."""

from __future__ import annotations

import torch
from torch import nn

from .qwen25_vl_bridge import (
    AgriculturalBridgeDiagnostics,
    AgriculturalBridgeMoE,
    AgriculturalBridgeMoEConfig,
)


class IdentityCenteredAgriculturalBridgeMoE(AgriculturalBridgeMoE):
    """Bridge-MoE with an identity-centered, FP32 answer-mode residual gate.

    The original ``sigmoid(logit)`` gate starts at 0.5 and was quantized to exactly
    0.5 when the complete bridge was converted to bfloat16. Here
    ``2 * sigmoid(logit)`` starts at the no-gate residual scale of 1.0, while the
    scalar logits are explicitly promoted back to FP32 before optimization.
    """

    def __init__(self, config: AgriculturalBridgeMoEConfig) -> None:
        super().__init__(config)

    def promote_answer_mode_gate_to_float32(self) -> None:
        """Promote gate logits after a module-wide low-precision conversion."""

        parameter = self.answer_mode_gate_logits
        self.answer_mode_gate_logits = nn.Parameter(
            parameter.detach().float(), requires_grad=parameter.requires_grad
        )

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
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(
            1e-9
        )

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
            2.0 * self.answer_mode_gate_logits[answer_mode_ids].float().sigmoid()
            if self.config.use_answer_mode_gate
            else torch.ones(
                answer_mode_ids.shape[0],
                dtype=torch.float32,
                device=residual.device,
            )
        )
        scaled_residual = (
            residual.float() * gates[:, None, None]
        ).to(native_visual_tokens.dtype)
        enhanced = native_visual_tokens + scaled_residual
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


__all__ = ["IdentityCenteredAgriculturalBridgeMoE"]
