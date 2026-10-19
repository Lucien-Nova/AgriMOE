"""Read-only probes of QwenVisionLanguageBridge's answer-free visual path.

The caller owns eval(), requires_grad_(False), no_grad/autocast, padding repair,
route-layer eval capacity, and experiment scheduling. This module never changes
those settings. ``logprobs`` are *unprocessed* LM next-token distributions: no
RequireAlphanumericFirstToken (or other generation logits processor) is applied.
Compare flattened features only from query_tokens onward; variable-size visual
inputs/projector outputs are represented by fixed-width valid-token means/RMS.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch


STAGES = ("input_visual", "projector", "query_tokens", "projected_queries", "decoder_prefix")
LOGPROBS_KIND = "unprocessed_lm_next_token"


def _cpu_float(value: torch.Tensor) -> torch.Tensor:
    return value.detach().to(device="cpu", dtype=torch.float32).clone()


def _valid_mask(mask: torch.Tensor, shape: tuple, name: str) -> torch.Tensor:
    if tuple(mask.shape) != tuple(shape):
        raise ValueError(f"{name} shape must be {tuple(shape)}")
    if not torch.isfinite(mask).all() or not ((mask == 0) | (mask == 1)).all():
        raise ValueError(f"{name} must contain only finite zero/one values")
    return mask.bool()


def _rms(value: torch.Tensor) -> float:
    if not value.numel():
        return 0.0
    return float(value.double().square().mean().sqrt())


def probe_prefix(model: Any, batch: Any) -> dict[str, Any]:
    """Run Stage 2 and exactly one answer-free LM forward, without generation.

    Returned features/means/logprobs are detached CPU float32 tensors. Raw visual
    flatten tensors are deliberately omitted from features; means and rms cover
    all five stages. Zero valid visual slots have zero means/RMS. An empty
    language attention row is rejected. Prefix stats assume the installed packer
    puts valid visual slots before text, as in the standard left-padding repair;
    the alternate vision-boundary packer is explicitly rejected.
    """
    if getattr(model, "use_vision_boundaries", False):
        raise ValueError("probe prefix statistics require visual-before-text packing")
    captured = []

    def capture_projector(module, args, output):
        captured.append(output)

    handle = model.stage2_model.query_model.visual_projector.register_forward_hook(
        capture_projector
    )
    try:
        predictions = model.stage2_model(batch.stage2)["predictions"]
        if len(captured) != 1 or not isinstance(captured[0], torch.Tensor):
            raise ValueError("expected exactly one tensor visual_projector output")
        visual_queries, query_mask = model._prepare_visual_prefix(predictions)
        inputs, attention_mask, _ = model._language_inputs(
            visual_queries, query_mask, batch.questions, answers=None
        )
        valid_attention = _valid_mask(attention_mask, inputs.shape[:2], "attention_mask")
        if not valid_attention.any(dim=1).all():
            raise ValueError("attention_mask contains an empty sample")
        positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
        last_positions = positions.expand_as(attention_mask).masked_fill(
            ~valid_attention, -1
        ).max(dim=1).values
        controller = model.moe_controller
        route = nullcontext() if controller is None else controller.route(
            batch.stage2,
            predictions["pooled_query"],
            decoder_visual_summary=model._decoder_visual_summary(batch, predictions),
            decoder_expert_features=model._decoder_expert_features(batch, predictions),
        )
        with route:
            output = model.language_model(
                inputs_embeds=inputs, attention_mask=attention_mask, use_cache=False
            )
        logits = output.logits[
            torch.arange(inputs.shape[0], device=output.logits.device), last_positions
        ].float()
        if not torch.isfinite(logits).all():
            raise ValueError("next-token logits must be finite")
        logprobs = _cpu_float(logits.log_softmax(dim=-1))

        stages = {
            "input_visual": (batch.stage2.visual_tokens, batch.stage2.visual_mask),
            "projector": (captured[0], batch.stage2.visual_mask),
            "query_tokens": (predictions["query_tokens"], predictions["query_mask"]),
            "projected_queries": (predictions["projected_queries"], predictions["query_mask"]),
            "decoder_prefix": (visual_queries, query_mask),
        }
        count = inputs.shape[0]
        features = [{} for _ in range(count)]
        means = [{} for _ in range(count)]
        rms = [{} for _ in range(count)]
        for stage, (values, mask) in stages.items():
            if values.ndim != 3 or values.shape[0] != count:
                raise ValueError(f"{stage} must have shape [B, slots, width]")
            valid = _valid_mask(mask, values.shape[:2], f"{stage} mask")
            for index in range(count):
                slots = _cpu_float(values[index][valid[index]])
                if not torch.isfinite(slots).all():
                    raise ValueError(f"{stage} valid slots must be finite")
                means[index][stage] = (
                    slots.mean(dim=0) if slots.shape[0] else slots.new_zeros(values.shape[-1])
                )
                rms[index][stage] = _rms(slots)
                if stage not in ("input_visual", "projector"):
                    features[index][stage] = slots.flatten()

        prefix_stats = []
        valid_queries = _valid_mask(query_mask, visual_queries.shape[:2], "query_mask")
        for index in range(count):
            nquery = int(valid_queries[index].sum())
            packed = _cpu_float(inputs[index][valid_attention[index]])
            if nquery > packed.shape[0]:
                raise ValueError("visual prefix is longer than the valid packed sequence")
            visual_rms = _rms(packed[:nquery])
            text_rms = _rms(packed[nquery:])
            prefix_stats.append({
                "query_count": nquery,
                "text_token_count": packed.shape[0] - nquery,
                "visual_rms": visual_rms,
                "text_embedding_rms": text_rms,
                "ratio": visual_rms / max(text_rms, 1e-12),
            })
        return {
            "features": features, "means": means, "rms": rms,
            "logprobs": logprobs, "logprobs_kind": LOGPROBS_KIND,
            "prefix_stats": prefix_stats,
        }
    finally:
        handle.remove()


def _pair(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if a.shape != b.shape or not a.numel():
        raise ValueError("tensor pair must have matching, nonempty shapes")
    a = a.detach().to(device="cpu", dtype=torch.float64)
    b = b.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("tensor pair must be finite")
    return a, b


def tensor_distance(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    """Relative L2 against a, and cosine similarity (zero/zero similarity is 1)."""
    a, b = _pair(a, b)
    # Common scaling keeps norms/dot products finite even for large finite inputs.
    scale = max(float(a.abs().max()), float(b.abs().max()), 1e-300)
    a, b = (a / scale).flatten(), (b / scale).flatten()
    na, nb = float(a.norm()), float(b.norm())
    cosine = float(torch.dot(a / na, b / nb)) if na and nb else float(na == nb)
    return {
        "rel_l2": float((a - b).norm()) / max(na, 1e-12),
        "cosine": min(1.0, max(-1.0, cosine)),
    }


def js_divergence(logp: torch.Tensor, logq: torch.Tensor) -> float:
    """Mean row-wise Jensen-Shannon divergence in nats along the last dimension."""
    logp, logq = _pair(logp, logq)
    if logp.ndim < 1:
        raise ValueError("log probabilities require a vocabulary dimension")
    # Subtract maxima before logsumexp to normalize even huge finite offsets.
    logp = logp - logp.amax(dim=-1, keepdim=True)
    logq = logq - logq.amax(dim=-1, keepdim=True)
    logp = logp - torch.logsumexp(logp, dim=-1, keepdim=True)
    logq = logq - torch.logsumexp(logq, dim=-1, keepdim=True)
    logm = torch.logaddexp(logp, logq) - torch.log(torch.tensor(2., dtype=torch.float64))
    p, q = logp.exp(), logq.exp()
    # Zero-probability entries must contribute zero, not 0 * -inf.
    klp = p * torch.where(p > 0, logp - logm, 0.)
    klq = q * torch.where(q > 0, logq - logm, 0.)
    return max(0.0, float((0.5 * (klp + klq).sum(dim=-1)).mean()))
