"""Standalone question-conditioned visual candidate scorer."""

from __future__ import annotations

import math

import torch
from torch import nn


class QuestionVisualCandidateScorer(nn.Module):
    """Score frozen question, visual-token, and candidate representations.

    The scorer contains no feature extraction, labels, references, pretrained
    weights, or network access. Callers are expected to optimize this module's
    parameters while keeping the input representations frozen.
    """

    def __init__(
        self,
        visual_dim: int,
        text_dim: int,
        hidden_dim: int = 128,
        use_visual: bool = True,
    ) -> None:
        super().__init__()
        for name, value in (
            ("visual_dim", visual_dim),
            ("text_dim", text_dim),
            ("hidden_dim", hidden_dim),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not isinstance(use_visual, bool):
            raise ValueError(f"use_visual must be a bool, got {type(use_visual).__name__}")

        self.visual_dim = visual_dim
        self.text_dim = text_dim
        self.hidden_dim = hidden_dim
        self.use_visual = use_visual

        self.visual_norm = nn.LayerNorm(visual_dim)
        self.visual_projection = nn.Linear(visual_dim, hidden_dim)
        self.question_norm = nn.LayerNorm(text_dim)
        self.question_projection = nn.Linear(text_dim, hidden_dim)
        self.candidate_norm = nn.LayerNorm(text_dim)
        self.candidate_projection = nn.Linear(text_dim, hidden_dim)

        self.fusion = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.score = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _validate_inputs(
        self,
        visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor,
        question_embeddings: torch.Tensor,
        candidate_embeddings: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> tuple[int, int, int, torch.device]:
        tensors = {
            "visual_tokens": (visual_tokens, 3),
            "visual_mask": (visual_mask, 2),
            "question_embeddings": (question_embeddings, 2),
            "candidate_embeddings": (candidate_embeddings, 3),
            "candidate_mask": (candidate_mask, 2),
        }
        for name, (value, ndim) in tensors.items():
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"{name} must be a torch.Tensor")
            if value.ndim != ndim:
                raise ValueError(
                    f"{name} must have {ndim} dimensions, got shape {tuple(value.shape)}"
                )

        if not torch.is_floating_point(visual_tokens):
            raise ValueError("visual_tokens must have a floating-point dtype")
        if not torch.is_floating_point(question_embeddings):
            raise ValueError("question_embeddings must have a floating-point dtype")
        if not torch.is_floating_point(candidate_embeddings):
            raise ValueError("candidate_embeddings must have a floating-point dtype")
        if visual_mask.dtype is not torch.bool:
            raise ValueError(f"visual_mask must have dtype torch.bool, got {visual_mask.dtype}")
        if candidate_mask.dtype is not torch.bool:
            raise ValueError(
                f"candidate_mask must have dtype torch.bool, got {candidate_mask.dtype}"
            )

        device = visual_tokens.device
        if any(value.device != device for value, _ in tensors.values()):
            raise ValueError("all input tensors must be on the same device")

        batch_size, token_count, visual_dim = visual_tokens.shape
        question_batch, text_dim = question_embeddings.shape
        candidate_batch, candidate_count, candidate_text_dim = candidate_embeddings.shape
        if batch_size <= 0 or token_count <= 0 or candidate_count <= 0 or text_dim <= 0:
            raise ValueError("batch, token, candidate, and embedding dimensions must be positive")
        if visual_dim != self.visual_dim:
            raise ValueError(
                f"visual_tokens last dimension must be {self.visual_dim}, got {visual_dim}"
            )
        if text_dim != self.text_dim or candidate_text_dim != self.text_dim:
            raise ValueError(
                f"question and candidate embedding dimensions must be {self.text_dim}, "
                f"got {text_dim} and {candidate_text_dim}"
            )
        if question_batch != batch_size or candidate_batch != batch_size:
            raise ValueError("all feature tensors must have the same batch dimension")
        if visual_mask.shape != (batch_size, token_count):
            raise ValueError(
                "visual_mask must have shape "
                f"[{batch_size}, {token_count}], got {tuple(visual_mask.shape)}"
            )
        if candidate_mask.shape != (batch_size, candidate_count):
            raise ValueError(
                "candidate_mask must have shape "
                f"[{batch_size}, {candidate_count}], got {tuple(candidate_mask.shape)}"
            )
        return batch_size, token_count, candidate_count, device

    def _attend_visual_tokens(
        self,
        question_features: torch.Tensor,
        visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor,
    ) -> torch.Tensor:
        visual_features = self.visual_projection(self.visual_norm(visual_tokens.float()))
        attention_scores = torch.einsum(
            "bh,bnh->bn", question_features, visual_features
        ) / math.sqrt(self.hidden_dim)

        # Replace invalid positions before softmax, then renormalize only valid
        # positions. This avoids NaNs when an example has no valid visual token.
        safe_scores = attention_scores.masked_fill(~visual_mask, 0.0)
        attention_weights = torch.softmax(safe_scores, dim=-1)
        attention_weights = attention_weights.masked_fill(~visual_mask, 0.0)
        normalizer = attention_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        attention_weights = attention_weights / normalizer
        return torch.einsum("bn,bnh->bh", attention_weights, visual_features)

    def forward(
        self,
        visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor,
        question_embeddings: torch.Tensor,
        candidate_embeddings: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return masked candidate logits with shape ``[B, C]``."""
        batch_size, _, candidate_count, _ = self._validate_inputs(
            visual_tokens,
            visual_mask,
            question_embeddings,
            candidate_embeddings,
            candidate_mask,
        )

        question_features = self.question_projection(
            self.question_norm(question_embeddings.float())
        )
        if self.use_visual:
            visual_features = self._attend_visual_tokens(
                question_features, visual_tokens, visual_mask
            )
        else:
            # Keep the same registered architecture while explicitly removing
            # visual evidence from the question-only scorer.
            visual_features = torch.zeros_like(question_features)

        fused_features = self.fusion(
            torch.cat((question_features, visual_features), dim=-1)
        )
        candidate_features = self.candidate_projection(
            self.candidate_norm(candidate_embeddings.float())
        )
        fused_features = fused_features.unsqueeze(1).expand(batch_size, candidate_count, -1)
        joint_features = torch.cat(
            (
                fused_features,
                candidate_features,
                fused_features * candidate_features,
            ),
            dim=-1,
        )
        logits = self.score(joint_features).squeeze(-1).float()
        return logits.masked_fill(~candidate_mask, float("-inf"))
