"""Fixed-query cross-attention baseline for Stage 2."""

from __future__ import annotations

import torch
from torch import nn


class QueryFormerLayer(nn.Module):
    """One pre-normalized self-attention, cross-attention, and FFN block."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        feedforward_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_query_norm = nn.LayerNorm(hidden_dim)
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.feedforward_norm = nn.LayerNorm(hidden_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: torch.Tensor,
        visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor,
        query_mask: torch.Tensor,
        return_attention: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        normalized_queries = self.query_norm(queries)
        self_attended, _ = self.self_attention(
            normalized_queries,
            normalized_queries,
            normalized_queries,
            key_padding_mask=~query_mask,
            need_weights=False,
        )
        queries = queries + self_attended

        # MultiheadAttention uses True for padding, opposite to our True=valid contract.
        cross_attended, attention = self.cross_attention(
            self.cross_query_norm(queries),
            self.visual_norm(visual_tokens),
            self.visual_norm(visual_tokens),
            key_padding_mask=~visual_mask,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        queries = queries + cross_attended
        queries = queries + self.feedforward(self.feedforward_norm(queries))
        # Invalid conditional slots remain exactly zero and cannot leak into later layers.
        queries = queries.masked_fill(~query_mask[:, :, None], 0.0)
        return queries, attention


class FixedQueryFormer(nn.Module):
    """Transform visual tokens into a fixed number of learned query tokens."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_queries: int = 16,
        num_layers: int = 4,
        num_heads: int = 8,
        feedforward_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if min(hidden_dim, num_queries, num_layers, num_heads, feedforward_dim) <= 0:
            raise ValueError("all Query-Former dimensions must be positive")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.learnable_queries = nn.Parameter(torch.empty(num_queries, hidden_dim))
        nn.init.normal_(self.learnable_queries, std=0.02)
        self.layers = nn.ModuleList(
            QueryFormerLayer(
                hidden_dim,
                num_heads,
                feedforward_dim,
                dropout,
            )
            for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor,
        *,
        initial_queries: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...] | None]:
        if visual_tokens.ndim != 3:
            raise ValueError("visual_tokens must have shape [B, N, D]")
        batch_size, token_count, hidden_dim = visual_tokens.shape
        if hidden_dim != self.hidden_dim:
            raise ValueError(f"expected visual hidden dimension {self.hidden_dim}")
        if visual_mask.shape != (batch_size, token_count) or visual_mask.dtype != torch.bool:
            raise ValueError("visual_mask must be bool with shape [B, N]")
        if not visual_mask.any(dim=1).all():
            raise ValueError("every sample must contain at least one valid visual token")

        if initial_queries is None:
            queries = self.learnable_queries[None].expand(batch_size, -1, -1)
        else:
            if initial_queries.ndim != 3 or initial_queries.shape[0] != batch_size:
                raise ValueError("initial_queries must have shape [B, Q, D]")
            if initial_queries.shape[2] != hidden_dim:
                raise ValueError(f"initial query dimension must be {hidden_dim}")
            queries = initial_queries

        query_shape = queries.shape[:2]
        if query_mask is None:
            query_mask = torch.ones(query_shape, dtype=torch.bool, device=queries.device)
        if query_mask.shape != query_shape or query_mask.dtype != torch.bool:
            raise ValueError("query_mask must be bool with shape [B, Q]")
        if not query_mask.any(dim=1).all():
            raise ValueError("every sample must contain at least one valid query")

        attention_maps = []
        for layer in self.layers:
            queries, attention = layer(
                queries,
                visual_tokens,
                visual_mask,
                query_mask,
                return_attention,
            )
            if attention is not None:
                # Each map has shape [B, heads, queries, visual_tokens].
                attention_maps.append(attention)
        return {
            "query_tokens": self.output_norm(queries).masked_fill(
                ~query_mask[:, :, None], 0.0
            ),
            "attention_maps": tuple(attention_maps) if return_attention else None,
        }
