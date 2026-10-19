"""Cross-modal retrieval metrics for explicitly paired representations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as functional


def bidirectional_recall_at_k(
    first_features: torch.Tensor,
    second_features: torch.Tensor,
    first_pair_ids: Sequence[str],
    second_pair_ids: Sequence[str],
    k_values: Sequence[int] = (1, 5),
) -> dict[str, float]:
    """Compute both retrieval directions; a hit requires an identical explicit pair ID."""

    return bidirectional_retrieval_metrics(
        first_features,
        second_features,
        first_pair_ids,
        second_pair_ids,
        k_values,
    )["metrics"]


def bidirectional_retrieval_metrics(
    first_features: torch.Tensor,
    second_features: torch.Tensor,
    first_pair_ids: Sequence[str],
    second_pair_ids: Sequence[str],
    k_values: Sequence[int] = (1, 5, 10),
) -> dict[str, Any]:
    """Return directional Recall@K, MRR, and one auditable row per retrieval query."""

    if first_features.ndim != 2 or second_features.ndim != 2:
        raise ValueError("features must have shape [N, D]")
    if first_features.shape[1] != second_features.shape[1]:
        raise ValueError("feature dimensions must match")
    if len(first_features) != len(first_pair_ids) or len(second_features) != len(
        second_pair_ids
    ):
        raise ValueError("pair ID counts must match feature counts")
    if not first_pair_ids or not second_pair_ids:
        raise ValueError("retrieval requires non-empty feature collections")
    if any(k <= 0 for k in k_values):
        raise ValueError("k values must be positive")

    first = functional.normalize(first_features.float(), dim=1)
    second = functional.normalize(second_features.float(), dim=1)
    similarity = first @ second.transpose(0, 1)
    results: dict[str, float] = {}
    per_query: list[dict[str, float | int | str]] = []

    def score_direction(
        scores: torch.Tensor,
        query_ids: Sequence[str],
        candidate_ids: Sequence[str],
        prefix: str,
    ) -> None:
        rankings = torch.argsort(scores, dim=1, descending=True, stable=True).tolist()
        reciprocal_ranks = []
        direction_rows = []
        for query_index, (query_id, ranking) in enumerate(zip(query_ids, rankings)):
            positive_ranks = [
                rank
                for rank, candidate_index in enumerate(ranking, start=1)
                if candidate_ids[candidate_index] == query_id
            ]
            if not positive_ranks:
                raise ValueError(f"retrieval query has no explicit positive pair: {query_id}")
            best_rank = min(positive_ranks)
            reciprocal_rank = 1.0 / best_rank
            row: dict[str, float | int | str] = {
                "direction": prefix,
                "query_index": query_index,
                "pair_id": query_id,
                "best_positive_rank": best_rank,
                "reciprocal_rank": reciprocal_rank,
            }
            for k in k_values:
                row[f"r@{k}"] = float(best_rank <= min(k, len(candidate_ids)))
            direction_rows.append(row)
            reciprocal_ranks.append(reciprocal_rank)
        for k in k_values:
            results[f"{prefix}_r@{k}"] = sum(
                float(row[f"r@{k}"]) for row in direction_rows
            ) / len(direction_rows)
        results[f"{prefix}_mrr"] = sum(reciprocal_ranks) / len(reciprocal_ranks)
        per_query.extend(direction_rows)

    score_direction(similarity, first_pair_ids, second_pair_ids, "first_to_second")
    score_direction(
        similarity.transpose(0, 1),
        second_pair_ids,
        first_pair_ids,
        "second_to_first",
    )
    for k in k_values:
        results[f"mean_r@{k}"] = (
            results[f"first_to_second_r@{k}"] + results[f"second_to_first_r@{k}"]
        ) / 2.0
    results["mean_mrr"] = (
        results["first_to_second_mrr"] + results["second_to_first_mrr"]
    ) / 2.0
    return {"metrics": results, "per_query": per_query}
