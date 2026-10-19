"""Memory-bounded exact retrieval scoring for Stage 1 Track V."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch.nn import functional


def _positive_indices(query_ids: Sequence[str], candidate_ids: Sequence[str]) -> torch.Tensor:
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Track V retrieval candidates must have unique pair IDs")
    candidate_lookup = {pair_id: index for index, pair_id in enumerate(candidate_ids)}
    missing = [pair_id for pair_id in query_ids if pair_id not in candidate_lookup]
    if missing:
        raise ValueError(f"retrieval queries have no positive pair: {missing[:3]}")
    return torch.tensor([candidate_lookup[pair_id] for pair_id in query_ids], dtype=torch.long)


def _score_direction(
    query_features: torch.Tensor,
    candidate_features: torch.Tensor,
    query_ids: Sequence[str],
    candidate_ids: Sequence[str],
    *,
    direction: str,
    k_values: tuple[int, ...],
    chunk_size: int,
) -> tuple[dict[str, float], list[dict[str, float | int | str]]]:
    positive_indices = _positive_indices(query_ids, candidate_ids)
    candidate_order = torch.arange(len(candidate_ids), dtype=torch.long)
    rows: list[dict[str, float | int | str]] = []
    rank_values = []
    for start in range(0, len(query_ids), chunk_size):
        stop = min(start + chunk_size, len(query_ids))
        similarities = query_features[start:stop] @ candidate_features.transpose(0, 1)
        local_positive_indices = positive_indices[start:stop]
        positive_scores = similarities.gather(1, local_positive_indices[:, None])
        # Stable descending ties preserve candidate order, matching torch.argsort(stable=True).
        strictly_greater = (similarities > positive_scores).sum(dim=1)
        tied_before = (
            (similarities == positive_scores)
            & (candidate_order[None] < local_positive_indices[:, None])
        ).sum(dim=1)
        ranks = strictly_greater + tied_before + 1
        rank_values.extend(int(value) for value in ranks.tolist())
    for query_index, (pair_id, rank) in enumerate(zip(query_ids, rank_values)):
        row: dict[str, float | int | str] = {
            "direction": direction,
            "query_index": query_index,
            "pair_id": str(pair_id),
            "best_positive_rank": rank,
            "reciprocal_rank": 1.0 / rank,
        }
        for k_value in k_values:
            row[f"r@{k_value}"] = float(rank <= min(k_value, len(candidate_ids)))
        rows.append(row)
    metrics = {
        f"{direction}_r@{k_value}": sum(float(row[f"r@{k_value}"]) for row in rows)
        / len(rows)
        for k_value in k_values
    }
    metrics[f"{direction}_mrr"] = sum(float(row["reciprocal_rank"]) for row in rows) / len(
        rows
    )
    return metrics, rows


def exact_bidirectional_retrieval_metrics(
    first_features: torch.Tensor,
    second_features: torch.Tensor,
    first_pair_ids: Sequence[str],
    second_pair_ids: Sequence[str],
    *,
    k_values: tuple[int, ...] = (1, 5, 10),
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Compute exact stable-tie Recall@K and MRR without materializing full rankings."""

    if first_features.ndim != 2 or second_features.ndim != 2:
        raise ValueError("retrieval features must have shape [N, D]")
    if first_features.shape[1] != second_features.shape[1]:
        raise ValueError("retrieval feature dimensions must match")
    if len(first_features) != len(first_pair_ids) or len(second_features) != len(second_pair_ids):
        raise ValueError("retrieval pair IDs must match feature counts")
    if not first_pair_ids or not second_pair_ids or chunk_size <= 0:
        raise ValueError("retrieval inputs and chunk size must be positive")
    if not k_values or any(value <= 0 for value in k_values):
        raise ValueError("retrieval K values must be positive")
    first = functional.normalize(first_features.float(), dim=1, eps=1e-12)
    second = functional.normalize(second_features.float(), dim=1, eps=1e-12)
    first_metrics, first_rows = _score_direction(
        first,
        second,
        first_pair_ids,
        second_pair_ids,
        direction="rgb_to_msi",
        k_values=k_values,
        chunk_size=chunk_size,
    )
    second_metrics, second_rows = _score_direction(
        second,
        first,
        second_pair_ids,
        first_pair_ids,
        direction="msi_to_rgb",
        k_values=k_values,
        chunk_size=chunk_size,
    )
    metrics = {**first_metrics, **second_metrics}
    for k_value in k_values:
        metrics[f"mean_r@{k_value}"] = (
            metrics[f"rgb_to_msi_r@{k_value}"] + metrics[f"msi_to_rgb_r@{k_value}"]
        ) / 2.0
    metrics["mean_mrr"] = (
        metrics["rgb_to_msi_mrr"] + metrics["msi_to_rgb_mrr"]
    ) / 2.0
    return {"metrics": metrics, "per_query": first_rows + second_rows}
