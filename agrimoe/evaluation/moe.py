"""Expert-load, collapse and semantic specialization metrics for Stage 3."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch


def expert_load_statistics(expert_load: torch.Tensor) -> dict[str, float | list[float]]:
    """Summarize a non-negative expert distribution with collapse-sensitive metrics."""

    if expert_load.ndim != 1 or expert_load.numel() < 2:
        raise ValueError("expert_load must be a vector containing at least two experts")
    if (expert_load < 0).any() or expert_load.sum() <= 0:
        raise ValueError("expert_load must be non-negative with positive mass")
    normalized = expert_load.float() / expert_load.sum()
    mean = normalized.mean()
    standard_deviation = normalized.std(unbiased=False)
    entropy = -(normalized * normalized.clamp_min(1e-12).log()).sum()
    return {
        "expert_load": normalized.tolist(),
        "load_mean": float(mean),
        "load_variance": float(normalized.var(unbiased=False)),
        "load_cv": float(standard_deviation / mean.clamp_min(1e-12)),
        "normalized_entropy": float(entropy / math.log(normalized.numel())),
        "minimum_load": float(normalized.min()),
        "maximum_load": float(normalized.max()),
    }


def group_expert_mutual_information(
    group_ids: torch.Tensor,
    per_sample_load: torch.Tensor,
) -> float:
    """Compute normalized mutual information between groups and soft expert loads."""

    if group_ids.ndim != 1 or per_sample_load.ndim != 2:
        raise ValueError("group_ids and per_sample_load must have shapes [B] and [B, E]")
    if len(group_ids) != len(per_sample_load):
        raise ValueError("group_ids and per_sample_load batch dimensions must match")
    valid = group_ids >= 0
    if not valid.any():
        return 0.0
    groups = group_ids[valid]
    loads = per_sample_load[valid].float()
    loads = loads / loads.sum(dim=1, keepdim=True).clamp_min(1e-12)
    unique_groups, inverse = groups.unique(sorted=True, return_inverse=True)
    if len(unique_groups) < 2:
        return 0.0
    joint = loads.new_zeros((len(unique_groups), loads.shape[1]))
    joint.index_add_(0, inverse, loads)
    joint = joint / joint.sum().clamp_min(1e-12)
    group_probability = joint.sum(dim=1, keepdim=True)
    expert_probability = joint.sum(dim=0, keepdim=True)
    independent = group_probability * expert_probability
    nonzero = joint > 0
    mutual_information = (
        joint[nonzero] * (joint[nonzero] / independent[nonzero]).log()
    ).sum()
    group_entropy = -(
        group_probability[group_probability > 0]
        * group_probability[group_probability > 0].log()
    ).sum()
    expert_entropy = -(
        expert_probability[expert_probability > 0]
        * expert_probability[expert_probability > 0].log()
    ).sum()
    denominator = torch.minimum(group_entropy, expert_entropy).clamp_min(1e-12)
    return float(mutual_information / denominator)


def summarize_routing_records(
    records: Sequence[dict[str, object]],
    task_ids: torch.Tensor,
    modality_ids: torch.Tensor,
) -> dict[str, object]:
    """Aggregate layer diagnostics emitted by the Qwen MoE controller."""

    if not records:
        raise ValueError("at least one routing record is required")
    sample_loads = [torch.tensor(record["per_sample_load"]) for record in records]
    per_sample_load = torch.stack(sample_loads).mean(dim=0)
    global_load = per_sample_load.mean(dim=0)
    return {
        **expert_load_statistics(global_load),
        "task_expert_mutual_information": group_expert_mutual_information(
            task_ids, per_sample_load
        ),
        "modality_expert_mutual_information": group_expert_mutual_information(
            modality_ids, per_sample_load
        ),
    }


def concept_expert_mutual_information(
    concept_targets: torch.Tensor,
    concept_mask: torch.Tensor,
    per_sample_load: torch.Tensor,
) -> float:
    """Treat every observed positive sample-concept pair as a semantic group assignment."""

    if concept_targets.shape != concept_mask.shape:
        raise ValueError("concept_targets and concept_mask must have identical shape")
    if concept_targets.ndim != 2 or len(concept_targets) != len(per_sample_load):
        raise ValueError("concept tensors must have shape [B, C] aligned with sample loads")
    positive_pairs = ((concept_targets > 0) & concept_mask).nonzero(as_tuple=False)
    if positive_pairs.numel() == 0:
        return 0.0
    sample_indices = positive_pairs[:, 0]
    concept_ids = positive_pairs[:, 1]
    return group_expert_mutual_information(concept_ids, per_sample_load[sample_indices])


def routing_stability(first: torch.Tensor, second: torch.Tensor) -> float:
    """Mean cosine similarity of aligned per-sample expert-load vectors."""

    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("routing traces must have matching shape [B, E]")
    first = torch.nn.functional.normalize(first.float(), dim=-1)
    second = torch.nn.functional.normalize(second.float(), dim=-1)
    return float((first * second).sum(dim=-1).mean())
