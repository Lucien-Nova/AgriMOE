"""Split-level metrics for Stage 2 Query-Former experiments."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as functional

from agrimoe.evaluation.retrieval import bidirectional_recall_at_k


@torch.no_grad()
def evaluate_stage2(
    model: torch.nn.Module,
    loader: Iterable[Any],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate task, concept, retrieval, representation, and attention behavior."""

    was_training = model.training
    model.eval()
    loss_sums: dict[str, float] = {}
    batch_count = 0
    task_correct = 0
    task_count = 0
    concept_true_positive = 0
    concept_false_positive = 0
    concept_false_negative = 0
    pooled_queries = []
    query_task_ids = []
    visual_features = []
    text_features = []
    pair_ids: list[str] = []
    modality_attention = []

    for batch in loader:
        batch = batch.to(device)
        output = model(batch)
        batch_count += 1
        for name, value in output["losses"].items():
            loss_sums[name] = loss_sums.get(name, 0.0) + float(value.item())

        predictions = output["predictions"]
        if batch.task_mask.any():
            predicted_tasks = predictions["task_logits"][batch.task_mask].argmax(dim=1)
            target_tasks = batch.task_ids[batch.task_mask]
            task_correct += int((predicted_tasks == target_tasks).sum().item())
            task_count += int(batch.task_mask.sum().item())
            pooled_queries.append(predictions["pooled_query"][batch.task_mask].float().cpu())
            query_task_ids.append(target_tasks.cpu())

        if batch.concept_mask.any():
            predicted_concepts = predictions["concept_logits"] >= 0
            targets = batch.concept_targets.bool()
            observed = batch.concept_mask
            concept_true_positive += int((predicted_concepts & targets & observed).sum().item())
            concept_false_positive += int(
                (predicted_concepts & ~targets & observed).sum().item()
            )
            concept_false_negative += int(
                (~predicted_concepts & targets & observed).sum().item()
            )

        if predictions["text_features"] is not None:
            selected = batch.text_mask
            visual_features.append(predictions["pooled_query"][selected].float().cpu())
            text_features.append(predictions["text_features"].float().cpu())
            pair_ids.extend(
                str(batch.pair_ids[index])
                for index in selected.nonzero(as_tuple=False).flatten().tolist()
            )
        modality_attention.append(output["diagnostics"]["modality_attention"].float().cpu())

    if batch_count == 0:
        raise ValueError("Stage 2 evaluation loader is empty")
    precision_denominator = concept_true_positive + concept_false_positive
    recall_denominator = concept_true_positive + concept_false_negative
    concept_precision = concept_true_positive / max(precision_denominator, 1)
    concept_recall = concept_true_positive / max(recall_denominator, 1)
    concept_f1 = 2 * concept_precision * concept_recall / max(
        concept_precision + concept_recall, 1e-12
    )
    metrics: dict[str, Any] = {
        "losses": {name: value / batch_count for name, value in loss_sums.items()},
        "task_accuracy": task_correct / max(task_count, 1),
        "task_sample_count": task_count,
        "concept_micro_precision": concept_precision,
        "concept_micro_recall": concept_recall,
        "concept_micro_f1": concept_f1,
        "mean_modality_attention": torch.cat(modality_attention).mean(dim=0).tolist(),
    }

    if pooled_queries:
        queries = functional.normalize(torch.cat(pooled_queries), dim=1)
        tasks = torch.cat(query_task_ids)
        similarity = queries @ queries.transpose(0, 1)
        off_diagonal = ~torch.eye(len(queries), dtype=torch.bool)
        same_task = (tasks[:, None] == tasks[None, :]) & off_diagonal
        different_task = (tasks[:, None] != tasks[None, :]) & off_diagonal
        same_value = similarity[same_task].mean().item() if same_task.any() else 0.0
        different_value = (
            similarity[different_task].mean().item() if different_task.any() else 0.0
        )
        metrics.update(
            {
                "same_task_query_similarity": same_value,
                "different_task_query_similarity": different_value,
                "query_task_separation": same_value - different_value,
            }
        )

    if visual_features:
        retrieval = bidirectional_recall_at_k(
            torch.cat(visual_features),
            torch.cat(text_features),
            pair_ids,
            pair_ids,
            k_values=(1, 5),
        )
        metrics.update({f"retrieval_{name}": value for name, value in retrieval.items()})

    if was_training:
        model.train()
    return metrics
