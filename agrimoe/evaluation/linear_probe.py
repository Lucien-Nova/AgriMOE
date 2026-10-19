"""Deterministic metrics and target handling for frozen linear probes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from torch.nn import functional


def normalize_probe_features(features: torch.Tensor) -> torch.Tensor:
    """L2-normalize one frozen feature matrix without fitting extra parameters."""

    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("probe features must have non-empty shape [N, D]")
    if not torch.isfinite(features).all():
        raise ValueError("probe features contain NaN or Inf")
    return functional.normalize(features.float(), dim=1, eps=1e-12)


def majority_patch_label(label_histogram: Mapping[str, int]) -> int | None:
    """Return the dominant one-based HSI class, breaking exact ties by class ID."""

    if not label_histogram:
        return None
    parsed = [(int(class_id), int(count)) for class_id, count in label_histogram.items()]
    if any(class_id <= 0 or count <= 0 for class_id, count in parsed):
        raise ValueError("HSI label histograms require positive class IDs and counts")
    # The lowest class ID is the preregistered deterministic tie breaker.
    return min(parsed, key=lambda item: (-item[1], item[0]))[0]


def multilabel_probe_metrics(
    targets: torch.Tensor,
    probabilities: torch.Tensor,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Score BigEarthNet multi-label predictions with one fixed threshold."""

    if targets.shape != probabilities.shape or targets.ndim != 2:
        raise ValueError("multi-label targets and probabilities must share shape [N, C]")
    if not 0.0 < threshold < 1.0:
        raise ValueError("multi-label threshold must be in (0, 1)")
    target_array = targets.detach().cpu().numpy().astype(np.int64)
    probability_array = probabilities.detach().float().cpu().numpy()
    if not np.isfinite(probability_array).all():
        raise ValueError("multi-label probabilities contain NaN or Inf")
    if not np.isin(target_array, (0, 1)).all():
        raise ValueError("multi-label targets must be binary")
    if (target_array.sum(axis=0) == 0).any():
        raise ValueError("every registered multi-label class must occur in the scored split")
    predictions = (probability_array >= threshold).astype(np.int64)
    return {
        "macro_map": float(
            average_precision_score(target_array, probability_array, average="macro")
        ),
        "micro_map": float(
            average_precision_score(target_array, probability_array, average="micro")
        ),
        "macro_f1": float(
            f1_score(target_array, predictions, average="macro", zero_division=0)
        ),
        "micro_f1": float(
            f1_score(target_array, predictions, average="micro", zero_division=0)
        ),
    }


def single_label_probe_metrics(
    targets: torch.Tensor,
    predictions: torch.Tensor,
    *,
    class_count: int,
) -> dict[str, Any]:
    """Score HSI majority-patch classification with OA, AA, F1, and Kappa."""

    if targets.ndim != 1 or predictions.shape != targets.shape or targets.numel() == 0:
        raise ValueError("single-label targets and predictions must share non-empty shape [N]")
    if class_count <= 1:
        raise ValueError("single-label probes require at least two registered classes")
    target_array = targets.detach().cpu().numpy().astype(np.int64)
    prediction_array = predictions.detach().cpu().numpy().astype(np.int64)
    if min(target_array.min(), prediction_array.min()) < 0:
        raise ValueError("single-label class indices must be zero based and non-negative")
    if max(target_array.max(), prediction_array.max()) >= class_count:
        raise ValueError("single-label class index exceeds the registered class count")
    labels = np.arange(class_count)
    matrix = confusion_matrix(target_array, prediction_array, labels=labels)
    support = matrix.sum(axis=1)
    observed = support > 0
    recalls = np.divide(
        np.diag(matrix),
        support,
        out=np.zeros(class_count, dtype=np.float64),
        where=observed,
    )
    kappa = None
    if np.unique(target_array).size > 1 or np.unique(prediction_array).size > 1:
        observed_kappa = float(
            cohen_kappa_score(target_array, prediction_array, labels=labels)
        )
        if np.isfinite(observed_kappa):
            kappa = observed_kappa
    return {
        "oa": float((prediction_array == target_array).mean()),
        "aa": float(recalls[observed].mean()),
        "macro_f1": float(
            f1_score(
                target_array,
                prediction_array,
                labels=labels[observed],
                average="macro",
                zero_division=0,
            )
        ),
        # Kappa is mathematically undefined when both vectors contain only one class.
        "kappa": kappa,
        "kappa_defined": kappa is not None,
        "observed_class_count": int(observed.sum()),
        "observed_class_ids": (np.flatnonzero(observed) + 1).tolist(),
        "confusion_matrix": matrix.tolist(),
    }


def ordered_ids_sha256(sample_ids: Sequence[str]) -> str:
    """Hash an ordered sample sequence using the shared newline serialization."""

    import hashlib

    if not sample_ids or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("ordered probe sample IDs must be non-empty and unique")
    digest = hashlib.sha256()
    for sample_id in sample_ids:
        digest.update(str(sample_id).encode())
        digest.update(b"\n")
    return digest.hexdigest()
