"""Frozen Track A metrics, bootstrap statistics, and artifact safety guards."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import torch
from torch.nn import functional

TRACK_A_DEVELOPMENT_SPLITS = frozenset({"development", "val", "validation"})
TRACK_A_SEALED_SPLITS = frozenset({"formal_test", "sealed_test", "test"})


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of one regular file."""

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"file not found for SHA-256 audit: {resolved}")
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file_sha256(path: str | Path, expected_sha256: str, *, label: str) -> str:
    """Reject a changed checkpoint, manifest, scorer, or protocol artifact."""

    if len(expected_sha256) != 64:
        raise ValueError(f"{label} expected SHA-256 must contain 64 hexadecimal characters")
    actual_sha256 = file_sha256(path)
    if actual_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            f"{label} SHA-256 mismatch: expected={expected_sha256} actual={actual_sha256}"
        )
    return actual_sha256


def require_development_split(split: str) -> str:
    """Allow development smoke tests while rejecting every sealed-test alias."""

    normalized = split.strip().lower()
    if normalized in TRACK_A_SEALED_SPLITS:
        raise PermissionError(
            "sealed Track A data cannot be opened by the development evaluator"
        )
    if normalized not in TRACK_A_DEVELOPMENT_SPLITS:
        raise ValueError(f"unsupported Track A development split: {split}")
    return normalized


def audit_disjoint_sample_ids(sample_ids: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """Prove that named sample-ID collections are internally unique and pairwise disjoint."""

    normalized: dict[str, set[str]] = {}
    duplicate_counts: dict[str, int] = {}
    for split, values in sample_ids.items():
        rendered = [str(value) for value in values]
        if not rendered or any(not value for value in rendered):
            raise ValueError(f"{split} sample IDs must be non-empty strings")
        normalized[split] = set(rendered)
        duplicate_counts[split] = len(rendered) - len(normalized[split])
    overlaps: dict[str, dict[str, Any]] = {}
    names = sorted(normalized)
    for first_index, first_name in enumerate(names):
        for second_name in names[first_index + 1 :]:
            shared = sorted(normalized[first_name] & normalized[second_name])
            overlaps[f"{first_name}__{second_name}"] = {
                "count": len(shared),
                "examples": shared[:5],
            }
    passed = not any(duplicate_counts.values()) and not any(
        record["count"] for record in overlaps.values()
    )
    return {
        "passed": passed,
        "split_counts": {name: len(values) for name, values in normalized.items()},
        "duplicate_counts": duplicate_counts,
        "overlaps": overlaps,
    }


def verify_stage1_formal_lock(
    lock_path: str | Path,
    checkpoint_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    manifest_key: str | None = None,
) -> dict[str, Any]:
    """Verify the frozen Stage 1 candidate and optionally its locked data manifest."""

    resolved_lock = Path(lock_path).expanduser().resolve()
    payload = json.loads(resolved_lock.read_text())
    if payload.get("status") != "frozen":
        raise ValueError("Stage 1 formal lock is not frozen")
    selected = payload.get("selected_checkpoint", {})
    if selected.get("load_audit") != "PASS":
        raise ValueError("Stage 1 selected checkpoint did not pass its recorded load audit")
    checkpoint_sha256 = require_file_sha256(
        checkpoint_path,
        str(selected.get("sha256", "")),
        label="Stage 1 checkpoint",
    )
    audit: dict[str, Any] = {
        "lock_path": str(resolved_lock),
        "lock_sha256": file_sha256(resolved_lock),
        "checkpoint_path": str(Path(checkpoint_path).expanduser().resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "selected_epoch": int(selected["epoch"]),
    }
    if (manifest_path is None) != (manifest_key is None):
        raise ValueError("manifest_path and manifest_key must be provided together")
    if manifest_path is not None and manifest_key is not None:
        expected_manifest_sha256 = payload.get("manifests", {}).get(manifest_key)
        if expected_manifest_sha256 is None:
            raise KeyError(f"Stage 1 lock contains no manifest key: {manifest_key}")
        audit.update(
            {
                "manifest_path": str(Path(manifest_path).expanduser().resolve()),
                "manifest_key": manifest_key,
                "manifest_sha256": require_file_sha256(
                    manifest_path,
                    str(expected_manifest_sha256),
                    label=f"{manifest_key} manifest",
                ),
            }
        )
    return audit


class LockedOutputDirectory:
    """Write into a temporary directory and atomically publish without overwriting results."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.temporary_dir: Path | None = None

    def __enter__(self) -> Path:
        if self.output_dir.exists():
            raise FileExistsError(f"evaluation output already exists: {self.output_dir}")
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        self.temporary_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{self.output_dir.name}.tmp-",
                dir=self.output_dir.parent,
            )
        )
        return self.temporary_dir

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        if self.temporary_dir is None:
            return False
        if exception_type is not None:
            shutil.rmtree(self.temporary_dir, ignore_errors=True)
            return False
        if self.output_dir.exists():
            shutil.rmtree(self.temporary_dir, ignore_errors=True)
            raise FileExistsError(f"evaluation output already exists: {self.output_dir}")
        self.temporary_dir.rename(self.output_dir)
        return False


def _validate_reconstruction_inputs(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    sample_ids: Sequence[str],
    data_range: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("prediction and target must share shape [B, C, H, W]")
    if len(sample_ids) != prediction.shape[0] or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample IDs must be unique and match reconstruction batch size")
    if mask.dtype != torch.bool:
        raise TypeError("reconstruction mask must use torch.bool")
    if mask.ndim == prediction.ndim - 1 and mask.shape[0] == prediction.shape[0]:
        mask = mask.unsqueeze(1)
    try:
        mask = torch.broadcast_to(mask, prediction.shape)
    except RuntimeError as error:
        raise ValueError("reconstruction mask cannot broadcast to prediction shape") from error
    if not mask.reshape(mask.shape[0], -1).any(dim=1).all():
        raise ValueError("every reconstruction sample must contain at least one scored value")
    prediction = prediction.detach().float().cpu()
    target = target.detach().float().cpu()
    mask = mask.detach().cpu()
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("reconstruction tensors contain NaN or Inf")
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be finite and positive")
    return prediction, target, mask


def _masked_means(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    flattened_values = values.reshape(values.shape[0], -1)
    flattened_mask = mask.reshape(mask.shape[0], -1)
    counts = flattened_mask.sum(dim=1).clamp_min(1)
    return (flattened_values * flattened_mask).sum(dim=1) / counts


def _gaussian_ssim_map(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    data_range: float,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    height, width = prediction.shape[-2:]
    effective_window = min(window_size, height, width)
    if effective_window % 2 == 0:
        effective_window -= 1
    if effective_window <= 1:
        squared_error = (prediction - target).square()
        return 1.0 / (1.0 + squared_error / (data_range**2))
    coordinates = torch.arange(effective_window, dtype=prediction.dtype)
    coordinates -= (effective_window - 1) / 2
    kernel_1d = torch.exp(-(coordinates.square()) / (2 * sigma**2))
    kernel_1d /= kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    channels = prediction.shape[1]
    kernel = kernel_2d.expand(channels, 1, -1, -1)
    padding = effective_window // 2

    def local_mean(values: torch.Tensor) -> torch.Tensor:
        padded = functional.pad(values, (padding,) * 4, mode="reflect")
        return functional.conv2d(padded, kernel, groups=channels)

    prediction_mean = local_mean(prediction)
    target_mean = local_mean(target)
    prediction_variance = local_mean(prediction.square()) - prediction_mean.square()
    target_variance = local_mean(target.square()) - target_mean.square()
    covariance = local_mean(prediction * target) - prediction_mean * target_mean
    constant_1 = (0.01 * data_range) ** 2
    constant_2 = (0.03 * data_range) ** 2
    numerator = (2 * prediction_mean * target_mean + constant_1) * (
        2 * covariance + constant_2
    )
    denominator = (
        prediction_mean.square() + target_mean.square() + constant_1
    ) * (prediction_variance + target_variance + constant_2)
    return numerator / denominator.clamp_min(torch.finfo(prediction.dtype).eps)


def _spectral_angles(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_bands: torch.Tensor,
) -> torch.Tensor:
    valid = valid_bands[:, :, None, None]
    prediction = prediction * valid
    target = target * valid
    dot_product = (prediction * target).sum(dim=1)
    denominator = prediction.square().sum(dim=1).sqrt() * target.square().sum(dim=1).sqrt()
    cosine = dot_product / denominator.clamp_min(1e-12)
    return torch.acos(cosine.clamp(min=-1.0, max=1.0))


def _spectral_information_divergence(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_bands: torch.Tensor,
) -> torch.Tensor:
    # Reconstruction heads are unconstrained. Clamping to epsilon is frozen here so every model
    # receives the same non-negative reflectance-to-distribution conversion before SID.
    valid = valid_bands[:, :, None, None]
    prediction_positive = prediction.clamp_min(1e-8) * valid
    target_positive = target.clamp_min(1e-8) * valid
    prediction_distribution = prediction_positive / prediction_positive.sum(
        dim=1, keepdim=True
    ).clamp_min(1e-8)
    target_distribution = target_positive / target_positive.sum(
        dim=1, keepdim=True
    ).clamp_min(1e-8)
    prediction_log = prediction_distribution.clamp_min(1e-8).log()
    target_log = target_distribution.clamp_min(1e-8).log()
    divergence = prediction_distribution * (prediction_log - target_log)
    divergence += target_distribution * (target_log - prediction_log)
    return divergence.sum(dim=1)


def reconstruction_sample_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    sample_ids: Sequence[str],
    *,
    data_range: float = 1.0,
    include_spectral: bool = False,
    band_padding_mask: torch.Tensor | None = None,
) -> list[dict[str, float | int | str]]:
    """Return strict masked MSE/PSNR/SSIM and optional SAM/SID for each sample."""

    prediction, target, mask = _validate_reconstruction_inputs(
        prediction, target, mask, sample_ids, data_range
    )
    if band_padding_mask is None:
        valid_bands = torch.ones(prediction.shape[:2], dtype=torch.bool)
    else:
        if band_padding_mask.shape != prediction.shape[:2] or band_padding_mask.dtype != torch.bool:
            raise ValueError("band_padding_mask must be bool with shape [B, C]")
        valid_bands = ~band_padding_mask.detach().cpu()
        if not valid_bands.any(dim=1).all():
            raise ValueError("every sample must contain at least one valid spectral band")
        mask = mask & valid_bands[:, :, None, None]
    squared_error = (prediction - target).square()
    mse = _masked_means(squared_error, mask)
    psnr = 10.0 * torch.log10(
        torch.full_like(mse, data_range**2) / mse.clamp_min(1e-12)
    )
    # SSIM uses local neighborhoods. Replacing unscored values with their targets prevents an
    # arbitrary decoder output outside the registered mask from contaminating masked windows.
    ssim_prediction = torch.where(mask, prediction, target)
    ssim = _masked_means(
        _gaussian_ssim_map(ssim_prediction, target, data_range=data_range),
        mask,
    )
    rows: list[dict[str, float | int | str]] = []
    spectral_pixel_mask = mask.any(dim=1)
    spectral_angles = None
    spectral_divergence = None
    if include_spectral:
        spectral_angles = _spectral_angles(prediction, target, valid_bands)
        spectral_divergence = _spectral_information_divergence(
            prediction, target, valid_bands
        )
    for index, sample_id in enumerate(sample_ids):
        row: dict[str, float | int | str] = {
            "sample_id": str(sample_id),
            "masked_value_count": int(mask[index].sum().item()),
            "mse": float(mse[index].item()),
            "psnr": float(psnr[index].item()),
            "ssim": float(ssim[index].item()),
        }
        if include_spectral:
            assert spectral_angles is not None and spectral_divergence is not None
            selected_pixels = spectral_pixel_mask[index]
            row.update(
                {
                    "spectral_pixel_count": int(selected_pixels.sum().item()),
                    "sam": float(spectral_angles[index][selected_pixels].mean().item()),
                    "sid": float(spectral_divergence[index][selected_pixels].mean().item()),
                }
            )
        rows.append(row)
    return rows


def bootstrap_mean_confidence_interval(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 20260727,
) -> dict[str, float | int]:
    """Compute a deterministic non-parametric confidence interval for a sample mean."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("bootstrap values must be a non-empty finite vector")
    if not 0.0 < confidence < 1.0 or resamples <= 0:
        raise ValueError("bootstrap confidence and resample count are invalid")
    generator = np.random.default_rng(seed)
    bootstrap_means = np.empty(resamples, dtype=np.float64)
    # Chunking bounds peak memory for formal sets while preserving one deterministic RNG stream.
    chunk_size = 512
    for start in range(0, resamples, chunk_size):
        stop = min(start + chunk_size, resamples)
        indices = generator.integers(0, array.size, size=(stop - start, array.size))
        bootstrap_means[start:stop] = array[indices].mean(axis=1)
    tail_probability = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(
        bootstrap_means,
        [tail_probability, 1.0 - tail_probability],
    )
    return {
        "sample_count": int(array.size),
        "mean": float(array.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "confidence": float(confidence),
        "resamples": int(resamples),
        "seed": int(seed),
    }


def paired_bootstrap_difference(
    first: Sequence[float],
    second: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 20260727,
) -> dict[str, float | int]:
    """Bootstrap paired per-sample differences in fixed ``first - second`` direction."""

    first_array = np.asarray(first, dtype=np.float64)
    second_array = np.asarray(second, dtype=np.float64)
    if first_array.shape != second_array.shape:
        raise ValueError("paired bootstrap vectors must have identical shapes")
    report = bootstrap_mean_confidence_interval(
        first_array - second_array,
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )
    report["direction"] = "first_minus_second"
    return report


def aggregate_sample_metrics(
    rows: Sequence[Mapping[str, Any]],
    metric_names: Sequence[str],
    *,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 20260727,
) -> dict[str, dict[str, float | int]]:
    """Bootstrap every explicitly requested per-sample metric without silent dropping."""

    if not rows:
        raise ValueError("cannot aggregate empty per-sample metrics")
    output: dict[str, dict[str, float | int]] = {}
    for metric_index, metric_name in enumerate(metric_names):
        missing = [index for index, row in enumerate(rows) if metric_name not in row]
        if missing:
            raise KeyError(f"metric {metric_name} is missing from rows {missing[:3]}")
        output[metric_name] = bootstrap_mean_confidence_interval(
            [float(row[metric_name]) for row in rows],
            confidence=confidence,
            resamples=resamples,
            seed=seed + metric_index,
        )
    return output
