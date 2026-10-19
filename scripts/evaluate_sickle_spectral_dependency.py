#!/usr/bin/env python3
"""Probe which official SICKLE tasks benefit from non-visible Sentinel-2 bands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

from agrimoe.data import SickleTemporalDataset
from agrimoe.data.sickle import SICKLE_SENSOR_BANDS, SickleTemporalSample

RGB_BANDS = ("B2", "B3", "B4")
MAJOR_CROPS = ("Paddy", "Banana", "Coconut")
REGRESSION_TASKS = (
    "sowing_day",
    "transplanting_day",
    "harvesting_day",
    "yield",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-acquisitions", type=int, default=8)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[20260820, 20260821, 20260822, 20260823, 20260824]
    )
    parser.add_argument("--bootstrap-samples", type=int, default=100_000)
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser.parse_args()


def _temporal_slope(values: torch.Tensor) -> torch.Tensor:
    """Fit one normalized-time least-squares slope for each feature column."""

    if values.shape[0] < 2:
        return torch.zeros(values.shape[1], dtype=values.dtype)
    time = torch.linspace(-1.0, 1.0, values.shape[0], dtype=values.dtype)
    centered = values - values.mean(dim=0, keepdim=True)
    return (time[:, None] * centered).sum(dim=0) / time.square().sum().clamp_min(1e-9)


def plot_spectral_features(sample: SickleTemporalSample) -> np.ndarray:
    """Pool one S2 time series inside the target plot and summarize each band."""

    data = sample.sensor_data["S2"]
    time_mask = sample.time_masks["S2"]
    pixel_valid = sample.pixel_valid_masks["S2"]
    mask_layers = sample.target.get("mask_layers")
    plot_id = sample.target.get("plot_id")
    if mask_layers is None or plot_id is None:
        raise ValueError(f"sample {sample.sample_id} lacks plot mask or plot ID")
    # SICKLE mask layer 0 stores plot identifiers; equality isolates the surveyed target plot
    # from neighboring fields present in the same satellite patch.
    plot_mask = mask_layers[0].round().long() == int(round(float(plot_id)))
    if not plot_mask.any():
        raise ValueError(f"sample {sample.sample_id} has no target-plot pixels")

    acquisition_features = []
    for time_index in time_mask.nonzero(as_tuple=False).flatten().tolist():
        valid = plot_mask & pixel_valid[time_index]
        if not valid.any():
            # QA can reject every tiny-plot pixel. Fall back to the plot footprint rather than
            # silently pooling neighboring fields; the event is deterministic for both views.
            valid = plot_mask
        pixels = data[time_index, :, valid]
        acquisition_features.append(
            torch.cat((pixels.mean(dim=1), pixels.std(dim=1, unbiased=False)))
        )
    temporal = torch.stack(acquisition_features)
    summaries = (
        temporal.mean(dim=0),
        temporal.std(dim=0, unbiased=False),
        temporal.amin(dim=0),
        temporal.amax(dim=0),
        torch.quantile(temporal, 0.25, dim=0),
        torch.quantile(temporal, 0.50, dim=0),
        torch.quantile(temporal, 0.75, dim=0),
        _temporal_slope(temporal),
    )
    features = torch.cat((*summaries, torch.tensor([float(len(temporal))])))
    if not torch.isfinite(features).all():
        raise ValueError(f"sample {sample.sample_id} produced non-finite features")
    return features.numpy().astype(np.float32)


def extract_split(
    root: Path, split: str, max_acquisitions: int
) -> dict[str, np.ndarray]:
    dataset = SickleTemporalDataset(
        root,
        split,
        sensors=("S2",),
        output_size=33,
        max_acquisitions=max_acquisitions,
        mask_resolution="10m",
    )
    features = []
    sample_ids = []
    targets: dict[str, list[Any]] = {
        "crop": [],
        **{task: [] for task in REGRESSION_TASKS},
    }
    for index in range(len(dataset)):
        sample = dataset[index]
        features.append(plot_spectral_features(sample))
        sample_ids.append(sample.sample_id)
        targets["crop"].append(sample.target.get("crop"))
        for task in REGRESSION_TASKS:
            value = sample.target.get(task)
            targets[task].append(np.nan if value is None else float(value))
    return {
        "features": np.stack(features),
        "sample_ids": np.asarray(sample_ids),
        **{name: np.asarray(values) for name, values in targets.items()},
    }


def load_or_prepare_cache(args: argparse.Namespace) -> dict[str, dict[str, np.ndarray]]:
    cache_path = args.output_dir / "sickle_s2_plot_features.npz"
    if cache_path.is_file() and not args.rebuild_cache:
        with np.load(cache_path, allow_pickle=False) as archive:
            return {
                split: {
                    key.removeprefix(f"{split}__"): archive[key]
                    for key in archive.files
                    if key.startswith(f"{split}__")
                }
                for split in ("train", "val")
            }
    payload = {
        split: extract_split(args.root, split, args.max_acquisitions)
        for split in ("train", "val")
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        **{
            f"{split}__{key}": value
            for split, records in payload.items()
            for key, value in records.items()
        },
    )
    return payload


def band_feature_indices(band_names: tuple[str, ...]) -> np.ndarray:
    bands = SICKLE_SENSOR_BANDS["S2"]
    # Each of eight temporal statistics contains spatial mean and std for all 12 bands.
    indices = []
    for statistic_index in range(8):
        offset = statistic_index * 2 * len(bands)
        for spatial_offset in (0, len(bands)):
            indices.extend(offset + spatial_offset + bands.index(name) for name in band_names)
    indices.append(8 * 2 * len(bands))  # Shared retained-acquisition count.
    return np.asarray(indices, dtype=np.int64)


def view_feature_matrix(
    records: dict[str, np.ndarray], view: str, seed: int, split_offset: int
) -> np.ndarray:
    full_indices = band_feature_indices(SICKLE_SENSOR_BANDS["S2"])
    rgb_indices = band_feature_indices(RGB_BANDS)
    if view == "full_s2":
        return records["features"][:, full_indices]
    if view == "rgb_only":
        return records["features"][:, rgb_indices]
    if view != "shuffled_nonvisible":
        raise ValueError(f"unknown spectral probe view: {view}")
    features = records["features"][:, full_indices].copy()
    rgb_positions = set(np.flatnonzero(np.isin(full_indices, rgb_indices)).tolist())
    # The final acquisition-count feature is shared metadata, not a spectral band.
    nonvisible_positions = [
        index
        for index in range(features.shape[1] - 1)
        if index not in rgb_positions
    ]
    permutation = np.random.default_rng(seed + split_offset).permutation(len(features))
    features[:, nonvisible_positions] = features[permutation][:, nonvisible_positions]
    return features


def bootstrap_mean_ci(values: list[float], samples: int, seed: int) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(array), size=(samples, len(array)))
    means = array[indices].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def valid_regression_targets(values: np.ndarray) -> np.ndarray:
    """SICKLE encodes unavailable numeric crop parameters as both 0 and 0.0."""

    return np.isfinite(values) & (values > 0)


def classification_probe(
    payload: dict[str, dict[str, np.ndarray]],
    view: str,
    seed: int,
    trees: int,
) -> dict[str, Any]:
    train = payload["train"]
    val = payload["val"]
    train_mask = np.isin(train["crop"], MAJOR_CROPS)
    val_mask = np.isin(val["crop"], MAJOR_CROPS)
    model = RandomForestClassifier(
        n_estimators=trees,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    train_features = view_feature_matrix(train, view, seed, split_offset=0)
    val_features = view_feature_matrix(val, view, seed, split_offset=1_000_000)
    model.fit(train_features[train_mask], train["crop"][train_mask])
    predictions = model.predict(val_features[val_mask])
    references = val["crop"][val_mask]
    return {
        "samples": int(val_mask.sum()),
        "accuracy": float(accuracy_score(references, predictions)),
        "macro_f1": float(f1_score(references, predictions, labels=MAJOR_CROPS, average="macro")),
        "correct": (predictions == references).astype(np.float32).tolist(),
    }


def regression_probe(
    payload: dict[str, dict[str, np.ndarray]],
    view: str,
    task: str,
    seed: int,
    trees: int,
) -> dict[str, Any]:
    train = payload["train"]
    val = payload["val"]
    train_mask = valid_regression_targets(train[task])
    val_mask = valid_regression_targets(val[task])
    model = RandomForestRegressor(
        n_estimators=trees,
        min_samples_leaf=3,
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    )
    train_features = view_feature_matrix(train, view, seed, split_offset=0)
    val_features = view_feature_matrix(val, view, seed, split_offset=1_000_000)
    model.fit(train_features[train_mask], train[task][train_mask])
    predictions = model.predict(val_features[val_mask])
    references = val[task][val_mask].astype(np.float64)
    absolute_errors = np.abs(predictions - references)
    return {
        "train_samples": int(train_mask.sum()),
        "samples": int(val_mask.sum()),
        "mae": float(mean_absolute_error(references, predictions)),
        "absolute_errors": absolute_errors.tolist(),
    }


def main() -> None:
    args = parse_args()
    if len(args.seeds) < 3:
        raise ValueError("spectral dependency probe requires at least three model seeds")
    payload = load_or_prepare_cache(args)
    views = ("full_s2", "rgb_only", "shuffled_nonvisible")
    runs = []
    for seed in args.seeds:
        record: dict[str, Any] = {"seed": seed, "tasks": {}}
        record["tasks"]["crop_major3"] = {
            view: classification_probe(payload, view, seed, args.trees) for view in views
        }
        for task in REGRESSION_TASKS:
            record["tasks"][task] = {
                view: regression_probe(payload, view, task, seed, args.trees)
                for view in views
            }
        runs.append(record)

    aggregate = {}
    for task in ("crop_major3", *REGRESSION_TASKS):
        if task == "crop_major3":
            deltas = [
                run["tasks"][task]["full_s2"]["accuracy"]
                - run["tasks"][task]["rgb_only"]["accuracy"]
                for run in runs
            ]
            metric = "accuracy_full_minus_rgb"
            sample_deltas = [
                np.asarray(run["tasks"][task]["full_s2"]["correct"])
                - np.asarray(run["tasks"][task]["rgb_only"]["correct"])
                for run in runs
            ]
            dimension_deltas = [
                run["tasks"][task]["full_s2"]["accuracy"]
                - run["tasks"][task]["shuffled_nonvisible"]["accuracy"]
                for run in runs
            ]
            dimension_sample_deltas = [
                np.asarray(run["tasks"][task]["full_s2"]["correct"])
                - np.asarray(run["tasks"][task]["shuffled_nonvisible"]["correct"])
                for run in runs
            ]
        else:
            # Positive values mean the full spectrum reduces absolute error.
            deltas = [
                run["tasks"][task]["rgb_only"]["mae"]
                - run["tasks"][task]["full_s2"]["mae"]
                for run in runs
            ]
            metric = "mae_rgb_minus_full"
            sample_deltas = [
                np.asarray(run["tasks"][task]["rgb_only"]["absolute_errors"])
                - np.asarray(run["tasks"][task]["full_s2"]["absolute_errors"])
                for run in runs
            ]
            dimension_deltas = [
                run["tasks"][task]["shuffled_nonvisible"]["mae"]
                - run["tasks"][task]["full_s2"]["mae"]
                for run in runs
            ]
            dimension_sample_deltas = [
                np.asarray(
                    run["tasks"][task]["shuffled_nonvisible"]["absolute_errors"]
                )
                - np.asarray(run["tasks"][task]["full_s2"]["absolute_errors"])
                for run in runs
            ]
        confidence_interval = bootstrap_mean_ci(
            deltas, args.bootstrap_samples, seed=20260820
        )
        mean_sample_delta = np.stack(sample_deltas).mean(axis=0)
        sample_confidence_interval = bootstrap_mean_ci(
            mean_sample_delta.tolist(), args.bootstrap_samples, seed=20260821
        )
        dimension_seed_interval = bootstrap_mean_ci(
            dimension_deltas, args.bootstrap_samples, seed=20260822
        )
        mean_dimension_sample_delta = np.stack(dimension_sample_deltas).mean(axis=0)
        dimension_sample_interval = bootstrap_mean_ci(
            mean_dimension_sample_delta.tolist(), args.bootstrap_samples, seed=20260823
        )
        aggregate[task] = {
            "metric": metric,
            "seed_deltas": deltas,
            "mean_delta": float(np.mean(deltas)),
            "sample_std": float(np.std(deltas, ddof=1)),
            "positive_seed_count": int(np.sum(np.asarray(deltas) > 0)),
            "seed_bootstrap_95_ci": confidence_interval,
            "validation_samples": len(mean_sample_delta),
            "paired_validation_bootstrap_95_ci": sample_confidence_interval,
            "full_minus_shuffled_seed_deltas": dimension_deltas,
            "full_minus_shuffled_seed_bootstrap_95_ci": dimension_seed_interval,
            "full_minus_shuffled_paired_validation_bootstrap_95_ci": (
                dimension_sample_interval
            ),
            "spectral_dependency_candidate": bool(
                np.sum(np.asarray(deltas) > 0) >= len(deltas) - 1
                and confidence_interval[0] > 0
                and sample_confidence_interval[0] > 0
                and dimension_seed_interval[0] > 0
                and dimension_sample_interval[0] > 0
            ),
        }
    report = {
        "format_version": 1,
        "scope": "SICKLE development spectral-dependency probe; not paper-scale evidence",
        "official_split": True,
        "views": {
            "full_s2": list(SICKLE_SENSOR_BANDS["S2"]),
            "rgb_only": list(RGB_BANDS),
            "shuffled_nonvisible": (
                "full dimensionality; non-RGB feature blocks permuted across samples"
            ),
        },
        "seeds": args.seeds,
        "runs": runs,
        "aggregate": aggregate,
        "eligible_tasks": [
            task
            for task, summary in aggregate.items()
            if summary["spectral_dependency_candidate"]
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "spectral_dependency_summary.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {"aggregate": aggregate, "eligible_tasks": report["eligible_tasks"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
