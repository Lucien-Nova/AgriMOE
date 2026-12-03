"""Compare metadata, visible bands and extra Sentinel-2 bands on the SICKLE pilot."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from agrimoe.data.sickle import SICKLE_SENSOR_BANDS
from scripts.audit_sickle_spectral_holdout_v1 import parse_day, plot_id, sha256
from scripts.evaluate_sickle_spectral_dependency import RGB_BANDS, band_feature_indices

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("crop", "transplant")
VIEWS = ("metadata", "metadata_rgb", "metadata_rgb_msi")
GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
SEED = 20261203
N_CATEGORICAL = 2


def spectral_columns():
    visible = band_feature_indices(RGB_BANDS)[:-1]
    all_bands = band_feature_indices(SICKLE_SENSOR_BANDS["S2"])[:-1]
    extra = np.setdiff1d(all_bands, visible)
    return visible, extra


def metadata_features(row, dates):
    """Only published coarse context and target-independent acquisition dates."""
    stamps = [date.fromisoformat(value) for value in dates]
    if not stamps or stamps != sorted(stamps):
        raise ValueError("Expected a nonempty ordered acquisition sequence")
    days = np.asarray([stamp.timetuple().tm_yday for stamp in stamps], dtype=float)
    offsets = np.asarray([(stamp - stamps[0]).days for stamp in stamps], dtype=float)
    phase = days * (2 * np.pi / 365.25)
    return [
        row["RIVER_PART"].strip() or "missing",
        row["STANDARD_SEASON"].strip() or "missing",
        float(row["YEAR"]),
        float(len(stamps)),
        float(offsets[-1]),
        float(days[0]),
        float(days[-1]),
        float(np.mean(np.sin(phase))),
        float(np.mean(np.cos(phase))),
        float(np.std(offsets)),
    ]


def cohort(audit, table, archive, split):
    rows = audit["records"][split]
    ids = {str(sid): i for i, sid in enumerate(archive[f"{split}__sample_ids"])}
    values = archive[f"{split}__features"]
    crop_labels = archive[f"{split}__crop"]
    transplant_labels = archive[f"{split}__transplanting_day"]
    visible, extra = spectral_columns()
    result = {task: dict(meta=[], rgb=[], extra=[], y=[], plot=[]) for task in TASKS}
    seen = set()
    for record in rows:
        sid = record["sample_id"]
        row = table[sid]
        if sid in seen or row["SPLIT"].lower() != split:
            raise ValueError("Misaligned or duplicate pilot observation")
        seen.add(sid)
        i = ids[sid]
        spectra = values[i]
        if not np.isfinite(spectra).all() or spectra[-1] != len(record["dates"]):
            raise ValueError("Spectral cache does not match audited acquisition count")
        task = record["task"]
        if task == "crop":
            label = record["answer"]
            if label != crop_labels[i] or label != row["CROP"]:
                raise ValueError("Crop label lineage differs")
        else:
            label = parse_day(record["answer"])
            if (
                label is None
                or label != transplant_labels[i]
                or label != parse_day(row["TRANSPLANTING_DAY"])
            ):
                raise ValueError("Transplant label lineage differs")
        group = plot_id(row["PLOT_ID"])
        if group is None:
            raise ValueError("Each pilot observation must have a plot ID")
        dest = result[task]
        dest["meta"].append(metadata_features(row, record["dates"]))
        dest["rgb"].append(spectra[visible])
        dest["extra"].append(spectra[extra])
        dest["y"].append(label)
        dest["plot"].append(group)
    return result


def matrix(data, view):
    parts = [np.asarray(data["meta"], dtype=object)]
    if view != "metadata":
        parts.append(np.asarray(data["rgb"], dtype=float))
    if view == "metadata_rgb_msi":
        parts.append(np.asarray(data["extra"], dtype=float))
    return np.column_stack(parts)


def plot_folds(groups):
    groups = np.asarray(groups)
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(groups)), groups=groups))
    if any(set(groups[fit]) & set(groups[hold]) for fit, hold in folds):
        raise ValueError("Plot leakage across training folds")
    return folds


def fit_views(data, task):
    folds = plot_folds(data["plot"])
    models, trace = {}, {}
    for view in VIEWS:
        x = matrix(data, view)
        preprocessor = ColumnTransformer(
            [
                (
                    "category",
                    OneHotEncoder(handle_unknown="ignore"),
                    list(range(N_CATEGORICAL)),
                ),
                (
                    "scaled_numeric",
                    StandardScaler(),
                    list(range(N_CATEGORICAL, x.shape[1])),
                ),
            ],
            sparse_threshold=0,
        )
        if task == "crop":
            estimator = LogisticRegression(max_iter=3000, random_state=SEED)
            parameter, objective = "model__C", "accuracy"
        else:
            estimator = Ridge(solver="svd")
            parameter, objective = "model__alpha", "neg_mean_absolute_error"
        search = GridSearchCV(
            Pipeline([("preprocess", preprocessor), ("model", estimator)]),
            {parameter: GRID},
            scoring=objective,
            cv=folds,
            refit=True,
            error_score="raise",
        )
        search.fit(x, data["y"])
        models[view] = search.best_estimator_
        trace[view] = dict(
            parameters=search.best_params_,
            train_cv_best_score=float(search.best_score_),
            train_cv_objective=objective,
            candidate_scores=[float(s) for s in search.cv_results_["mean_test_score"]],
        )
    return models, trace


def evaluate(models, data, task):
    from scripts.aggregate_agrimoe_paper_campaign_v1 import cluster_interval

    target = np.asarray(data["y"])
    values, performance = {}, {}
    for view in VIEWS:
        prediction = models[view].predict(matrix(data, view))
        if task == "crop":
            values[view] = (prediction == target).astype(float)
            performance[view] = dict(
                accuracy=float(accuracy_score(target, prediction)),
                correct=int(values[view].sum()),
                macro_f1=float(f1_score(target, prediction, average="macro")),
            )
        else:
            error = np.abs(prediction - target)
            values[view] = -error
            performance[view] = dict(
                mae_days=float(mean_absolute_error(target, prediction)),
                within_7_days=int(np.count_nonzero(error <= 7)),
            )
    comparisons = {}
    for high, low in zip(VIEWS[1:], VIEWS[:-1]):
        stats = cluster_interval(
            values[high],
            values[low],
            [(task, str(plot)) for plot in data["plot"]],
            seed=SEED,
            macro=False,
        )
        comparisons[f"{high}_vs_{low}"] = dict(
            gain=stats["difference"],
            ci95=[stats["ci95_lower"], stats["ci95_upper"]],
            unit="accuracy_fraction" if task == "crop" else "days_of_mae_reduction",
        )
    return dict(
        samples=len(target),
        plots=len(set(data["plot"])),
        views=performance,
        paired=comparisons,
    )


def write_once(path, packet):
    with path.open("x") as stream:
        json.dump(packet, stream, indent=2)
        stream.write("\n")


def run(config_path, expected_sha):
    if sha256(config_path) != expected_sha:
        raise ValueError("Registration hash differs")
    config = json.loads(config_path.read_text())
    if config["code_sha256"] != sha256(Path(__file__)):
        raise ValueError("Runner differs from registration")

    def bound(name):
        asset = config[name]
        path = Path(asset["path"])
        if sha256(path) != asset["sha256"]:
            raise ValueError(f"Asset differs from registration: {name}")
        return path

    audit = json.loads(bound("paired_audit").read_text())
    if not audit["validation"]["passed"] or audit["counts"] != {
        "train": {"crop": 120, "transplant": 120},
        "val": {"crop": 12, "transplant": 12},
    }:
        raise ValueError("Expected the original audited pilot cohort")
    with bound("table").open(newline="", encoding="utf-8-sig") as stream:
        all_rows = list(csv.DictReader(stream))
    table = {r["UNIQUE_ID"]: r for r in all_rows}
    if len(table) != len(all_rows):
        raise ValueError("Duplicate public sample identity")
    # Use only identities for the split gate; the evaluation targets are materialized after fitting.
    plot_sets = {
        split: {
            plot_id(table[r["sample_id"]]["PLOT_ID"]) for r in audit["records"][split]
        }
        for split in ("train", "val")
    }
    if (
        None in plot_sets["train"] | plot_sets["val"]
        or plot_sets["train"] & plot_sets["val"]
    ):
        raise ValueError("Pilot plot sets are not disjoint")
    root = ROOT / config["output_dir"]
    root.mkdir(parents=True, exist_ok=False)
    (root / "registration.json").write_bytes(config_path.read_bytes())
    model_data = {}
    with np.load(bound("features"), allow_pickle=False) as archive:
        train = cohort(audit, table, archive, "train")
        for task in TASKS:
            model_data[task] = fit_views(train[task], task)
        write_once(
            root / "train_selection.json",
            {task: trace for task, (_, trace) in model_data.items()},
        )
        held = cohort(audit, table, archive, "val")
    packet = dict(
        status="COMPLETE_INTERNAL_FEATURE_PROBE",
        independent_confirmation=False,
        plots={split: len(plots) for split, plots in plot_sets.items()},
        features=dict(
            metadata=len(train["crop"]["meta"][0]),
            rgb=len(train["crop"]["rgb"][0]),
            additional_msi=len(train["crop"]["extra"][0]),
        ),
        task_results={
            task: evaluate(model_data[task][0], held[task], task) for task in TASKS
        },
    )
    write_once(root / "summary.json", packet)
    print(json.dumps(packet, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    args = parser.parse_args()
    run(args.config, args.config_sha256)
