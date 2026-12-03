"""Extract frozen SICKLE representations and evaluate matched nested plot probes."""
from __future__ import annotations

import argparse
import csv
import os
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from agrimoe.data.stage2 import sinusoidal_temporal_embedding
from agrimoe.data.stage4_cache import atomic_write_json
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts.audit_sickle_spectral_holdout_v1 import plot_id, sha256
from scripts.run_sickle_feature_increment_v1 import (
    GRID,
    N_CATEGORICAL,
    TASKS,
    cohort,
    matrix,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261203
PCA_DIM = 8
ARMS = ("rgb", "msi")
VIEW_MODES = {
    "baseline": "none",
    "summary_rgb": "pca",
    "summary_msi": "pca",
    "additional_msi_pca": "pca",
    "additional_msi_raw": "raw",
    "stage1_rgb": "pca",
    "stage1_msi": "pca",
    "query_rgb": "pca",
    "query_msi": "pca",
}
CONTRASTS = {
    "summary_matched": ("summary_msi", "summary_rgb"),
    "summary_increment_pca": ("additional_msi_pca", "baseline"),
    "summary_increment_raw": ("additional_msi_raw", "baseline"),
    "stage1_matched": ("stage1_msi", "stage1_rgb"),
    "query_matched": ("query_msi", "query_rgb"),
}


def spatial_summary(tokens, acquisition_dates):
    """Remove the Stage-2 temporal offset and summarize frozen spatial cells."""
    dates = [date.fromisoformat(value) for value in acquisition_dates]
    count = len(dates)
    if not count or tokens.ndim != 2 or len(tokens) == 0 or len(tokens) % count:
        raise ValueError("Visual tokens must contain the same grid per acquisition")
    offsets = torch.tensor(
        [(day - dates[0]).days for day in dates], dtype=torch.float32
    )
    temporal = sinusoidal_temporal_embedding(offsets, tokens.shape[-1])
    spatial = tokens.reshape(count, -1, tokens.shape[-1]).float() - temporal[:, None, :]
    per_date = torch.cat((spatial.mean(1), spatial.std(1, unbiased=False)), dim=1)
    summaries = (
        per_date.mean(0),
        per_date.std(0, unbiased=False),
        per_date.amin(0),
        per_date.amax(0),
        *(torch.quantile(per_date, q, dim=0) for q in (0.25, 0.5, 0.75)),
    )
    centered = torch.linspace(-1.0, 1.0, count)
    if count == 1:
        slope = torch.zeros_like(per_date[0])
    else:
        slope = (centered[:, None] * per_date).sum(0) / centered.square().sum()
    return torch.cat((*summaries, slope)).numpy()


def extract(config, root):
    from scripts import agrimoe_lora_scale_data_v1 as data
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory, verify_seal

    pilot_root = Path(config["pilot_dir"])
    seal = verify_seal(pilot_root, "measurement_seal.json")
    d.require(
        seal["prepared.json"] == config["prepared_sha256"],
        "Frozen pilot prepared audit",
    )
    pilot = d.read(pilot_root / "registration.json")
    ready = d.read(pilot_root / "prepared.json")
    cached = d.checked(
        ROOT,
        {
            "path": str(pilot_root / "private_paired_cache.pt"),
            "sha256": ready["cache_sha256"],
        },
    )
    examples = torch.load(cached, map_location="cpu", mmap=True, weights_only=False)[
        "samples"
    ]
    records = d.read(d.checked(ROOT, config["paired_audit"]))["records"]
    atomic_write_json(
        root / "progress.json", dict(phase="loading_v9", completed=0, total=528)
    )
    frozen = d.read(d.checked(ROOT, pilot["model_freeze"]))
    balance = d.read(d.checked(ROOT, frozen["source_registration"]))
    source, record, _, _, _, _ = data.base_inputs(balance)
    model, collator, crop, blind = d.load_model(
        source, record, Path(balance["asset_root"])
    )
    bank = torch.load(
        d.checked(ROOT, frozen["checkpoint"]), map_location="cpu", weights_only=False
    )["trainable_model"]
    d.restore_bank(model, bank)
    del bank
    expected = d.read(Path(frozen["completed_run"]) / "candidate/final_runtime.json")[
        "after_model"
    ]
    d.require(fingerprint(model.state_dict()) == expected, "Exact common v9 checkpoint")
    stage = model.stage2_model
    before = fingerprint(stage.state_dict())
    arrays = {}
    processed = 0
    for split in ("train", "val"):
        data_rows = records[split]
        for arm in ARMS:
            samples = examples[split][arm]
            d.require(len(samples) == len(data_rows), "Complete matched cohort")
            stage1, query, identities = [], [], []
            for index, (sample, meta) in enumerate(zip(samples, data_rows)):
                d.require(
                    sample.stage2.sample_id == meta["sample_id"],
                    "Matched cache identity",
                )
                prefix = f"{split}_{arm}"
                stage1.append(
                    spatial_summary(sample.stage2.visual_tokens, meta["dates"])
                )
                clean = replace(
                    sanitize_sample(sample, format_question=True),
                    answer="__INFERENCE_ONLY__",
                )
                batch = collator([clean]).to("cuda:0")
                blind.assert_label_blind(batch)
                crop.mode_guard(model)
                with torch.inference_mode(), torch.autocast(
                    "cuda", dtype=torch.bfloat16
                ):
                    predicted = stage(batch.stage2)["predictions"]
                    mask = predicted["query_mask"][0]
                    slots = (
                        predicted["query_tokens"][0]
                        .float()
                        .masked_fill(~mask[:, None], 0)
                        .flatten()
                        .cpu()
                        .numpy()
                    )
                query.append(slots)
                identities.append(meta["sample_id"])
                processed += 1
                if processed % 16 == 0 or processed == 528:
                    atomic_write_json(
                        root / "progress.json",
                        dict(
                            phase="extracting",
                            cohort=split,
                            view=arm,
                            completed=processed,
                            total=528,
                        ),
                    )
            arrays[f"{prefix}_ids"] = np.array(identities)
            arrays[f"{prefix}_stage1"] = np.stack(stage1)
            arrays[f"{prefix}_query"] = np.stack(query)
    d.require(
        processed == 528 and fingerprint(stage.state_dict()) == before,
        "Frozen Stage 2 and complete budget",
    )
    d.require(
        all(np.isfinite(v).all() for k, v in arrays.items() if not k.endswith("_ids")),
        "Finite embeddings",
    )
    with (root / "private_representations.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    atomic_write_json(
        root / "extraction_summary.json",
        dict(
            forwards=processed,
            optimizer_updates=0,
            full_model_fingerprint=expected,
            stage2_fingerprint=before,
            dimensions={
                k: v.shape[-1] for k, v in arrays.items() if not k.endswith("_ids")
            },
        ),
    )
    seal_directory(
        root,
        "extraction_seal.json",
        ["registration.json", "private_representations.npz", "extraction_summary.json"],
    )
    atomic_write_json(
        root / "progress.json", dict(phase="extracted", completed=processed, total=528)
    )


def groups_cv(groups, count):
    groups = np.asarray(groups)
    splits = list(
        GroupKFold(n_splits=count).split(np.zeros(len(groups)), groups=groups)
    )
    if any(set(groups[a]) & set(groups[b]) for a, b in splits):
        raise ValueError("Sibling observations crossed a fold boundary")
    return splits


def estimator(task, baseline_width, full_width, mode):
    numeric = list(range(N_CATEGORICAL, baseline_width))
    columns = [
        (
            "categories",
            OneHotEncoder(handle_unknown="ignore"),
            list(range(N_CATEGORICAL)),
        ),
        ("common_numeric", StandardScaler(), numeric),
    ]
    if mode != "none":
        transform = StandardScaler()
        if mode == "pca":
            transform = Pipeline(
                [
                    ("scale", transform),
                    (
                        "compress",
                        PCA(
                            n_components=PCA_DIM,
                            svd_solver="randomized",
                            random_state=SEED,
                        ),
                    ),
                ]
            )
        columns.append(
            ("additional_block", transform, list(range(baseline_width, full_width)))
        )
    preprocess = ColumnTransformer(columns, sparse_threshold=0)
    fit = (
        LogisticRegression(max_iter=3000, random_state=SEED)
        if task == "crop"
        else Ridge(solver="svd")
    )
    return Pipeline([("transform", preprocess), ("model", fit)])


def make_views(data, vectors, idx):
    baseline = matrix(data, "metadata_rgb")
    visible = np.asarray(data["rgb"])
    extra = np.asarray(data["extra"])
    blocks = {
        "summary_rgb": visible,
        "summary_msi": np.column_stack((visible, extra)),
        "additional_msi_pca": extra,
        "additional_msi_raw": extra,
    }
    blocks.update(
        {
            f"{stage}_{arm}": vectors[f"{arm}_{stage}"][idx]
            for stage in ("stage1", "query")
            for arm in ARMS
        }
    )
    return (
        baseline.shape[1],
        {
            "baseline": baseline,
            **{k: np.column_stack((baseline, v)) for k, v in blocks.items()},
        },
    )


def fit_search(x, y, groups, task, baseline_width, view):
    key = "model__C" if task == "crop" else "model__alpha"
    objective = "accuracy" if task == "crop" else "neg_mean_absolute_error"
    search = GridSearchCV(
        estimator(task, baseline_width, x.shape[1], VIEW_MODES[view]),
        {key: GRID},
        scoring=objective,
        cv=groups_cv(groups, 4),
        refit=True,
        error_score="raise",
    )
    search.fit(x, y)
    return search


def nested_fit(x, y, groups, task, baseline_width, view):
    predictions = np.empty(len(y), dtype=y.dtype if task == "crop" else float)
    hits = np.zeros(len(y), dtype=int)
    picks = []
    for fit, held in groups_cv(groups, 5):
        model = fit_search(x[fit], y[fit], groups[fit], task, baseline_width, view)
        predictions[held] = model.predict(x[held])
        hits[held] += 1
        picks.append(next(iter(model.best_params_.values())))
    if not np.all(hits == 1):
        raise ValueError(
            "Every train record must receive exactly one nested held-fold prediction"
        )
    final = fit_search(x, y, groups, task, baseline_width, view)
    return (
        predictions,
        final,
        dict(outer_selected=picks, full_training_selected=final.best_params_),
    )


def plot_effects(values, groups):
    by_plot = [float(np.mean(values[groups == group])) for group in np.unique(groups)]
    order = sorted(by_plot, reverse=True)
    return dict(
        plots=len(order),
        improved=sum(value > 1e-9 for value in order),
        worse=sum(value < -1e-9 for value in order),
        tied=sum(abs(value) <= 1e-9 for value in order),
        best=order[0],
        worst=order[-1],
        equal_plot_mean=float(np.mean(order)),
        equal_plot_mean_without_best=float(np.mean(order[1:]))
        if len(order) > 1
        else None,
        sorted_plot_effects=order,
    )


def compare(task, y, predictions, groups):
    from scripts.aggregate_agrimoe_paper_campaign_v1 import cluster_interval

    scores = {}
    utilities = {}
    for name, p in predictions.items():
        if task == "crop":
            utilities[name] = (p == y).astype(float)
            scores[name] = dict(
                correct=int(utilities[name].sum()),
                accuracy=float(accuracy_score(y, p)),
                macro_f1=float(f1_score(y, p, average="macro")),
            )
        else:
            error = np.abs(y - p)
            utilities[name] = -error
            scores[name] = dict(
                mae_days=float(mean_absolute_error(y, p)),
                within_7_days=int((error <= 7).sum()),
            )
    contrasts = {}
    for name, (msi, rgb) in CONTRASTS.items():
        a, b = utilities[msi], utilities[rgb]
        stat = cluster_interval(
            a, b, [(task, str(g)) for g in groups], macro=False, seed=SEED
        )
        contrasts[name] = dict(
            gain=stat["difference"],
            ci95=[stat["ci95_lower"], stat["ci95_upper"]],
            plot_effects=plot_effects(a - b, groups),
        )
    return dict(
        samples=len(y), plots=len(set(groups)), views=scores, contrasts=contrasts
    )


def data_for_split(audit, table, archive, vectors, split):
    tab = cohort(audit, table, archive, split)
    expected = np.array([record["sample_id"] for record in audit["records"][split]])
    representation = {}
    for arm in ARMS:
        if not np.array_equal(vectors[f"{split}_{arm}_ids"], expected):
            raise ValueError("Representation IDs differ from registered feature cohort")
        for stage in ("stage1", "query"):
            representation[f"{arm}_{stage}"] = vectors[f"{split}_{arm}_{stage}"]
    return {
        task: (
            tab[task],
            *make_views(
                tab[task],
                representation,
                [i for i, r in enumerate(audit["records"][split]) if r["task"] == task],
            ),
        )
        for task in TASKS
    }


def evaluate(config, root):
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory, verify_seal

    seal = verify_seal(root, "extraction_seal.json")
    audit = d.read(d.checked(ROOT, config["paired_audit"]))
    with d.checked(ROOT, config["table"]).open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        table = {row["UNIQUE_ID"]: row for row in csv.DictReader(stream)}
    plots = {
        split: {
            plot_id(table[r["sample_id"]]["PLOT_ID"]) for r in audit["records"][split]
        }
        for split in ("train", "val")
    }
    if (
        len(plots["train"]) != 150
        or len(plots["val"]) != 18
        or plots["train"] & plots["val"]
        or None in plots["train"] | plots["val"]
    ):
        raise ValueError("The registered plot-separated cohort differs")
    fitted = {}
    out = {}
    selections = {}
    with np.load(
        d.checked(ROOT, config["features"]), allow_pickle=False
    ) as archive, np.load(
        root / "private_representations.npz", allow_pickle=False
    ) as vectors:
        train = data_for_split(audit, table, archive, vectors, "train")
        for task, (data, width, views) in train.items():
            y = np.asarray(data["y"])
            groups = np.asarray(data["plot"])
            preds = {}
            fitted[task], selections[task] = {}, {}
            for name, x in views.items():
                preds[name], fitted[task][name], selections[task][name] = nested_fit(
                    x, y, groups, task, width, name
                )
                print(task, name, "nested complete", flush=True)
            out[task] = {"nested_train_oof": compare(task, y, preds, groups)}
        atomic_write_json(root / "training_selection.json", selections)
        val = data_for_split(audit, table, archive, vectors, "val")
        for task, (data, _, views) in val.items():
            target = np.asarray(data["y"])
            groups = np.asarray(data["plot"])
            predicted = {
                name: model.predict(views[name]) for name, model in fitted[task].items()
            }
            out[task]["historical_validation"] = compare(
                task, target, predicted, groups
            )
    result = dict(
        status="COMPLETE_INTERNAL_REPRESENTATION_PROBE",
        pca_components=PCA_DIM,
        training_plots=len(plots["train"]),
        historical_validation_plots=len(plots["val"]),
        independent_confirmation=False,
        extraction_sha256=seal["extraction_summary.json"],
        tasks=out,
    )
    atomic_write_json(root / "summary.json", result)
    seal_directory(
        root,
        "measurement_seal.json",
        ["extraction_seal.json", "training_selection.json", "summary.json"],
    )
    atomic_write_json(
        root / "progress.json", dict(phase="complete", completed=528, total=528)
    )


def main():
    from scripts.agrimoe_deterministic_update_v1 import strict_determinism
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--phase", choices=("extract", "evaluate"), required=True)
    args = parser.parse_args()
    d.require(sha256(args.config) == args.config_sha256, "Bound registration")
    c = d.read(args.config)
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    d.require(
        c["source_tree_sha256"] == tree_digest(), "Committed configuration source"
    )
    root = ROOT / c["output_dir"]
    torch.set_num_threads(1)
    if args.phase == "evaluate":
        d.require(
            os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
            and sha256(root / "registration.json") == args.config_sha256,
            "CPU audit on same registration",
        )
        evaluate(c, root)
        return
    uuid = c["gpu_uuid"]
    d.require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == uuid, "Registered device visibility"
    )
    check_gpu_resource(
        dict(
            gpu_uuid=uuid, min_free_bytes=24 * 1024 ** 3, require_no_compute_apps=False
        )
    )
    properties = torch.cuda.get_device_properties(0)
    d.require(
        torch.cuda.device_count() == 1 and normalized_uuid(properties.uuid) == uuid,
        "Registered device",
    )
    torch.cuda.set_per_process_memory_fraction(20 * 1024 ** 3 / properties.total_memory)
    seed_everything(SEED)
    root.mkdir(exist_ok=False)
    (root / "registration.json").write_bytes(args.config.read_bytes())
    with strict_determinism():
        extract(c, root)


if __name__ == "__main__":
    main()
