#!/usr/bin/env python3
"""CPU-only identity/evaluator audit of already sealed formal predictions; no inference."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from agrimoe.evaluation.formal_vlm import holm_bonferroni, score_prediction_rows
from scripts.external_compound_identity import for_scoring_rows
from scripts.prepare_w35_candidate_head_pilot import digest
from scripts.resume_native_dense_gpu4_confirmation import atomic_json

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "outputs/agrimoe_track_b_formal_test_v1"
EXTERNAL = ROOT / "outputs/external_single_run_formal_test_v1"
SEEDS = (20260911, 20260912, 20260913)
METRICS = ("task_correct", "exact_match", "token_f1", "rouge_l", "parse_failure")
EXPECTED_FORMAL_SHA = {
    20260911: "0de0f38c682ec129dfa5aca644e42567ebe6abea4b19296ab5ff3a4837d81ef3",
    20260912: "23b6da5364ecc884b46a2b5e99fdaad430c7aa5bc71133b4b1ae0a030c9089dd",
    20260913: "decdbc896392ff8dab2a82ecf175fd512e1f79b703803aaee1bb25274349bd58",
}
REFERENCE_FIELDS = (
    "dataset",
    "split",
    "question_id",
    "task_category",
    "answer_mode",
    "reference",
    "options",
    "valid_letters",
)


def read_json(path):
    return json.loads(path.read_text())


def checked(path, sha):
    if path.is_symlink() or digest(path) != sha:
        raise ValueError(f"Frozen comparison artifact changed: {path}")
    return path


def read_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def reference_templates(rows):
    templates = [{k: row[k] for k in REFERENCE_FIELDS} for row in rows]
    return for_scoring_rows(templates)


def scoring_row(raw, template, *, formal):
    fields = ("dataset", "split", "question_id", "task_category", "answer_mode")
    if any(raw.get(k) != template[k] for k in fields):
        raise ValueError("Compound sample identity/task/answer mode differs")
    if formal and any(raw.get(k) != template[k] for k in REFERENCE_FIELDS):
        raise ValueError("Frozen formal reference schema differs across seeds")
    return {**template, "prediction": raw["prediction"]}


def groups_for(templates):
    groups = defaultdict(list)
    for i, row in enumerate(templates):
        groups[(row["dataset"], row["task_category"])].append(i)
    return [np.asarray(indices, dtype=np.int64) for indices in groups.values()]


def summarize(values, groups):
    return {
        "micro": dict(zip(METRICS, map(float, values.mean(axis=0)))),
        "macro_task": dict(
            zip(
                METRICS,
                map(
                    float,
                    np.asarray([values[indices].mean(axis=0) for indices in groups]).mean(axis=0),
                ),
            )
        ),
    }


def verify_summary(observed, reported):
    for level in ("micro", "macro_task"):
        for metric in METRICS:
            if abs(observed[level][metric] - reported[level][metric]) > 1e-9:
                raise ValueError(f"Evaluator reproduction failed: {level}/{metric}")


def score_file(path, templates, report, *, formal, batch_size=256):
    values = np.empty((len(templates), len(METRICS)), dtype=np.float64)
    batch = []
    start = 0
    count = 0
    for i, raw in enumerate(read_rows(path)):
        if i >= len(templates):
            raise ValueError("Too many prediction rows")
        checkpoint = (
            report["checkpoint_sha256"] if formal else report["identity"]["checkpoint_sha256"]
        )
        if raw.get("checkpoint_sha256") != checkpoint:
            raise ValueError("Frozen checkpoint identity differs")
        if formal and raw.get("protocol_sha256") != report["protocol_sha256"]:
            raise ValueError("Formal protocol identity differs")
        if not formal and raw.get("model_id") != report["model_id"]:
            raise ValueError("External model identity differs")
        batch.append(scoring_row(raw, templates[i], formal=formal))
        count += 1
        if len(batch) == batch_size:
            scored = score_prediction_rows(batch)["per_sample"]
            values[start : start + len(batch)] = [[r[m] for m in METRICS] for r in scored]
            start += len(batch)
            batch = []
        if count % 10000 == 0:
            print("CPU_SCORE", path.parent.name, count, len(templates), flush=True)
    if count != len(templates):
        raise ValueError("Incomplete prediction file")
    if batch:
        scored = score_prediction_rows(batch)["per_sample"]
        values[start:] = [[r[m] for m in METRICS] for r in scored]
    return values


def paired_matrix_bootstrap(deltas, groups, *, repeats, seed):
    """Same within-stratum paired draws as formal_vlm, shared across comparison columns."""
    if repeats <= 0 or deltas.ndim != 2 or not groups or not np.isfinite(deltas).all():
        raise ValueError("Invalid paired bootstrap input")
    positions = np.concatenate(groups)
    if sorted(positions.tolist()) != list(range(len(deltas))):
        raise ValueError("Bootstrap strata do not partition the sample rows")
    arrays = [deltas[indices] for indices in groups]
    rng = np.random.default_rng(seed)
    draws = np.zeros((repeats, deltas.shape[1]), dtype=np.float64)
    for repeat in range(repeats):
        for values in arrays:
            selected = rng.integers(0, len(values), size=len(values))
            draws[repeat] += values[selected].mean(axis=0) / len(arrays)
    observed = np.asarray([values.mean(axis=0) for values in arrays]).mean(axis=0)
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    output = []
    for i in range(deltas.shape[1]):
        p = min(
            1.0,
            2.0
            * min(
                (np.count_nonzero(draws[:, i] <= 0) + 1) / (repeats + 1),
                (np.count_nonzero(draws[:, i] >= 0) + 1) / (repeats + 1),
            ),
        )
        output.append(
            {
                "difference": float(observed[i]),
                "ci95_lower": float(lower[i]),
                "ci95_upper": float(upper[i]),
                "two_sided_p": float(p),
                "repeats": repeats,
                "seed": seed,
                "stratum_keys": ["dataset", "task_category"],
            }
        )
    return output


def run(out, repeats, seed):
    if out.exists():
        raise FileExistsError("Audit output already exists; do not overwrite")
    formal_config_path = (
        ROOT / "configs/formal_comparisons/stage3/agrimoe_track_b_formal_test_v1.json"
    )
    external_config_path = (
        ROOT / "configs/formal_comparisons/stage2/external_single_run_formal_test_v1.json"
    )
    checked(formal_config_path, "4c9fe030bccc88c5d770ab7a455f206d21c66821b2ee20ce83109d3977ef2f89")
    checked(
        external_config_path, "182522bd652a841d247cf7b7902449904e05a28b8181bec43f635bfab4055ba4"
    )
    formal_config, external_config = read_json(formal_config_path), read_json(external_config_path)
    if formal_config["manifests"] != external_config["manifests"]:
        raise ValueError("Registered retained cohorts differ")
    checked(
        ROOT / "agrimoe/evaluation/formal_vlm.py",
        "52e0c709a428ea4580abcccf0e0e04d512bc5044b09a71438f477cc00fa977a3",
    )
    checked(
        FORMAL / "aggregate_report.json",
        "490b66dceb761ed8ed481c6fe9836c411343cac7affb24f3a376c92108c10dbf",
    )
    formal_reports = {}
    for value in SEEDS:
        folder = FORMAL / f"seed_{value}"
        checked(folder / "predictions.jsonl", EXPECTED_FORMAL_SHA[value])
        report = read_json(folder / "formal_test_summary.json")
        if (
            report.get("status") != "AGRIMOE_TRACK_B_FORMAL_RETAINED_COMPLETED"
            or report.get("sample_count") != 188743
        ):
            raise ValueError("Formal seed is not completed")
        formal_reports[value] = report
    template = reference_templates(read_rows(FORMAL / f"seed_{SEEDS[0]}/predictions.jsonl"))
    if len(template) != 188743:
        raise ValueError("Frozen formal sample count differs")
    groups = groups_for(template)
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(
        out / "audit_started.json",
        {
            "source_sha256": digest(Path(__file__)),
            "new_predictions": 0,
            "test_forwards": 0,
            "optimizer_steps": 0,
            "native_confirmation_references_opened": False,
            "bootstrap_repeats": repeats,
            "bootstrap_seed": seed,
            "statistics_scope": "post-hoc analysis of frozen outputs, not model selection",
        },
    )
    scored = {}
    summaries = {}
    sources = {}
    for value in SEEDS:
        key = f"agrimoe_seed_{value}"
        folder = FORMAL / f"seed_{value}"
        scored[key] = score_file(
            folder / "predictions.jsonl", template, formal_reports[value], formal=True
        )
        summaries[key] = summarize(scored[key], groups)
        verify_summary(summaries[key], formal_reports[value]["metrics"])
        np.save(out / f"{key}_scores.npy", scored[key], allow_pickle=False)
        sources[key] = {
            "prediction_sha256": EXPECTED_FORMAL_SHA[value],
            "report_sha256": digest(folder / "formal_test_summary.json"),
        }
        atomic_json(
            out / "progress.json", {"phase": "FORMAL_SCORE_AUDIT", "model": key}, replace=True
        )
    pending = []
    baselines = []
    for key in external_config["model_ids"]:
        folder = EXTERNAL / key
        summary = folder / "formal_test_summary.json"
        seal_path = folder / "predictions_complete.json"
        if not summary.exists() or not seal_path.exists():
            pending.append({"model_id": key, "reason": "no complete sealed scoring report"})
            continue
        report, seal = read_json(summary), read_json(seal_path)
        if report.get("status") != "EXTERNAL_SINGLE_RUN_RETAINED_COMPLETED":
            pending.append({"model_id": key, "reason": "formal report not complete"})
            continue
        if report.get("sample_count") != 188743 or seal.get("sample_count") != 188743:
            raise ValueError("External sample count differs")
        checked(folder / "predictions.jsonl", report["predictions_sha256"])
        if seal["predictions_sha256"] != report["predictions_sha256"]:
            raise ValueError("External report and seal disagree")
        scored[key] = score_file(folder / "predictions.jsonl", template, report, formal=False)
        summaries[key] = summarize(scored[key], groups)
        verify_summary(summaries[key], report["metrics"])
        np.save(out / f"{key}_scores.npy", scored[key], allow_pickle=False)
        sources[key] = {
            "prediction_sha256": report["predictions_sha256"],
            "report_sha256": digest(summary),
            "seal_sha256": digest(seal_path),
        }
        baselines.append(key)
        atomic_json(
            out / "progress.json", {"phase": "EXTERNAL_SCORE_AUDIT", "model": key}, replace=True
        )
    if not baselines:
        raise ValueError("No sealed external baselines")
    model_keys = [f"agrimoe_seed_{value}" for value in SEEDS]
    scored["agrimoe_three_seed_mean"] = np.mean([scored[k] for k in model_keys], axis=0)
    summaries["agrimoe_three_seed_mean"] = summarize(scored["agrimoe_three_seed_mean"], groups)
    labels, columns = [], []
    for key in model_keys + ["agrimoe_three_seed_mean"]:
        for baseline in baselines:
            for metric in ("task_correct", "token_f1"):
                labels.append(f"{key}__vs__{baseline}__{metric}")
                column = METRICS.index(metric)
                columns.append(scored[key][:, column] - scored[baseline][:, column])
    atomic_json(
        out / "progress.json", {"phase": "PAIRED_BOOTSTRAP", "columns": len(columns)}, replace=True
    )
    statistics = dict(
        zip(
            labels,
            paired_matrix_bootstrap(np.stack(columns, axis=1), groups, repeats=repeats, seed=seed),
        )
    )
    correction = holm_bonferroni({k: v["two_sided_p"] for k, v in statistics.items()})
    for key in statistics:
        statistics[key]["holm"] = correction[key]
    result = {
        "status": "AGRIMOE_FROZEN_FORMAL_COMPARISON_AUDIT_COMPLETE",
        "sample_count": len(template),
        "task_strata_count": len(groups),
        "identical_registered_manifests": True,
        "identical_compound_row_order_verified": True,
        "existing_metrics_reproduced": True,
        "metrics": summaries,
        "paired_macro_task_statistics": statistics,
        "sources": sources,
        "pending_registered_baselines": pending,
        "baseline_suite_complete": not pending,
        "training_variance": {
            "agrimoe": "three frozen seeds; report mean and sample std",
            "external": "single adapted run per baseline; training-seed uncertainty not estimated",
            "bootstrap": "conditional on frozen checkpoints; within-stratum sample uncertainty only",
        },
        "limitations": [
            "3B AgriMoE versus mostly 7B adapted baselines; budget equivalence not asserted",
            "post-hoc statistical analysis; not model selection or a preregistered superiority claim",
        ],
        "sota_claim_supported": False,
        "new_predictions": 0,
        "test_forwards": 0,
        "native_confirmation_references_opened": False,
    }
    atomic_json(out / "comparison_report.json", result)
    lines = [
        "# Frozen formal comparison audit",
        "",
        "Pure CPU scoring/statistics of frozen predictions; no new Test inference.",
        "",
        "| Model | Micro Task Correct | Micro Token F1 | Macro-task Task Correct | Macro-task Token F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, values in summaries.items():
        lines.append(
            f'| {key} | {values["micro"]["task_correct"]:.6f} | '
            f'{values["micro"]["token_f1"]:.6f} | {values["macro_task"]["task_correct"]:.6f} | '
            f'{values["macro_task"]["token_f1"]:.6f} |'
        )
    lines.extend(
        [
            "",
            f"Pending baselines: {json.dumps(pending)}",
            "",
            "No SOTA claim. Bootstrap intervals are conditional on frozen checkpoints.",
            "Three-seed mean is not best-seed selection; external training variance remains unknown.",
        ]
    )
    (out / "comparison_table.md").write_text("\n".join(lines) + "\n")
    atomic_json(
        out / "progress.json",
        {"phase": "FINISHED", "baseline_suite_complete": not pending},
        replace=True,
    )
    print("FROZEN_COMPARISON_AUDIT_COMPLETE", out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()
    run(args.output.resolve(), args.bootstrap_repeats, args.seed)


if __name__ == "__main__":
    main()
