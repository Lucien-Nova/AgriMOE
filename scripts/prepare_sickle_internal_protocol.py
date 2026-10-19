#!/usr/bin/env python3
"""Create a plot-disjoint SICKLE train/calibration/internal-test protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

SPLITS = ("train", "calibration", "internal_test")
SPLIT_COUNTS = {"train": 144, "calibration": 48, "internal_test": 48}
SPLIT_RATIOS = {"train": 0.6, "calibration": 0.2, "internal_test": 0.2}
PROTOCOL = "official-train-plot-disjoint-60-20-20-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--tabular-csv", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--audit-path", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for provenance without loading large files twice."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_scalar(value: Any) -> str:
    """Normalize CSV group fields so missing and numeric values compare deterministically."""

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return "missing"
    try:
        numeric = float(text)
    except ValueError:
        return text
    return str(int(numeric)) if numeric.is_integer() else str(numeric)


def transplant_day_bin(answer: str) -> str:
    """Use fixed agronomic day ranges instead of adapting bins to evaluation outcomes."""

    day = int(answer)
    if day <= 30:
        return "le30"
    if day <= 40:
        return "31-40"
    if day <= 50:
        return "41-50"
    return "gt50"


def load_table(path: Path) -> dict[str, dict[str, str]]:
    """Index the official table by UNIQUE_ID and reject ambiguous duplicate identifiers."""

    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {
        "UNIQUE_ID",
        "PLOT_ID",
        "RIVER_PART",
        "STANDARD_SEASON",
        "YEAR",
        "CROP",
        "TRANSPLANTING_DAY",
        "SPLIT",
    }
    missing = required.difference(rows[0] if rows else {})
    if missing:
        raise ValueError(f"SICKLE table is missing required fields: {sorted(missing)}")
    indexed = {normalize_scalar(row["UNIQUE_ID"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("SICKLE table contains duplicate UNIQUE_ID values")
    return indexed


def enrich_records(
    records: list[dict[str, Any]], table: dict[str, dict[str, str]]
) -> list[dict[str, Any]]:
    """Attach leak-control fields and independently verify every cached official label."""

    enriched = []
    for record in records:
        sample_id = normalize_scalar(record["sample_id"])
        if sample_id not in table:
            raise ValueError(f"cached sample {sample_id} is absent from the official table")
        row = table[sample_id]
        if row["SPLIT"].strip().lower() != "train":
            raise ValueError(f"sample {sample_id} is not in the official train split")
        task = record["task"]
        official_answer = (
            normalize_scalar(row["CROP"])
            if task == "crop"
            else normalize_scalar(row["TRANSPLANTING_DAY"])
        )
        if normalize_scalar(record["answer"]) != official_answer:
            raise ValueError(f"cached answer disagrees with official table for {sample_id}")
        plot_id = normalize_scalar(row["PLOT_ID"])
        if plot_id == "missing":
            raise ValueError(f"sample {sample_id} has no PLOT_ID for leak-safe grouping")
        enriched.append(
            {
                **record,
                "sample_id": sample_id,
                "plot_id": plot_id,
                "river_part": normalize_scalar(row["RIVER_PART"]),
                "season": normalize_scalar(row["STANDARD_SEASON"]),
                "year": normalize_scalar(row["YEAR"]),
                "stratum": (
                    f"crop:{official_answer}"
                    if task == "crop"
                    else f"transplant:{transplant_day_bin(official_answer)}"
                ),
            }
        )
    return enriched


def _feature_counts(records: list[dict[str, Any]]) -> Counter[str]:
    """Describe task labels and acquisition context used by the split optimizer."""

    counts: Counter[str] = Counter()
    for record in records:
        counts[f"stratum={record['stratum']}"] += 1
        counts[f"year={record['year']}"] += 1
        counts[f"season={record['season']}"] += 1
        counts[f"river={record['river_part']}"] += 1
    return counts


def solve_group_split(
    records: list[dict[str, Any]], seed: int
) -> tuple[dict[str, str], dict[str, Any]]:
    """Solve a deterministic MILP with exact sizes/tasks and approximate context strata."""

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["plot_id"]].append(record)
    plot_ids = sorted(
        grouped,
        key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).hexdigest(),
    )
    split_indices = {name: index for index, name in enumerate(SPLITS)}
    assignment_variables = len(plot_ids) * len(SPLITS)
    features = sorted(_feature_counts(records))
    deviation_variables = len(features) * len(SPLITS) * 2
    variable_count = assignment_variables + deviation_variables

    def assignment_index(group_index: int, split_index: int) -> int:
        return group_index * len(SPLITS) + split_index

    def deviation_index(feature_index: int, split_index: int, positive: bool) -> int:
        offset = (feature_index * len(SPLITS) + split_index) * 2 + int(positive)
        return assignment_variables + offset

    rows: list[dict[int, float]] = []
    lower: list[float] = []
    upper: list[float] = []

    # Every physical plot belongs to exactly one split, preventing temporal/seasonal leakage.
    for group_index in range(len(plot_ids)):
        rows.append(
            {
                assignment_index(group_index, split_index): 1.0
                for split_index in range(len(SPLITS))
            }
        )
        lower.append(1.0)
        upper.append(1.0)

    for split_name, split_index in split_indices.items():
        size_row = {
            assignment_index(group_index, split_index): float(len(grouped[plot_id]))
            for group_index, plot_id in enumerate(plot_ids)
        }
        rows.append(size_row)
        lower.append(float(SPLIT_COUNTS[split_name]))
        upper.append(float(SPLIT_COUNTS[split_name]))
        for task in ("crop", "transplant"):
            task_row = {
                assignment_index(group_index, split_index): float(
                    sum(record["task"] == task for record in grouped[plot_id])
                )
                for group_index, plot_id in enumerate(plot_ids)
            }
            exact_task_count = SPLIT_COUNTS[split_name] / 2
            rows.append(task_row)
            lower.append(exact_task_count)
            upper.append(exact_task_count)

    total_features = _feature_counts(records)
    for feature_index, feature in enumerate(features):
        feature_total = total_features[feature]
        for split_name, split_index in split_indices.items():
            feature_row = {
                assignment_index(group_index, split_index): float(
                    _feature_counts(grouped[plot_id])[feature]
                )
                for group_index, plot_id in enumerate(plot_ids)
            }
            # Equality with positive/negative slack minimizes absolute stratification error.
            feature_row[deviation_index(feature_index, split_index, True)] = -1.0
            feature_row[deviation_index(feature_index, split_index, False)] = 1.0
            target = feature_total * SPLIT_RATIOS[split_name]
            rows.append(feature_row)
            lower.append(target)
            upper.append(target)

    matrix = lil_matrix((len(rows), variable_count), dtype=np.float64)
    for row_index, values in enumerate(rows):
        for column_index, value in values.items():
            matrix[row_index, column_index] = value

    objective = np.zeros(variable_count, dtype=np.float64)
    for feature_index, feature in enumerate(features):
        # Rare strata receive larger normalized weight and cannot be hidden by majority classes.
        weight = 1.0 / max(total_features[feature], 1)
        if feature.startswith("stratum="):
            weight *= 4.0
        for split_index in range(len(SPLITS)):
            objective[deviation_index(feature_index, split_index, True)] = weight
            objective[deviation_index(feature_index, split_index, False)] = weight

    integrality = np.zeros(variable_count, dtype=np.int32)
    integrality[:assignment_variables] = 1
    bounds = Bounds(
        np.zeros(variable_count, dtype=np.float64),
        np.concatenate(
            [
                np.ones(assignment_variables, dtype=np.float64),
                np.full(deviation_variables, np.inf, dtype=np.float64),
            ]
        ),
    )
    result = milp(
        objective,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(matrix.tocsr(), np.array(lower), np.array(upper)),
        options={"time_limit": 120, "mip_rel_gap": 0.0},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"plot-disjoint split optimization failed: {result.message}")
    assignments = {}
    for group_index, plot_id in enumerate(plot_ids):
        values = [result.x[assignment_index(group_index, index)] for index in range(3)]
        assignments[plot_id] = SPLITS[int(np.argmax(values))]
    solver = {
        "method": "scipy.optimize.milp",
        "success": bool(result.success),
        "message": result.message,
        "objective": float(result.fun),
        "mip_gap": float(getattr(result, "mip_gap", math.nan)),
    }
    return assignments, solver


def split_indices(
    records: list[dict[str, Any]], assignments: dict[str, str]
) -> dict[str, list[int]]:
    """Preserve source-cache order within each split for reproducible training batches."""

    indices = {split: [] for split in SPLITS}
    for index, record in enumerate(records):
        indices[assignments[record["plot_id"]]].append(index)
    return indices


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "samples": len(records),
        "plots": len({record["plot_id"] for record in records}),
        "tasks": dict(sorted(Counter(record["task"] for record in records).items())),
        "strata": dict(sorted(Counter(record["stratum"] for record in records).items())),
        "years": dict(sorted(Counter(record["year"] for record in records).items())),
        "seasons": dict(sorted(Counter(record["season"] for record in records).items())),
        "river_parts": dict(
            sorted(Counter(record["river_part"] for record in records).items())
        ),
    }


def cached_pairs_match_records(
    rgb_samples: list[Any], msi_samples: list[Any], records: list[dict[str, Any]]
) -> bool:
    """Verify repackaging retained paired modalities, text, labels, and manifest order."""

    if not (len(rgb_samples) == len(msi_samples) == len(records)):
        return False
    return all(
        rgb.stage2.pair_id == msi.stage2.pair_id == record["pair_id"]
        and rgb.question == msi.question
        and rgb.answer == msi.answer == record["answer"]
        for rgb, msi, record in zip(rgb_samples, msi_samples, records)
    )


def main() -> None:
    args = parse_args()
    source_audit = json.loads(args.source_audit.read_text())
    if not source_audit.get("validation", {}).get("passed", False):
        raise ValueError("source SICKLE cache does not have a passing strict audit")
    table = load_table(args.tabular_csv)
    records = enrich_records(source_audit["records"]["train"], table)
    assignments, solver = solve_group_split(records, args.seed)
    indices = split_indices(records, assignments)
    split_records = {
        split: [records[index] for index in split_indices_] 
        for split, split_indices_ in indices.items()
    }
    official_val_records = source_audit["records"]["val"]
    official_val_ids = {normalize_scalar(record["sample_id"]) for record in official_val_records}
    official_val_plots = {
        normalize_scalar(table[sample_id]["PLOT_ID"]) for sample_id in official_val_ids
    }
    source_cache = torch.load(args.source_cache, map_location="cpu", weights_only=False)
    split_id_sets = {
        split: {record["sample_id"] for record in split_records[split]} for split in SPLITS
    }
    split_plot_sets = {
        split: {record["plot_id"] for record in split_records[split]} for split in SPLITS
    }
    checks = {
        "source_audit_passed": True,
        "all_source_train_samples_assigned_once": sum(map(len, split_id_sets.values()))
        == len(records)
        == len(set().union(*split_id_sets.values())),
        "fixed_split_sizes_match": all(
            len(split_records[split]) == SPLIT_COUNTS[split] for split in SPLITS
        ),
        "each_split_has_exact_task_balance": all(
            Counter(record["task"] for record in split_records[split])
            == {"crop": SPLIT_COUNTS[split] // 2, "transplant": SPLIT_COUNTS[split] // 2}
            for split in SPLITS
        ),
        "sample_ids_are_pairwise_disjoint": all(
            split_id_sets[left].isdisjoint(split_id_sets[right])
            for left_index, left in enumerate(SPLITS)
            for right in SPLITS[left_index + 1 :]
        ),
        "plot_ids_are_pairwise_disjoint": all(
            split_plot_sets[left].isdisjoint(split_plot_sets[right])
            for left_index, left in enumerate(SPLITS)
            for right in SPLITS[left_index + 1 :]
        ),
        "official_val_samples_remain_sealed": official_val_ids.isdisjoint(
            set().union(*split_id_sets.values())
        ),
        "official_val_plots_remain_sealed": official_val_plots.isdisjoint(
            set().union(*split_plot_sets.values())
        ),
        "source_cache_pairs_match_manifest": cached_pairs_match_records(
            source_cache["train_rgb"], source_cache["train_msi"], records
        ),
    }
    audit = {
        "format_version": 1,
        "protocol": PROTOCOL,
        "seed": args.seed,
        "source": {
            "cache": str(args.source_cache),
            "cache_sha256": file_sha256(args.source_cache),
            "audit": str(args.source_audit),
            "tabular_csv": str(args.tabular_csv),
        },
        "policy": {
            "group_key": "PLOT_ID",
            "split_ratios": SPLIT_RATIOS,
            "fixed_counts": SPLIT_COUNTS,
            "exact_constraints": ["sample_count", "task_count"],
            "stratification_targets": [
                "crop class",
                "transplant day bin",
                "year",
                "season",
                "river part",
            ],
            "official_val_policy": "sealed and forbidden for mechanism development",
        },
        "solver": solver,
        "summary": {split: summarize(split_records[split]) for split in SPLITS},
        "checks": checks,
        "passed": all(checks.values()),
    }
    if not audit["passed"]:
        raise RuntimeError(f"internal split audit failed: {checks}")

    cache: dict[str, Any] = {"audit": audit}
    for split in SPLITS:
        cache[f"{split}_rgb"] = [source_cache["train_rgb"][index] for index in indices[split]]
        cache[f"{split}_msi"] = [source_cache["train_msi"][index] for index in indices[split]]
        checks[f"repacked_{split}_pairs_match_manifest"] = cached_pairs_match_records(
            cache[f"{split}_rgb"], cache[f"{split}_msi"], split_records[split]
        )
    # Official validation remains available only under sealed names for final protocol custody.
    cache["sealed_official_val_rgb"] = source_cache["val_rgb"]
    cache["sealed_official_val_msi"] = source_cache["val_msi"]
    audit["passed"] = all(checks.values())
    if not audit["passed"]:
        raise RuntimeError(f"repacked cache audit failed: {checks}")

    manifest = {
        "format_version": 1,
        "protocol": PROTOCOL,
        "seed": args.seed,
        "splits": split_records,
        "sealed_official_val_sample_ids": sorted(official_val_ids),
    }
    for path in (args.cache_path, args.manifest_path, args.audit_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, args.cache_path)
    args.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    args.audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
